"""批处理：有界队列 + 异步 drain。

**观测系统故障隔离**：后端挂了不能拖垮 Agent 执行。三个手段：

1. `export()` 只入队、**立即返回**——网络 IO 在后台 drain 任务里做；
2. 队列有界，写满丢最旧并计数，绝不 OOM、绝不阻塞；
3. 导出异常只记日志，不抛回主链路。

**丢数据必须可见**：`dropped` 计数进 `ExporterHealth` 与 metrics。
没有计数的丢弃，表现为"trace 变少了"，而"变少"和"没发生"在看板上是同一件事。

**为什么丢最旧而不是最新**：最新的 span 属于正在进行或刚结束的任务，
排查价值最高；最旧的往往已经过了关注窗口。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from contextvars import Context
from typing import TypeVar

from ..exporters.base import ExporterHealth

__all__ = ["AsyncBatcher"]

_LOG = logging.getLogger("agent_framework.observability.batching")

T = TypeVar("T")


class AsyncBatcher[T]:
    """把零散产出攒成批，交给一个异步 sink。

    `flush_interval_s` 让同一条 trace 的兄弟 span 一起进队，形成真正的批量。
    设为 0 则来一批发一批——测试里这么用，避免时序依赖。
    """

    def __init__(
        self,
        sink: Callable[[list[T]], Awaitable[None]],
        *,
        max_queue: int = 4096,
        batch_size: int = 64,
        flush_interval_s: float = 0.02,
        name: str = "batch",
    ) -> None:
        if max_queue < 1 or batch_size < 1:
            raise ValueError("max_queue and batch_size must be positive")
        self._sink = sink
        self._max_queue = max_queue
        self._batch_size = batch_size
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._name = name
        self._queue: deque[T] = deque()
        self._drain_task: asyncio.Task[None] | None = None
        self._closed = False
        self.health = ExporterHealth()

    @property
    def queue_size(self) -> int:
        return len(self._queue)

    def submit(self, items: Iterable[T]) -> None:
        """入队并立即返回。**绝不 await 网络**。"""

        if self._closed:
            return
        for item in items:
            if len(self._queue) >= self._max_queue:
                self._queue.popleft()
                self.health.dropped += 1
            self._queue.append(item)
        self.health.buffered = len(self._queue)
        self._schedule()

    async def flush(self) -> None:
        task = self._drain_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._flush_queue()

    async def aclose(self) -> None:
        if self._closed:
            return
        await self.flush()
        self._closed = True

    def _schedule(self) -> None:
        if not self._queue or (self._drain_task is not None and not self._drain_task.done()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # 没有运行中的事件循环（同步脚本、单测）：不启动后台任务，留在队列里等 flush。
            return
        # 独立 Context：后台任务不该继承调用方的 ContextVar，否则 scope 会串。
        self._drain_task = loop.create_task(self._drain(), context=Context())

    async def _drain(self) -> None:
        try:
            if self._flush_interval_s:
                await asyncio.sleep(self._flush_interval_s)
            await self._flush_queue()
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - 后台任务绝不把异常抛回事件循环
            _LOG.warning("%s drain failed", self._name, exc_info=True)

    async def _flush_queue(self) -> None:
        while self._queue:
            batch: list[T] = []
            for _ in range(min(self._batch_size, len(self._queue))):
                batch.append(self._queue.popleft())
            self.health.buffered = len(self._queue)
            started = time.perf_counter()
            try:
                await self._sink(batch)
                self.health.exported += len(batch)
            except Exception:  # noqa: BLE001 - 观测后端异常绝不影响主流程
                self.health.export_errors += 1
                _LOG.warning("%s export failed items=%d", self._name, len(batch), exc_info=True)
            finally:
                self.health.export_seconds += time.perf_counter() - started
