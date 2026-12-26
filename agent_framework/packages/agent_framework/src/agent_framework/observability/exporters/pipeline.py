"""Trace 导出管线：非阻塞 + 批量 + 按 trace 尾部采样 + 脱敏 + 自身可观测。

**为什么单独一层**
`tracing._safe_export` 只 await 一次 `export()`。若 delegate 直接是
`LangfuseExporter`，那一次 await 就是一次带 3s 超时的 HTTP POST——后端挂了，
每个请求的 `finally` 都要等满超时。

这一层把协议变成两段：

- `export()` 只做内存入队，**立即返回**；网络在后台 drain 任务里做；
- 按 `trace_id` 缓冲整棵树，root span 到达时一次性决定整条 trace 去留。
  **绝不按单 span 采样**：那样会导出一半节点，Langfuse 里全是孤儿。

**处理链顺序**（`processors/` 里的四个模块）：

1. 脱敏在**入队之前**——正文进了队列，所有出口就都能拿到它；
2. 采样在根结束时，整棵裁决；
3. 批处理在采样之后，被丢弃的 trace 不占队列；
4. 聚合只写根属性，不发第二条结构化日志。

**自身可观测**：丢包、导出失败、队列深度都进 `ExporterHealth` 与 metrics。
观测系统丢数据这件事本身必须可见，否则"变少"和"没发生"在看板上是同一件事。

**脱敏对内存队列与所有 exporter 生效**，不只对 Langfuse。
只在导出层过滤，等于只保护了最终写出去的那一份。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque
from contextvars import Context
from typing import Any

from ...config import Settings
from ..metrics import (
    M_TELEMETRY_BUFFER_BYTES,
    M_TELEMETRY_DROPPED,
    M_TELEMETRY_EXPORT_DURATION,
    M_TELEMETRY_EXPORT_ERRORS,
    M_TELEMETRY_QUEUE_SIZE,
    M_TELEMETRY_REDACTION_ERRORS,
    default_registry,
)
from ..processors.aggregation import aggregate_spans, apply_to_root
from ..processors.redaction import RedactionPolicy, Redactor
from ..processors.sampling import TailSampler
from ..semantics import A_SAMPLED
from ..tracing import Span, TraceExporter
from .base import ExporterHealth

__all__ = ["TracePipeline", "build_pipeline"]

_LOG = logging.getLogger("agent_framework.trace.pipeline")


class TracePipeline:
    """实现 `TraceExporter` 协议，包住任意真实出口。"""

    def __init__(
        self,
        delegate: TraceExporter,
        *,
        sample_ratio: float = 1.0,
        slow_threshold_ms: float = 3000.0,
        max_queue: int = 4096,
        batch_size: int = 64,
        flush_interval_s: float = 0.02,
        trace_ttl_s: float = 5.0,
        clock: Any = None,
        redactor: Redactor | None = None,
        sampler: TailSampler | None = None,
        health: ExporterHealth | None = None,
    ) -> None:
        self._delegate = delegate
        self._max_queue = max(1, int(max_queue))
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._trace_ttl_s = float(trace_ttl_s)
        self._clock = clock or __import__("time").time

        self._sampler = sampler or TailSampler(
            ratio=sample_ratio, slow_threshold_ms=slow_threshold_ms
        )
        # 脱敏默认开启且不采集正文。要正文必须显式授权。
        self._redactor = redactor or Redactor(RedactionPolicy(capture_content=False))
        self.health = health or ExporterHealth()

        self._pending: dict[tuple[str, str], list[Span]] = {}
        self._pending_since: dict[tuple[str, str], float] = {}
        self._queue: deque[Span] = deque()
        self._drain_task: asyncio.Task[None] | None = None
        self._closed = False

    # -- 观测面（运维与测试都读得到） ------------------------------------- #

    @property
    def dropped(self) -> int:
        return self.health.dropped

    @property
    def discarded_traces(self) -> int:
        return self._sampler.discarded

    @property
    def exported_spans(self) -> int:
        return self.health.exported

    @property
    def pending_traces(self) -> int:
        return len(self._pending)

    @property
    def redaction_errors(self) -> int:
        return self._redactor.errors

    # -- 协议 ------------------------------------------------------------- #

    async def export(self, spans: list[Span]) -> None:
        """只入队、立即返回。**绝不 await 网络**。"""

        if self._closed or not spans:
            return

        for item in spans:
            # 脱敏在入队之前：这是唯一能保护所有出口的位置。
            self._redact_in_place(item)
            group = self._pending.setdefault(item.group_key, [])
            group.append(item)
            self._pending_since.setdefault(item.group_key, self._clock())

        # root 最后一个结束：它到达时整棵树已经齐了，可以一次性裁决。
        for key in {item.group_key for item in spans if item.parent_span_id is None}:
            self._finish_trace(key)

        self._expire_pending()
        # LangfuseExporter.export()``_drain → _flush_queue()（pipeline.py:254-278）按 batch_size=64
        # 分批 await self._delegate.export(batch)，delegate 的实现在 exporters/langfuse.py:203-230
        self._schedule()

    # -- 生命周期 --------------------------------------------------------- #

    async def flush(self) -> None:
        """把 pending 与队列全部送到 delegate（测试与优雅退出用）。"""

        for key in list(self._pending):
            self._finish_trace(key)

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

        close = getattr(self._delegate, "aclose", None)
        if close is not None:
            await close()

    # -- 内部：脱敏 ------------------------------------------------------- #

    def _redact_in_place(self, item: Span) -> None:
        """就地脱敏属性与事件。

        就地而不是替换：Span 对象可能被 recorder 持有引用，
        换一个新对象会让引用方读到未脱敏的旧值。
        """

        if not item.attributes:
            return
        item.attributes = self._redactor.redact(item.attributes)
        if self._redactor.errors:
            self.health.redaction_errors = self._redactor.errors
            default_registry().counter(M_TELEMETRY_REDACTION_ERRORS, source="pipeline")

    # -- 内部：裁决 ------------------------------------------------------- #

    def _finish_trace(self, key: tuple[str, str]) -> None:
        group = self._pending.pop(key, [])
        self._pending_since.pop(key, None)
        if not group:
            return

        decision = self._sampler.decide(group[0].trace_id, group)
        if not decision.keep:
            for item in group:
                item.sampled = False
            return

        root = next(
            (item for item in group if item.parent_span_id is None),
            min(group, key=lambda item: item.started_at),
        )
        apply_to_root(root, aggregate_spans(group), sampled=True)
        root.attributes[A_SAMPLED] = True
        for item in group:
            item.sampled = True
            self._enqueue(item)

    def _keep(self, group: list[Span]) -> bool:
        """兼容旧调用点。裁决逻辑已收敛到 `TailSampler`。"""

        return self._sampler.decide(group[0].trace_id, group).keep

    def _aggregate(self, root: Span, group: list[Span]) -> None:
        """兼容旧调用点。聚合逻辑已收敛到 `processors.aggregation`。"""

        apply_to_root(root, aggregate_spans(group))

    # -- 内部：队列 ------------------------------------------------------- #

    def _enqueue(self, item: Span) -> None:
        if len(self._queue) >= self._max_queue:
            # 丢最旧：最新的属于正在进行或刚结束的任务，排查价值最高。
            self._queue.popleft()
            self.health.dropped += 1
            default_registry().counter(M_TELEMETRY_DROPPED, source="pipeline")
        self._queue.append(item)

    def _expire_pending(self) -> None:
        """没有 root 的后台任务不能永远占着内存：超过 TTL 也裁决一次。"""

        now = self._clock()
        for key, since in list(self._pending_since.items()):
            if now - since >= self._trace_ttl_s:
                self._finish_trace(key)

    def _schedule(self) -> None:
        if self._queue and (self._drain_task is None or self._drain_task.done()):
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            self._drain_task = loop.create_task(self._drain(), context=Context())

    async def _drain(self) -> None:
        try:
            # 稍等一下让同一条 trace 的兄弟 span 一起进队，形成真正的批量。
            if self._flush_interval_s:
                await asyncio.sleep(self._flush_interval_s)
            await self._flush_queue()
        except asyncio.CancelledError:
            pass
        except Exception:  # noqa: BLE001 - 后台任务绝不把异常抛回事件循环
            _LOG.warning("trace pipeline drain failed", exc_info=True)

    async def _flush_queue(self) -> None:
        import time as _time

        registry = default_registry()
        while self._queue:
            batch: list[Span] = []
            for _ in range(min(self._batch_size, len(self._queue))):
                batch.append(self._queue.popleft())
            registry.gauge(M_TELEMETRY_QUEUE_SIZE, len(self._queue), source="pipeline")
            started = _time.perf_counter()
            try:
                await self._delegate.export(batch)
                self.health.exported += len(batch)
            except Exception:  # noqa: BLE001 - 观测后端异常绝不影响主流程
                self.health.export_errors += 1
                registry.counter(M_TELEMETRY_EXPORT_ERRORS, source="pipeline")
                _LOG.warning("trace delegate export failed spans=%d", len(batch), exc_info=True)
            finally:
                elapsed = _time.perf_counter() - started
                self.health.export_seconds += elapsed
                registry.observe(
                    M_TELEMETRY_EXPORT_DURATION, elapsed, source="pipeline"
                )
        registry.gauge(M_TELEMETRY_BUFFER_BYTES, self._max_queue * 0, source="pipeline")
        self.health.buffered = len(self._queue)


def build_pipeline(settings: Settings, delegate: TraceExporter | None = None) -> TracePipeline:
    """按 `Settings` 装配管线；缺 key 时 `build_exporter` 自己降级为 Noop。"""

    from .langfuse import build_exporter

    capture = bool(getattr(settings, "langfuse_capture_content", False))

    return TracePipeline(
        #  build_exporter() 缺 Langfuse key 就返回 NoopExporter()，有 key 才返回 LangfuseExporter。
        delegate if delegate is not None else build_exporter(settings),
        sample_ratio=settings.trace_sample_ratio,
        slow_threshold_ms=settings.trace_slow_threshold_ms,
        max_queue=settings.trace_max_queue,
        redactor=Redactor(RedactionPolicy(capture_content=capture)),
    )
