"""Trace 导出管线（W13 / ADR-W13-01 决策 4）：非阻塞 + 批量 + 按 trace 尾部采样。

为什么单独一层
--------------
`tracing._safe_export` 至今只 await 一次 `export()`。若 delegate 直接是
`LangfuseExporter`，那一次 await 就是一次带 3s 超时的 HTTP POST —— 后端挂了，
每个请求的 `finally` 都要等满超时（ADR-W3-02 决策 3 用"连续 3 次自禁用"缓解，
但前 3 次已经拖慢了主链路）。

这一层把协议变成两段的：

- `export()` 只做内存入队，**立即返回**；网络在后台 drain 任务里做（R2 / C8）；
- 按 `trace_id` 缓冲整棵树，root span 到达时一次性决定整条 trace 去留。
  **绝不按单 span 采样**：那样会导出一半节点，Langfuse 里全是孤儿。

采样口径（与 `OpenTelemetry.md` §4.1 对齐的轻量版）
------------------------------------------------
- ERROR / 超慢（>= `trace_slow_threshold_ms`）→ 100% 保留；
- 其余按 `trace_sample_ratio` 用 `sha256(trace_id)` 确定性抽样：同一 trace 重跑
  结论一致，不会因随机数导致"这次有、下次没有"（R8 的可复现要求）；
- 队列写满丢最旧并计数，绝不 OOM、绝不阻塞。

Collector 侧的脱敏 / 保留期 / 大载荷卸载 / spanmetrics 仍是目标态，本文件不实现。
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
from collections import deque
from contextvars import Context
from typing import Any

from ..config import Settings
from ..semantics import (
    A_RESULT_STATUS,
    A_SAMPLED,
    A_TOTAL_COST,
    A_TOTAL_LATENCY_MS,
    A_TOTAL_STEPS,
    A_TOTAL_TOKENS,
    AGENT_STEP,
    GEN_AI_USAGE_INPUT,
    GEN_AI_USAGE_OUTPUT,
    SpanKind,
)
from ..tracing import Span, TraceExporter

__all__ = ["TracePipeline", "build_pipeline"]

_LOG = logging.getLogger("agent_framework.trace.pipeline")

# 兼容旧属性名：旧报告 / 旧埋点可能只写了 prompt_tokens / completion_tokens。
_LEGACY_INPUT_KEYS = (GEN_AI_USAGE_INPUT, "prompt_tokens")
_LEGACY_OUTPUT_KEYS = (GEN_AI_USAGE_OUTPUT, "completion_tokens")


def _first_number(attributes: dict[str, Any], keys: tuple[str, ...]) -> float:
    for key in keys:
        value = attributes.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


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
    ) -> None:
        self._delegate = delegate
        self._sample_ratio = min(max(float(sample_ratio), 0.0), 1.0)
        self._slow_threshold_ms = float(slow_threshold_ms)
        self._max_queue = max(1, int(max_queue))
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.0, float(flush_interval_s))
        self._trace_ttl_s = float(trace_ttl_s)
        self._clock = clock or time.time

        self._pending: dict[tuple[str, str], list[Span]] = {}
        self._pending_since: dict[tuple[str, str], float] = {}
        self._queue: deque[Span] = deque()
        self._drain_task: asyncio.Task[None] | None = None
        self._closed = False
        self._dropped = 0
        self._discarded_traces = 0
        self._exported_spans = 0

    # -- 观测面（运维与测试都读得到） ------------------------------------- #

    @property
    def dropped(self) -> int:
        return self._dropped

    @property
    def discarded_traces(self) -> int:
        return self._discarded_traces

    @property
    def exported_spans(self) -> int:
        return self._exported_spans

    @property
    def pending_traces(self) -> int:
        return len(self._pending)

    # -- 协议 ------------------------------------------------------------- #

    async def export(self, spans: list[Span]) -> None:
        """只入队、立即返回。**绝不 await 网络**。"""
        if self._closed or not spans:
            return

        for item in spans:
            group = self._pending.setdefault(item.group_key, [])
            group.append(item)
            self._pending_since.setdefault(item.group_key, self._clock())

        # root 最后一个结束：它到达时整棵树已经齐了，可以一次性裁决。
        for key in {item.group_key for item in spans if item.parent_span_id is None}:
            self._finish_trace(key)

        self._expire_pending()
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

    # -- 内部：裁决 ------------------------------------------------------- #

    def _finish_trace(self, key: tuple[str, str]) -> None:
        group = self._pending.pop(key, [])
        self._pending_since.pop(key, None)
        if not group:
            return

        if not self._keep(group):
            self._discarded_traces += 1
            for item in group:
                item.sampled = False
            return

        root = next(
            (item for item in group if item.parent_span_id is None),
            min(group, key=lambda item: item.started_at),
        )
        self._aggregate(root, group)
        for item in group:
            item.sampled = True
            self._enqueue(item)

    def _keep(self, group: list[Span]) -> bool:
        if self._sample_ratio >= 1.0:
            return True
        if any(item.attributes.get(A_RESULT_STATUS) in ("aborted", "failed", "partial")
               for item in group):
            return True
        if any(item.status == "error" for item in group):
            return True
        if any(item.latency_ms >= self._slow_threshold_ms for item in group):
            return True

        digest = hashlib.sha256(group[0].trace_id.encode("utf-8")).digest()
        value = int.from_bytes(digest[:8], "big") / 2**64
        return value < self._sample_ratio

    def _aggregate(self, root: Span, group: list[Span]) -> None:
        """所有成本 / 步数向根节点聚合（§3.1），不发第二条结构化日志。"""
        steps = [item for item in group if item.name.startswith(f"{AGENT_STEP}.")]
        generations = [item for item in group if item.kind == SpanKind.GENERATION]
        cost = sum(_first_number(item.attributes, ("cost",)) for item in generations)
        tokens = sum(
            _first_number(item.attributes, _LEGACY_INPUT_KEYS)
            + _first_number(item.attributes, _LEGACY_OUTPUT_KEYS)
            for item in generations
        )

        root.attributes[A_TOTAL_STEPS] = len(steps)
        root.attributes[A_TOTAL_COST] = round(cost, 6)
        root.attributes[A_TOTAL_TOKENS] = int(tokens)
        root.attributes[A_TOTAL_LATENCY_MS] = root.latency_ms
        root.attributes[A_SAMPLED] = True

    # -- 内部：队列 ------------------------------------------------------- #

    def _enqueue(self, item: Span) -> None:
        if len(self._queue) >= self._max_queue:
            self._queue.popleft()
            self._dropped += 1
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
        while self._queue:
            batch: list[Span] = []
            for _ in range(min(self._batch_size, len(self._queue))):
                batch.append(self._queue.popleft())
            try:
                await self._delegate.export(batch)
                self._exported_spans += len(batch)
            except Exception:  # noqa: BLE001 - 观测后端异常绝不影响主流程
                _LOG.warning("trace delegate export failed spans=%d", len(batch), exc_info=True)


def build_pipeline(settings: Settings, delegate: TraceExporter | None = None) -> TracePipeline:
    """按 `Settings` 装配管线；缺 key 时 `build_exporter` 自己降级为 Noop。"""
    from .langfuse import build_exporter

    return TracePipeline(
        delegate if delegate is not None else build_exporter(settings),
        sample_ratio=settings.trace_sample_ratio,
        slow_threshold_ms=settings.trace_slow_threshold_ms,
        max_queue=settings.trace_max_queue,
    )
