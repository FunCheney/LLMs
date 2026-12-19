"""记忆系统埋点：memory.read / memory.write。

**为什么记忆需要独立埋点**：回答错误的高频根因是"关键记忆没被读取"。
只看 trace 只能看到"模型答错了"，看不到"它当时根本没拿到那条记忆"。

**只记标识与长度，不记内容**。记忆属于 L2 数据，默认受控采集：
要正文必须显式授权，且受保留期约束。

`memory.read` 的 `hit_count` 与 `miss_count` 分开记——
"读了但没命中"和"没读"是两件事，处置完全不同。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import DURATION_BUCKETS, default_registry
from ..semantics import SpanKind
from ..tracing import Span, span

__all__ = ["memory_read_span", "memory_write_span", "record_memory_read", "record_memory_write"]

M_MEMORY_READ = "agent_memory_reads_total"
M_MEMORY_WRITE = "agent_memory_writes_total"
M_MEMORY_HIT = "agent_memory_hits_total"
M_MEMORY_MISS = "agent_memory_misses_total"
M_MEMORY_DURATION = "agent_memory_duration_seconds"


@asynccontextmanager
async def memory_read_span(*, source: str = "", **attrs: Any) -> AsyncIterator[Span]:
    async with span(
        "memory.read",
        kind=SpanKind.RETRIEVER,
        attributes={"memory.source": source or None, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def memory_write_span(*, target: str = "", **attrs: Any) -> AsyncIterator[Span]:
    async with span(
        "memory.write",
        kind=SpanKind.INTERNAL,
        attributes={"memory.target": target or None, **attrs},
    ) as item:
        yield item


def record_memory_read(
    *, source: str = "", hits: int = 0, misses: int = 0, duration_s: float | None = None
) -> None:
    registry = default_registry()
    registry.counter(M_MEMORY_READ, source=source)
    if hits:
        registry.counter(M_MEMORY_HIT, float(hits), source=source)
    if misses:
        registry.counter(M_MEMORY_MISS, float(misses), source=source)
    if duration_s is not None:
        registry.observe(M_MEMORY_DURATION, duration_s, buckets=DURATION_BUCKETS, source=source)


def record_memory_write(
    *, target: str = "", items: int = 1, duration_s: float | None = None
) -> None:
    registry = default_registry()
    registry.counter(M_MEMORY_WRITE, float(items), source=target)
    if duration_s is not None:
        registry.observe(M_MEMORY_DURATION, duration_s, buckets=DURATION_BUCKETS, source=target)
