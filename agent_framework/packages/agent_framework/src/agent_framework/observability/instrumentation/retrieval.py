"""知识检索埋点：retrieval.rewrite / search / rerank。

**"检索到了但没进上下文"是最隐蔽的故障**。文档被正确召回、被 rerank 排到前面，
然后在上下文组装时被预算挤掉——只看检索指标一切正常，回答却缺证据。

所以必须记三个数：

- `retrieved`   召回了多少
- `reranked`    重排后保留多少
- `used`        **最终进了上下文多少**

`used < retrieved` 本身不是问题（预算有限），但配合 ContextSnapshot 的
`exclusions` 就能回答"为什么这条没进去"。

**不可见的 ACL 文档不记录可逆标识**——记了等于泄露"存在这份文档"。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import DURATION_BUCKETS, default_registry
from ..semantics import SpanKind
from ..tracing import Span, span

__all__ = [
    "record_rerank",
    "record_retrieval",
    "record_rewrite",
    "retrieval_rerank_span",
    "retrieval_rewrite_span",
    "retrieval_search_span",
]

M_RETRIEVAL = "agent_retrieval_total"
M_RETRIEVED = "agent_retrieval_documents"
M_RERANKED = "agent_retrieval_reranked"
M_USED = "agent_retrieval_used_in_context"
M_RETRIEVAL_DURATION = "agent_retrieval_duration_seconds"


@asynccontextmanager
async def retrieval_rewrite_span(**attrs: Any) -> AsyncIterator[Span]:
    async with span("retrieval.rewrite", kind=SpanKind.RETRIEVER, attributes=attrs) as item:
        yield item


@asynccontextmanager
async def retrieval_search_span(*, top_k: int = 0, **attrs: Any) -> AsyncIterator[Span]:
    async with span(
        "retrieval.search",
        kind=SpanKind.RETRIEVER,
        attributes={"retrieval.top_k": top_k or None, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def retrieval_rerank_span(**attrs: Any) -> AsyncIterator[Span]:
    async with span("retrieval.rerank", kind=SpanKind.RETRIEVER, attributes=attrs) as item:
        yield item


def record_rewrite(*, duration_s: float | None = None, degraded: bool = False) -> None:
    default_registry().counter(
        M_RETRIEVAL, phase="rewrite", status="degraded" if degraded else "ok"
    )
    if duration_s is not None:
        default_registry().observe(
            M_RETRIEVAL_DURATION, duration_s, buckets=DURATION_BUCKETS, phase="rewrite"
        )


def record_retrieval(
    *, retrieved: int, top_k: int = 0, duration_s: float | None = None, degraded: bool = False
) -> None:
    registry = default_registry()
    registry.counter(M_RETRIEVAL, phase="search", status="degraded" if degraded else "ok")
    registry.observe(M_RETRIEVED, float(retrieved), phase="search")
    if duration_s is not None:
        registry.observe(
            M_RETRIEVAL_DURATION, duration_s, buckets=DURATION_BUCKETS, phase="search"
        )


def record_rerank(
    *, reranked: int, used: int, duration_s: float | None = None, degraded: bool = False
) -> None:
    """`used` 是最终进入上下文的数量。`used < retrieved` 时该看 exclusions。"""

    registry = default_registry()
    registry.counter(M_RETRIEVAL, phase="rerank", status="degraded" if degraded else "ok")
    registry.observe(M_RERANKED, float(reranked), phase="rerank")
    registry.observe(M_USED, float(used), phase="context")
    if duration_s is not None:
        registry.observe(
            M_RETRIEVAL_DURATION, duration_s, buckets=DURATION_BUCKETS, phase="rerank"
        )
