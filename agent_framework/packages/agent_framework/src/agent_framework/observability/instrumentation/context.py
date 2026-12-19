"""上下文构建埋点：context.build / context.compress。

**上下文可观测性是排查 Agent 问题的关键**。很多回答错误的根因不在模型，
而在"模型当时根本没看到关键信息"：

- 关键记忆没被读取；
- 检索到正确文档但没放进 Prompt；
- 历史对话占用过多窗口；
- 压缩丢失了用户约束；
- 工具返回过长挤掉关键信息。

所以这里记三样：**各来源的 token 占比**、**排除项及原因**、**是否截断/压缩**。

**来源占比不能反推**。只有真实使用 ContextBuilder 时才有 `allocated` 级证据；
直接拼消息的路径只能给 `messages` 或 `segments` 级。缺证据时降级，不编数据。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import (
    M_CONTEXT_COMPRESSIONS,
    M_CONTEXT_TOKENS,
    TOKEN_BUCKETS,
    default_registry,
)
from ..semantics import SpanKind
from ..tracing import Span, span

__all__ = ["context_build_span", "context_compress_span", "record_build", "record_compress"]


@asynccontextmanager
async def context_build_span(*, provenance: str = "messages", **attrs: Any) -> AsyncIterator[Span]:
    """`provenance` 声明证据级别：messages / segments / allocated。"""

    async with span(
        "context.build",
        kind=SpanKind.INTERNAL,
        attributes={"context.provenance": provenance, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def context_compress_span(**attrs: Any) -> AsyncIterator[Span]:
    async with span("context.compress", kind=SpanKind.INTERNAL, attributes=attrs) as item:
        yield item


def record_build(
    *,
    total_tokens: int,
    by_source: dict[str, int] | None = None,
    excluded: int = 0,
    truncated: bool = False,
    provenance: str = "messages",
) -> None:
    """记一次上下文构建。

    `by_source` 只在有证据时给。没有就传 None——**不要从拼好的文本反推占比**，
    那是编数据。`provenance` 会如实标出证据级别。
    """

    registry = default_registry()
    registry.observe(M_CONTEXT_TOKENS, float(total_tokens), buckets=TOKEN_BUCKETS,
                     source=provenance)
    if by_source:
        for source, tokens in by_source.items():
            registry.observe(
                "agent_context_source_tokens",
                float(tokens),
                buckets=TOKEN_BUCKETS,
                source=source,
            )
    if excluded:
        registry.counter("agent_context_exclusions_total", float(excluded), source=provenance)
    if truncated:
        registry.counter("agent_context_truncations_total", source=provenance)


def record_compress(*, before_tokens: int, after_tokens: int, reason: str = "") -> None:
    """记一次压缩。压缩是"信息可能已丢失"的信号，必须留痕。"""

    registry = default_registry()
    registry.counter(M_CONTEXT_COMPRESSIONS, source=reason or "unspecified")
    registry.counter(
        "agent_context_tokens_saved_total", float(max(0, before_tokens - after_tokens))
    )
