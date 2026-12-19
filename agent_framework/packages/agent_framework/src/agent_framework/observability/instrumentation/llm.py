"""模型调用埋点：gen_ai.chat Span、attempt 指标、TTFT。

**一次逻辑调用 ≠ 一次真实尝试**。重试 3 次、降级换 2 个候选，会让一次逻辑调用
产生多次上游请求。把两者合成一个数，就数不出重试与降级。

指标口径：

- `llm_requests_total`      逻辑调用数
- `llm_retries_total`       真实尝试数 − 逻辑调用数
- `llm_fallbacks_total`     换候选的次数
- `llm_cost_usd_total`      **只汇总去重后的尝试**
- `llm_unknown_cost_attempts_total`  拿不到 usage 的尝试，**绝不归零**

Span 粒度是"一次尝试"，`gen_ai.call_id` 把多次尝试串回同一次逻辑调用。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import (
    DURATION_BUCKETS,
    M_LLM_COST,
    M_LLM_DURATION,
    M_LLM_FALLBACKS,
    M_LLM_INPUT_TOKENS,
    M_LLM_OUTPUT_TOKENS,
    M_LLM_REQUESTS,
    M_LLM_RETRIES,
    M_LLM_TTFT,
    M_LLM_UNKNOWN_COST,
    TOKEN_BUCKETS,
    default_registry,
)
from ..semantics import (
    A_CALL_ID,
    GEN_AI_CHAT,
    GEN_AI_REQUEST_MODEL,
    GEN_AI_SYSTEM,
    SpanKind,
)
from ..tracing import Span, span

__all__ = ["attempt_span", "record_attempt", "record_call", "record_first_token"]


@asynccontextmanager
async def attempt_span(
    *, model: str, provider: str, call_id: str = "", attempt_no: int = 1, **attrs: Any
) -> AsyncIterator[Span]:
    """一次真实上游调用。`attempt_no` 在整条候选链上连续编号，换 alias 也不归零。"""

    async with span(
        GEN_AI_CHAT,
        kind=SpanKind.GENERATION,
        attributes={
            GEN_AI_REQUEST_MODEL: model,
            GEN_AI_SYSTEM: provider,
            A_CALL_ID: call_id or None,
            "gen_ai.attempt_no": attempt_no,
            **attrs,
        },
    ) as item:
        yield item


def record_call(*, model: str, provider: str, purpose: str = "") -> None:
    """记一次逻辑调用。缓存命中与熔断打开也记——它们是"调用了但没发出去"。"""

    default_registry().counter(M_LLM_REQUESTS, model=model, provider=provider)


def record_attempt(
    *,
    model: str,
    provider: str,
    latency_s: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    status: str = "ok",
    fallback: bool = False,
) -> None:
    """记一次真实尝试。

    `cost_usd` 为 None 时计入 `llm_unknown_cost_attempts_total`，
    **不并进 `llm_cost_usd_total`**——把未知当 0 会让总成本在故障期间
    看起来反而下降，正好在最需要成本数据时误导人。
    """

    registry = default_registry()
    registry.observe(
        M_LLM_DURATION, latency_s, buckets=DURATION_BUCKETS, model=model, provider=provider
    )
    if fallback:
        registry.counter(M_LLM_FALLBACKS, model=model, provider=provider)
    if input_tokens is not None:
        registry.observe(
            M_LLM_INPUT_TOKENS, float(input_tokens), buckets=TOKEN_BUCKETS, model=model
        )
    if output_tokens is not None:
        registry.observe(
            M_LLM_OUTPUT_TOKENS, float(output_tokens), buckets=TOKEN_BUCKETS, model=model
        )
    if cost_usd is None:
        registry.counter(M_LLM_UNKNOWN_COST, model=model, provider=provider)
    else:
        registry.counter(M_LLM_COST, cost_usd, model=model, provider=provider)


def record_first_token(*, model: str, provider: str, ttft_s: float) -> None:
    default_registry().observe(
        M_LLM_TTFT, ttft_s, buckets=DURATION_BUCKETS, model=model, provider=provider
    )


def record_retries(*, model: str, provider: str, count: int) -> None:
    if count > 0:
        default_registry().counter(M_LLM_RETRIES, float(count), model=model, provider=provider)
