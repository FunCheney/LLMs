"""聚合：把一棵 Span 树压成根节点上的汇总属性。

**只聚合到根，不发第二条结构化日志**。同一份数据出现在两个地方，
就一定会有两个口径，迟早对不上。

**四类成本数字不能相加**：`RunTrace.cost`、`RequestLog`、Span、`ModelAttempt`
各有一份。相加会重复计算。规则是：

- 执行成本只由**去重后的 `model_attempt`** 汇总；
- 未知成本单独计数，绝不当作 0 混进已知总额；
- 计费以独立账本为准，观测聚合只供分析。

**旧字段保留为兼容数据**：老报告与老看板读 `total_cost` / `total_tokens`。
新字段另设明确的名字（`model_calls` / `model_attempts`），不覆盖旧字段——
覆盖会让历史数据与新数据在同一列里混成两种口径。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from ..semantics import (
    A_KNOWN_COST_MICROS,
    A_MODEL_ATTEMPTS,
    A_MODEL_CALLS,
    A_TOTAL_COST,
    A_TOTAL_LATENCY_MS,
    A_TOTAL_STEPS,
    A_TOTAL_TOKENS,
    A_UNKNOWN_COST_ATTEMPTS,
    AGENT_STEP,
    GEN_AI_USAGE_INPUT,
    GEN_AI_USAGE_OUTPUT,
    SpanKind,
)

__all__ = ["SpanAggregate", "aggregate_spans", "first_number"]

# 兼容旧属性名：旧埋点可能只写了 prompt_tokens / completion_tokens。
_LEGACY_INPUT_KEYS = (GEN_AI_USAGE_INPUT, "prompt_tokens")
_LEGACY_OUTPUT_KEYS = (GEN_AI_USAGE_OUTPUT, "completion_tokens")


def first_number(attributes: dict[str, Any], keys: Sequence[str]) -> float:
    for key in keys:
        value = attributes.get(key)
        # bool 是 int 的子类，不排除的话 `sampled=True` 会被当成 1 累加进 token 数。
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return 0.0


@dataclass(frozen=True, slots=True)
class SpanAggregate:
    steps: int
    generations: int
    tokens: int
    cost: float
    latency_ms: float


def aggregate_spans(spans: Iterable[Any]) -> SpanAggregate:
    """汇总一棵 Span 树。纯函数，不改输入。"""

    items = list(spans)
    steps = [item for item in items if getattr(item, "name", "").startswith(f"{AGENT_STEP}.")]
    generations = [item for item in items if getattr(item, "kind", "") == SpanKind.GENERATION]

    tokens = sum(
        first_number(getattr(item, "attributes", {}) or {}, _LEGACY_INPUT_KEYS)
        + first_number(getattr(item, "attributes", {}) or {}, _LEGACY_OUTPUT_KEYS)
        for item in generations
    )
    cost = sum(
        first_number(getattr(item, "attributes", {}) or {}, ("cost",)) for item in generations
    )

    root = next(
        (item for item in items if getattr(item, "parent_span_id", None) is None),
        min(items, key=lambda item: getattr(item, "started_at", 0.0)) if items else None,
    )

    return SpanAggregate(
        steps=len(steps),
        generations=len(generations),
        tokens=int(tokens),
        cost=round(cost, 6),
        latency_ms=getattr(root, "latency_ms", 0.0) if root is not None else 0.0,
    )


def apply_to_root(root: Any, aggregate: SpanAggregate, *, sampled: bool = True) -> None:
    """把汇总写回根 span 的属性。

    旧字段（`total_*`）继续写，兼容老看板；新口径走 `model_calls` / `model_attempts`，
    由 recorder 在执行结束时写——那是去重后的真实数字，比从 Span 反推准。
    """

    attrs = root.attributes
    attrs[A_TOTAL_STEPS] = aggregate.steps
    attrs[A_TOTAL_COST] = aggregate.cost
    attrs[A_TOTAL_TOKENS] = aggregate.tokens
    attrs[A_TOTAL_LATENCY_MS] = aggregate.latency_ms
    attrs["agent.sampled"] = sampled


def apply_usage(root: Any, *, calls: int, attempts: int, known_micros: int, unknown: int) -> None:
    """写去重后的模型用量。这四个数字来自 recorder，不是从 Span 反推。"""

    attrs = root.attributes
    attrs[A_MODEL_CALLS] = calls
    attrs[A_MODEL_ATTEMPTS] = attempts
    attrs[A_KNOWN_COST_MICROS] = known_micros
    attrs[A_UNKNOWN_COST_ATTEMPTS] = unknown
