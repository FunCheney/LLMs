"""Agent 层埋点：run / step / action 的 Span 与指标。

**框架自动埋点，业务开发者不手动记日志**。这是可观测系统的第一条设计原则。

Span 语义（261215 §3.2）：

| Span | 观测内容 |
|---|---|
| `agent.run` | 整个任务 |
| `agent.step.{index}` | 单轮决策与行动 |
| `agent.action` | 一次工具动作（与决策 Span 同级，靠 node_id 关联） |

**决策与动作必须分成两个 Span**：PlanExecute 把已退出的决策 Span 存起来，
等工具返回再写 `tool.status`——而 `tracing.span()` 退出时已经调用 exporter，
即时序列化的后端看不到后续写入的属性。拆开靠 `node_id` / `decision_span_id` 关联，
避免修改已经结束的 Span。

**并行工具各自绑定上下文**：多个工具同时跑时，每个子协程内部
set/reset 自己的 node_id / action_id / checkpoint_id，并提前确定逻辑序号。
即使 B 先于 A 完成，仍能还原原始决策顺序。**不能用共用的当前 Step**。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import (
    DURATION_BUCKETS,
    M_RUN_DURATION,
    M_RUNS_ACTIVE,
    M_RUNS_TOTAL,
    M_STEPS_PER_RUN,
    M_TOOL_CALLS_PER_RUN,
    default_registry,
)
from ..semantics import A_AGENT_NAME, A_STEP_INDEX, SpanKind
from ..tracing import Span, span

__all__ = ["action_span", "run_span", "step_span"]


@asynccontextmanager
async def run_span(name: str, *, agent_name: str = "", **attrs: Any) -> AsyncIterator[Span]:
    """整个任务的根 Span。同时维护活跃任务数与耗时分布。"""

    registry = default_registry()
    registry.counter(M_RUNS_TOTAL, agent_name=agent_name)
    registry.gauge(M_RUNS_ACTIVE, registry.value(M_RUNS_ACTIVE) + 1, agent_name=agent_name)
    try:
        async with span(
            name,
            kind=SpanKind.AGENT,
            attributes={A_AGENT_NAME: agent_name or None, **attrs},
        ) as item:
            yield item
    finally:
        registry.gauge(
            M_RUNS_ACTIVE, max(0.0, registry.value(M_RUNS_ACTIVE) - 1), agent_name=agent_name
        )


@asynccontextmanager
async def step_span(index: int, name: str, **attrs: Any) -> AsyncIterator[Span]:
    """单轮决策与行动。`index` 是有界序号，不是高基数 ID。"""

    async with span(
        name,
        kind=SpanKind.AGENT,
        attributes={A_STEP_INDEX: index, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def action_span(
    tool: str, *, decision_span_id: str = "", **attrs: Any
) -> AsyncIterator[Span]:
    """一次工具动作。**不嵌套在决策 Span 里**——它们是同级，靠 node_id 关联。

    `decision_span_id` 是关联属性，不伪造 parent。已结束的 Span 不再写入。
    """

    async with span(
        "agent.action",
        kind=SpanKind.AGENT,
        attributes={
            "tool.name": tool,
            "agent.decision_span_id": decision_span_id or None,
            **attrs,
        },
    ) as item:
        yield item


def record_run_summary(
    *, agent_name: str, steps: int, tool_calls: int, duration_s: float, finish_reason: str
) -> None:
    """执行结束后写行为层指标。状态与停止原因是**不同维度**，不能合成一个标签。"""

    registry = default_registry()
    registry.observe(M_STEPS_PER_RUN, float(steps), agent_name=agent_name)
    registry.observe(M_TOOL_CALLS_PER_RUN, float(tool_calls), agent_name=agent_name)
    registry.observe(
        M_RUN_DURATION, duration_s, buckets=DURATION_BUCKETS, agent_name=agent_name
    )
    registry.counter("agent_runs_finished_total", agent_name=agent_name, status=finish_reason)
