"""工作流与护栏埋点：workflow.node / guardrail.check / human.approval / checkpoint.save。

这四类 Span 的共同点：**它们是"任务为什么停了"的直接证据**。

| Span | 观测内容 |
|---|---|
| `workflow.node` | 工作流节点 |
| `guardrail.check` | 安全检查 |
| `human.approval` | 人工审批处理 |
| `checkpoint.save` | 状态持久化 |

**护栏与审批的 Span 状态必须与 Agent 结果状态分开**：
被护栏拦断时 HTTP 可能是 200，Agent 状态可能是 completed，
但业务上任务没完成。三套状态各管各的，不能互相覆盖。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import DURATION_BUCKETS, M_HUMAN_INTERVENTIONS, default_registry
from ..semantics import SpanKind
from ..tracing import Span, span

__all__ = [
    "approval_span",
    "checkpoint_save_span",
    "guardrail_span",
    "record_approval",
    "record_checkpoint",
    "record_guardrail",
    "record_workflow_node",
    "workflow_node_span",
]

M_GUARDRAIL = "agent_guardrail_checks_total"
M_CHECKPOINT = "agent_checkpoint_saves_total"
M_WORKFLOW_NODE = "agent_workflow_nodes_total"
M_WORKFLOW_DURATION = "agent_workflow_node_duration_seconds"


@asynccontextmanager
async def workflow_node_span(node: str, **attrs: Any) -> AsyncIterator[Span]:
    async with span(
        "workflow.node",
        kind=SpanKind.INTERNAL,
        attributes={"workflow.node": node, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def guardrail_span(name: str, **attrs: Any) -> AsyncIterator[Span]:
    async with span(
        "guardrail.check",
        kind=SpanKind.INTERNAL,
        attributes={"guardrail.name": name, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def approval_span(tool: str, **attrs: Any) -> AsyncIterator[Span]:
    """人工审批。等待时长要单独量——它通常远长于 Agent 自己的执行时间。"""

    async with span(
        "human.approval",
        kind=SpanKind.INTERNAL,
        attributes={"tool.name": tool, **attrs},
    ) as item:
        yield item


@asynccontextmanager
async def checkpoint_save_span(*, store: str = "", **attrs: Any) -> AsyncIterator[Span]:
    """状态持久化。Checkpoint 是**控制路径**，与允许丢弃的 Trace 可靠性策略不同。"""

    async with span(
        "checkpoint.save",
        kind=SpanKind.INTERNAL,
        attributes={"checkpoint.store": store or None, **attrs},
    ) as item:
        yield item


def record_workflow_node(
    *, node: str, status: str = "ok", duration_s: float | None = None
) -> None:
    registry = default_registry()
    registry.counter(M_WORKFLOW_NODE, tool=node, status=status)
    if duration_s is not None:
        registry.observe(
            M_WORKFLOW_DURATION, duration_s, buckets=DURATION_BUCKETS, tool=node
        )


def record_guardrail(*, name: str, action: str, status: str = "ok") -> None:
    """`action` 是 allow / block / redact / require_approval。"""

    default_registry().counter(M_GUARDRAIL, tool=name, status=action)


def record_approval(*, tool: str, decision: str, wait_s: float | None = None) -> None:
    registry = default_registry()
    registry.counter(M_HUMAN_INTERVENTIONS, tool=tool, status=decision)
    if wait_s is not None:
        registry.observe(
            "agent_approval_wait_seconds", wait_s, buckets=DURATION_BUCKETS, tool=tool
        )


def record_checkpoint(*, store: str, status: str = "ok", duration_s: float | None = None) -> None:
    registry = default_registry()
    registry.counter(M_CHECKPOINT, source=store, status=status)
    if duration_s is not None:
        registry.observe(
            "agent_checkpoint_save_duration_seconds",
            duration_s,
            buckets=DURATION_BUCKETS,
            source=store,
        )
