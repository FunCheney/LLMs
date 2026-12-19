"""工具执行埋点：tool.execute.{name} Span 与工具层指标。

**参数与返回值默认不记录**。只记受控标签（`args_tag` / `observation_tag`）——
它们能回答"是不是同一组参数"，不能复原内容。要正文必须显式授权。

**并行工具**：每个工具 Span 各自绑定自己的 action_id 与 checkpoint_id，
在子协程内部 set/reset。即使 B 先于 A 完成，仍能还原原始决策顺序。

**`executor_called` 与 `replayed` 必须分开**：前者回答"是否真的进了执行器"，
后者回答"是否命中续跑跳过"。合成一个字段就分不清"没调用"和"调了但用了历史结果"。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from ..metrics import DURATION_BUCKETS, default_registry
from ..semantics import TOOL_CATEGORY, TOOL_NAME, SpanKind, tool_name
from ..tracing import Span, span

__all__ = ["record_tool_call", "tool_span"]


@asynccontextmanager
async def tool_span(
    tool: str, *, category: str = "local", action_id: str = "", **attrs: Any
) -> AsyncIterator[Span]:
    """一次工具执行。

    `category` 区分 local / mcp / sub_agent——三者的失败模式完全不同，
    混在一起统计会掩盖问题。
    """

    async with span(
        tool_name(tool),
        kind=SpanKind.TOOL,
        attributes={
            TOOL_NAME: tool,
            TOOL_CATEGORY: category,
            "agent.action_id": action_id or None,
            **attrs,
        },
    ) as item:
        yield item


def record_tool_call(
    *,
    tool: str,
    category: str = "local",
    status: str = "ok",
    duration_s: float | None = None,
    executor_called: bool = True,
) -> None:
    """记一次工具调用。

    续跑跳过（`executor_called=False`）**不计入实际调用量**——
    否则"实际调了几次工具"会被断点恢复放大。
    """

    if not executor_called:
        return
    registry = default_registry()
    registry.counter("agent_tool_calls_total", tool=tool, status=status)
    if duration_s is not None:
        registry.observe(
            "agent_tool_duration_seconds",
            duration_s,
            buckets=DURATION_BUCKETS,
            tool=tool,
        )
