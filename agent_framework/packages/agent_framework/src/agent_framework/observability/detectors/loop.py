"""循环检测：连续多次执行相同工具和相同参数。

**这是最常见的 Agent 故障**：`react.py` 里同一个工具失败后持续重试直到预算耗尽。

判定口径：连续 N 个动作的 `(tool, args_tag)` 完全相同。
`args_tag` 是受控标签而不是原始参数——检测器不需要看正文，
只需要判断"是不是同一组参数"。

**为什么只认连续**：A→B→A→B 是交替，不一定是循环（可能是合理的对比查询）。
真正的循环是同一个动作原地打转。把交替也算进去会淹没真正的故障。

**与策略层的关系**：这里只产生 `Finding`，`action="trigger_replan"` 是**建议**。
真的重规划由 Planner 决定并自己记录。
"""

from __future__ import annotations

from typing import Any

from ..metrics import M_LOOPS, default_registry
from .base import Finding, Severity

__all__ = ["LoopDetector"]


class LoopDetector:
    name = "loop"

    def __init__(self, *, threshold: int = 3) -> None:
        if threshold < 2:
            raise ValueError("threshold must be at least 2")
        self.threshold = threshold

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        if len(actions) < self.threshold:
            return []

        findings: list[Finding] = []
        run_start = 0
        for index in range(1, len(actions) + 1):
            if index < len(actions) and _signature(actions[index]) == _signature(
                actions[run_start]
            ):
                continue
            length = index - run_start
            if length >= self.threshold:
                first = actions[run_start]
                findings.append(
                    Finding(
                        detector=self.name,
                        severity=(
                            Severity.WARNING
                            if length < self.threshold * 2
                            else Severity.CRITICAL
                        ),
                        code="repeated_action",
                        message=f"同一工具与参数连续执行 {length} 次",
                        evidence=(
                            ("tool", str(getattr(first, "tool", ""))),
                            ("repeat_count", length),
                            ("first_action_id", str(getattr(first, "action_id", ""))),
                            ("last_action_id", str(getattr(actions[index - 1], "action_id", ""))),
                        ),
                        action="trigger_replan",
                        count=length,
                    )
                )
                default_registry().counter(
                    M_LOOPS, tool=str(getattr(first, "tool", "")), detector=self.name
                )
            run_start = index
        return findings


def _signature(action: Any) -> tuple[str, str]:
    return (str(getattr(action, "tool", "")), str(getattr(action, "args_tag", "")))
