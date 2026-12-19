"""目标漂移检测：执行行为逐渐偏离原始任务。

**这是八个检测器里最弱的一个，刻意如此**。

判定目标漂移需要理解"原始任务要什么"，而这需要业务语义或评审模型。
没有这些时，任何判定都是猜测。所以这里只做**可验证的弱信号**：

- 动作里反复出现与任务标识无关的工具；
- 后期动作的工具集合与前期完全不相交。

**真正的目标漂移判定属于质量层**，由评测产出（`eval_constraint_satisfaction`）。
这里给的 `severity` 永远是 `info`——它只是提示"值得看一眼"，
不参与任何自动处置。

宁可漏报也不误报：误报的目标漂移会让 Agent 被错误地终止，
而那通常是任务本身的正常探索。
"""

from __future__ import annotations

from typing import Any

from .base import Finding, Severity

__all__ = ["GoalDriftDetector"]


class GoalDriftDetector:
    name = "goal_drift"

    def __init__(self, *, min_actions: int = 6, overlap_ratio: float = 0.0) -> None:
        self.min_actions = max(4, int(min_actions))
        self.overlap_ratio = float(overlap_ratio)

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        if len(actions) < self.min_actions:
            return []

        half = len(actions) // 2
        early = {str(getattr(i, "tool", "")) for i in actions[:half]}
        late = {str(getattr(i, "tool", "")) for i in actions[half:]}
        early.discard("")
        late.discard("")

        if not early or not late:
            return []

        overlap = len(early & late) / len(early | late)
        if overlap > self.overlap_ratio:
            return []

        return [
            Finding(
                detector=self.name,
                severity=Severity.INFO,
                code="tool_set_divergence",
                message=(
                    f"前后半段工具集合无交集（重叠度 {overlap:.0%}），"
                    "可能偏离原始任务，也可能只是正常探索"
                ),
                evidence=(
                    ("overlap_ratio", round(overlap, 4)),
                    ("early_tools", ",".join(sorted(early))),
                    ("late_tools", ",".join(sorted(late))),
                ),
                action="review_goal_alignment",
            )
        ]
