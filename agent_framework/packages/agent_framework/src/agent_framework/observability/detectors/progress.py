"""无进展检测：多轮执行后任务状态没有有效变化。

**与循环检测的区别**：循环是"重复同一个动作"，无进展是"动作一直在变但没推进"。
后者更隐蔽——工具调用看起来很热闹，实际上没拿到新信息。

判定口径：滑动窗口内没有任何动作产生有效结果。有效结果指
`status == "ok"` 且不是续跑跳过的占位符（`representation != "placeholder"`）。

**为什么排除占位符**：续跑跳过的动作返回"[checkpoint] 已完成步，续跑跳过"，
它不是新信息。把它算成进展，会让断点恢复后的空转看起来一切正常——
这正是 261218 §4.4 那个典型排障案例要抓的东西。
"""

from __future__ import annotations

from typing import Any

from .base import Finding, Severity

__all__ = ["NoProgressDetector"]


class NoProgressDetector:
    name = "no_progress"

    def __init__(self, *, window: int = 3) -> None:
        if window < 2:
            raise ValueError("window must be at least 2")
        self.window = window

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        if len(actions) < self.window:
            return []

        tail = actions[-self.window :]
        if any(_is_progress(item) for item in tail):
            return []

        return [
            Finding(
                detector=self.name,
                severity=Severity.WARNING,
                code="no_effective_result",
                message=f"最近 {self.window} 个动作均未产生有效结果",
                evidence=(
                    ("window", self.window),
                    ("first_action_id", str(getattr(tail[0], "action_id", ""))),
                    ("last_action_id", str(getattr(tail[-1], "action_id", ""))),
                    ("statuses", ",".join(str(getattr(i, "status", "")) for i in tail)),
                ),
                action="trigger_replan",
                count=self.window,
            )
        ]


def _is_progress(action: Any) -> bool:
    if str(getattr(action, "status", "")) != "ok":
        return False
    # 续跑跳过的占位符不是新信息。
    if str(getattr(action, "representation", "")) == "placeholder":
        return False
    return bool(getattr(action, "executor_called", False))
