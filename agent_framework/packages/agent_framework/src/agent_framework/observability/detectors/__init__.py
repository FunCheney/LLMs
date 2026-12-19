"""异常行为检测器集合。

**观测层只发现、记录、给证据，不阻断任何东西。**

处置权在运行时策略层（`planner/controls.py`、`multi_agent/handoff.py`）：
是否重规划、终止、降级或请求人工介入，由它们决定。两个层次独立演进——
检测器变准不该改变执行语义，策略变严不该影响证据采集。

`Finding.action` 是**建议**。写 `trigger_replan` 不代表真的重规划了；
真重规划了由 Planner 自己记录。
"""

from __future__ import annotations

from .base import Detector, Finding, Severity, run_detectors
from .budget import BudgetDetector
from .context_growth import ContextGrowthDetector
from .goal_drift import GoalDriftDetector
from .loop import LoopDetector
from .progress import NoProgressDetector
from .redundant_call import RedundantCallDetector
from .retry import RetryDetector
from .tool_misuse import ToolMisuseDetector

__all__ = [
    "BudgetDetector",
    "ContextGrowthDetector",
    "Detector",
    "Finding",
    "GoalDriftDetector",
    "LoopDetector",
    "NoProgressDetector",
    "RedundantCallDetector",
    "RetryDetector",
    "Severity",
    "ToolMisuseDetector",
    "build_detectors",
    "run_detectors",
]


def build_detectors(
    *,
    token_budget: int = 0,
    cost_budget_usd: float = 0.0,
    context_window: int = 0,
    loop_threshold: int = 3,
    progress_window: int = 3,
) -> list[Detector]:
    """装配默认检测器组。

    预算与窗口未知时传 0——对应检测器静默不产出 Finding，而不是用默认值瞎猜。
    """

    return [
        LoopDetector(threshold=loop_threshold),
        NoProgressDetector(window=progress_window),
        RetryDetector(),
        ToolMisuseDetector(),
        RedundantCallDetector(),
        ContextGrowthDetector(context_window=context_window),
        BudgetDetector(token_budget=token_budget, cost_budget_usd=cost_budget_usd),
        GoalDriftDetector(),
    ]
