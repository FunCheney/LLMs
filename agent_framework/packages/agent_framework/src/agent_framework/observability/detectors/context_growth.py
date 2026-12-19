"""上下文增长检测：增长速度异常。

**为什么重要**：上下文膨胀是 Agent 崩溃的前兆。工具返回内容过长挤掉关键信息、
历史对话占满窗口——这些在回答错误之前就已经发生了。

判定口径：相邻快照的 `estimated_tokens` 增速超过阈值，或单次增长占窗口比例过大。

**只用 `estimated_tokens`**：预算估计、分片估计、provider 报告的 `input_tokens`
是三个不同口径，**不能强求可加**，也不该混用。这里只认快照自带的估计值，
它与快照的 manifest 同源，可比。
"""

from __future__ import annotations

from typing import Any

from ..metrics import M_CONTEXT_TOKENS, default_registry
from .base import Finding, Severity

__all__ = ["ContextGrowthDetector"]


class ContextGrowthDetector:
    name = "context_growth"

    def __init__(
        self, *, growth_ratio: float = 0.5, window: int = 3, context_window: int = 0
    ) -> None:
        self.growth_ratio = float(growth_ratio)
        self.window = max(2, int(window))
        self.context_window = int(context_window)

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        snapshots = context.get("snapshots") or []
        sizes = [
            int(getattr(item, "estimated_tokens", 0) or 0)
            for item in snapshots
            if getattr(item, "estimated_tokens", None) is not None
        ]
        if len(sizes) < 2:
            return []

        for value in sizes:
            default_registry().observe(M_CONTEXT_TOKENS, float(value), detector=self.name)

        findings: list[Finding] = []
        recent = sizes[-self.window :]
        first, last = recent[0], recent[-1]
        if first <= 0:
            return findings

        growth = (last - first) / first
        if growth < self.growth_ratio:
            return findings

        evidence: tuple[tuple[str, Any], ...] = (
            ("from_tokens", first),
            ("to_tokens", last),
            ("growth_ratio", round(growth, 4)),
            ("samples", len(recent)),
        )
        if self.context_window > 0:
            evidence = (*evidence, ("window_fill", round(last / self.context_window, 4)))

        findings.append(
            Finding(
                detector=self.name,
                severity=Severity.WARNING,
                code="context_growth",
                message=f"上下文在 {len(recent)} 次调用内增长 {growth:.0%}",
                evidence=evidence,
                action="compress",
            )
        )
        return findings
