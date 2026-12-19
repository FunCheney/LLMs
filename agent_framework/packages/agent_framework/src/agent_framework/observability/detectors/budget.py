"""预算检测：Token 或成本预算即将耗尽。

**"即将耗尽"比"已经耗尽"有用**：耗尽时任务已经失败了，检测只是事后确认。
在还剩 10% 时告警，策略层有机会降级、压缩上下文或请求人工介入。

**未知成本不能当作 0**。超时请求拿不到 usage，`cost_usd_micros` 是 None。
把未知当 0 会让预算检测在故障期间"看起来很宽裕"——正好在最需要它的时候失灵。
这里把未知尝试单独算作"风险敞口"，不并入已用额度。
"""

from __future__ import annotations

from typing import Any

from ..metrics import M_BUDGET_EXHAUSTIONS, default_registry
from .base import Finding, Severity

__all__ = ["BudgetDetector"]


class BudgetDetector:
    name = "budget"

    def __init__(self, *, token_budget: int = 0, cost_budget_usd: float = 0.0,
                 warn_ratio: float = 0.8) -> None:
        self.token_budget = int(token_budget)
        self.cost_budget_usd = float(cost_budget_usd)
        self.warn_ratio = min(max(float(warn_ratio), 0.0), 1.0)

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        findings: list[Finding] = []
        usage = context.get("usage")
        if usage is None:
            return findings

        known_tokens = int(getattr(usage, "known_input_tokens", 0) or 0) + int(
            getattr(usage, "known_output_tokens", 0) or 0
        )
        unknown_attempts = int(getattr(usage, "unknown_cost_attempts", 0) or 0)

        if self.token_budget > 0:
            findings.extend(
                self._check(
                    used=known_tokens,
                    budget=self.token_budget,
                    unit="tokens",
                    unknown=unknown_attempts,
                )
            )

        if self.cost_budget_usd > 0:
            findings.extend(
                self._check(
                    used=float(getattr(usage, "known_usd", 0.0) or 0.0),
                    budget=self.cost_budget_usd,
                    unit="usd",
                    unknown=unknown_attempts,
                )
            )

        return findings

    def _check(self, *, used: float, budget: float, unit: str, unknown: int) -> list[Finding]:
        ratio = used / budget if budget else 0.0
        if ratio < self.warn_ratio:
            return []

        exhausted = ratio >= 1.0
        severity = Severity.CRITICAL if exhausted else Severity.WARNING
        if exhausted:
            default_registry().counter(M_BUDGET_EXHAUSTIONS, detector=self.name)

        evidence: tuple[tuple[str, Any], ...] = (
            ("unit", unit),
            ("used", round(used, 6)),
            ("budget", round(budget, 6)),
            ("ratio", round(ratio, 4)),
        )
        if unknown:
            # 未知成本是风险敞口，不是零。单独列出，不并入 used。
            evidence = (*evidence, ("unknown_cost_attempts", unknown))

        return [
            Finding(
                detector=self.name,
                severity=severity,
                code="budget_exhausted" if exhausted else "budget_warning",
                message=(
                    f"{unit} 预算{'已耗尽' if exhausted else '即将耗尽'}"
                    f"（{used:.4f}/{budget:.4f}）"
                ),
                evidence=evidence,
                action="degrade" if not exhausted else "terminate",
            )
        ]
