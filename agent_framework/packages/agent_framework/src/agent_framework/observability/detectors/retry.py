"""重试检测：同一错误反复出现。

**与循环检测的区别**：循环看 `(tool, args)` 重复，重试看 `code` 重复。
参数每次都变但错误码一直是 `INVALID_ARGUMENT`，是重试而不是循环——
它说明模型没理解错误信息，或者错误信息根本没进下一轮上下文。

**"上一轮错误信息未进入下一轮模型上下文"是最常见的根因**。
这条 Finding 的 `action` 是 `surface_error`：把错误信息显式放回上下文，
比让模型盲目重试更可能收敛。
"""

from __future__ import annotations

from typing import Any

from .base import Finding, Severity

__all__ = ["RetryDetector"]


class RetryDetector:
    name = "retry"

    def __init__(self, *, threshold: int = 3) -> None:
        if threshold < 2:
            raise ValueError("threshold must be at least 2")
        self.threshold = threshold

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        counts: dict[str, list[Any]] = {}
        for action in actions:
            code = str(getattr(action, "code", "") or "")
            if not code:
                continue
            counts.setdefault(code, []).append(action)

        findings: list[Finding] = []
        for code, items in counts.items():
            if len(items) < self.threshold:
                continue
            tools = sorted({str(getattr(i, "tool", "")) for i in items})
            findings.append(
                Finding(
                    detector=self.name,
                    severity=(
                        Severity.WARNING
                        if len(items) < self.threshold * 2
                        else Severity.CRITICAL
                    ),
                    code="repeated_error",
                    message=f"错误 {code} 出现 {len(items)} 次",
                    evidence=(
                        ("error_code", code),
                        ("occurrences", len(items)),
                        ("tools", ",".join(tools)),
                    ),
                    action="surface_error",
                    count=len(items),
                )
            )
        return findings
