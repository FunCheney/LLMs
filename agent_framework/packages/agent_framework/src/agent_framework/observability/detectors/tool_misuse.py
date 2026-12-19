"""工具误用检测：参数校验失败、工具选择不合理。

两类信号：

1. **参数校验失败**（`INVALID_ARGUMENT` 之类）：模型没理解工具契约。
   这是可修的——把 schema 的约束写进工具描述通常能解决。
2. **工具选择不合理**：选了需要审批的工具然后被拒、选了不存在的工具。
   前者是策略问题，后者是工具目录注入问题。

**为什么不检测"选错工具"**：没有业务语义时无法判断"错"。
工具选择正确率属于**质量层**，必须由独立评测产出，不能从执行日志推断。
这里只抓有明确证据的误用形态。
"""

from __future__ import annotations

from typing import Any

from .base import Finding, Severity

__all__ = ["ToolMisuseDetector"]

# 参数校验类错误码。命中即说明模型没理解工具契约。
_ARGUMENT_CODES = frozenset(
    {"INVALID_ARGUMENT", "VALIDATION_ERROR", "SCHEMA_ERROR", "BAD_REQUEST", "invalid_argument"}
)
# 选择类错误码。
_SELECTION_CODES = frozenset({"TOOL_NOT_FOUND", "UNKNOWN_TOOL", "PERMISSION_DENIED", "DENIED"})


class ToolMisuseDetector:
    name = "tool_misuse"

    def __init__(self, *, threshold: int = 2) -> None:
        if threshold < 1:
            raise ValueError("threshold must be positive")
        self.threshold = threshold

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        findings: list[Finding] = []

        argument_failures = [
            item
            for item in actions
            if str(getattr(item, "code", "") or "") in _ARGUMENT_CODES
        ]
        if len(argument_failures) >= self.threshold:
            tools = sorted({str(getattr(i, "tool", "")) for i in argument_failures})
            findings.append(
                Finding(
                    detector=self.name,
                    severity=Severity.WARNING,
                    code="argument_validation_failure",
                    message=f"{len(argument_failures)} 次参数校验失败",
                    evidence=(
                        ("occurrences", len(argument_failures)),
                        ("tools", ",".join(tools)),
                    ),
                    action="clarify_schema",
                    count=len(argument_failures),
                )
            )

        selection_failures = [
            item
            for item in actions
            if str(getattr(item, "code", "") or "") in _SELECTION_CODES
        ]
        if selection_failures:
            findings.append(
                Finding(
                    detector=self.name,
                    severity=Severity.WARNING,
                    code="tool_selection_failure",
                    message=f"{len(selection_failures)} 次工具选择失败",
                    evidence=(
                        ("occurrences", len(selection_failures)),
                        (
                            "tools",
                            ",".join(
                                sorted({str(getattr(i, "tool", "")) for i in selection_failures})
                            ),
                        ),
                    ),
                    action="review_tool_catalog",
                    count=len(selection_failures),
                )
            )

        return findings
