"""冗余调用检测：重复获取已经存在的信息。

**与循环检测的区别**：循环是连续重复，冗余是**跨步骤**重复——第 2 步和第 9 步
查了同一份文档，中间已经查过别的东西了。这说明 Agent 没有记住已经拿到的信息，
或者上下文压缩把它挤掉了。

**这是上下文问题的强信号**：如果第 9 步的快照里确实有第 2 步的结果，
那是模型自己的问题；如果没有，那是上下文构建丢了信息。
配合 `ContextSnapshot` 的 manifest 就能区分这两种情况。
"""

from __future__ import annotations

from typing import Any

from .base import Finding, Severity

__all__ = ["RedundantCallDetector"]


class RedundantCallDetector:
    name = "redundant_call"

    def __init__(self, *, min_gap: int = 2) -> None:
        if min_gap < 1:
            raise ValueError("min_gap must be positive")
        self.min_gap = min_gap

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]:
        seen: dict[tuple[str, str], list[int]] = {}
        for index, action in enumerate(actions):
            key = (str(getattr(action, "tool", "")), str(getattr(action, "args_tag", "")))
            if not key[1]:
                continue
            seen.setdefault(key, []).append(index)

        findings: list[Finding] = []
        for (tool, _), positions in seen.items():
            if len(positions) < 2:
                continue
            gaps = [b - a for a, b in zip(positions, positions[1:], strict=False)]
            # 只报跨步骤的重复；紧邻的重复由 LoopDetector 负责，避免同一故障报两次。
            if max(gaps) < self.min_gap:
                continue
            findings.append(
                Finding(
                    detector=self.name,
                    severity=Severity.INFO,
                    code="redundant_call",
                    message=f"工具 {tool} 在 {len(positions)} 个不同步骤重复获取相同信息",
                    evidence=(
                        ("tool", tool),
                        ("occurrences", len(positions)),
                        ("max_gap", max(gaps)),
                    ),
                    action="check_context_retention",
                    count=len(positions),
                )
            )
        return findings
