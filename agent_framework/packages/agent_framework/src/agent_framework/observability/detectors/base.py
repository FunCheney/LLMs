"""异常行为检测：观测层只发现、记录、给证据。

**两个层次必须分开**：

- **观测层**（本包）：发现异常、产生事件、记录证据。**不阻断任何东西**。
- **运行时策略层**（`planner/controls.py`、`multi_agent/handoff.py`）：
  决定是否重规划、终止、降级或请求人工介入。

两者独立演进。检测器变准不该改变执行语义；策略变严不该影响证据采集。
把"发现"和"处置"塞进同一个函数，最后一定分不清"是它拦的"还是"它只是看见了"。

**所有检测器都无副作用**：输入是轨迹切片，输出是 `Finding`。不抛异常，
不修改输入，不 await。检测失败最多是少一条诊断，绝不能影响主链路。

检测器清单（261215 §4.2）：

| 检测器 | 逻辑 |
|---|---|
| loop | 连续多次执行相同工具和相同参数 |
| no_progress | 多轮执行后任务状态没有有效变化 |
| retry | 同一错误反复出现 |
| context_growth | 上下文增长速度异常 |
| tool_misuse | 参数校验失败、工具选择不合理 |
| budget | Token 或成本预算即将耗尽 |
| goal_drift | 执行行为逐渐偏离原始任务 |
| redundant_call | 重复获取已经存在的信息 |
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

__all__ = ["Detector", "Finding", "Severity", "run_detectors"]


class Severity:
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class Finding:
    """一条诊断。

    `evidence` 只放受控标识（node_id / action_id / 序号），不放正文——
    诊断会进日志、进指标、进 Langfuse，不能成为新的泄露通道。

    `action` 是**建议**，不是已执行的动作。写 "trigger_replan" 不代表
    真的重规划了；真重规划了由 Planner 自己记。
    """

    detector: str
    severity: str
    code: str
    message: str
    evidence: tuple[tuple[str, Any], ...] = ()
    action: str = ""
    count: int = 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "evidence": dict(self.evidence),
            "action": self.action,
            "count": self.count,
        }

    @property
    def attributes(self) -> dict[str, Any]:
        """写进 Span 属性的形态。证据平铺，键名加 detector 前缀避免撞车。"""

        out: dict[str, Any] = {
            f"{self.detector}.detected": True,
            f"{self.detector}.code": self.code,
            f"{self.detector}.severity": self.severity,
            f"{self.detector}.count": self.count,
        }
        if self.action:
            out[f"{self.detector}.action"] = self.action
        for key, value in self.evidence:
            out[f"{self.detector}.{key}"] = value
        return out


class Detector(Protocol):
    """检测器协议。实现必须是纯函数式的：同样的输入给同样的输出。"""

    name: str

    def inspect(self, actions: list[Any], **context: Any) -> list[Finding]: ...


def run_detectors(
    detectors: list[Detector], actions: list[Any], **context: Any
) -> list[Finding]:
    """跑一组检测器。单个检测器抛错只记日志，不影响其他检测器与主链路。"""

    import logging

    log = logging.getLogger("agent_framework.observability.detectors")
    findings: list[Finding] = []
    for detector in detectors:
        try:
            findings.extend(detector.inspect(actions, **context))
        except Exception:  # noqa: BLE001 - 检测失败绝不影响主流程
            log.warning("detector failed name=%s", getattr(detector, "name", "?"), exc_info=True)
    return findings
