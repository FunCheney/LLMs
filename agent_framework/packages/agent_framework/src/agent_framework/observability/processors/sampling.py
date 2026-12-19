"""采样：分级策略。

**为什么不能一刀切**：Agent 的数据量远大于普通 HTTP 日志，尤其带完整上下文时。
但"省存储"和"出问题时查得到"是冲突的，所以按数据重要性分级。

| 数据 | 策略 |
|---|---|
| 基础 Metrics、Run 摘要、成本记录 | 全量 |
| 正常 Trace | 初始 5%～10% |
| 错误 Trace、超慢 Trace、循环与预算耗尽 | 尽量全量保留 |
| 用户负反馈 | 支持关联留存 |
| 完整 Prompt | 默认关闭，按策略授权 |
| 安全审计 | 独立持久化，**不参与普通采样** |

**三个必须记住的坑**：

1. **绝不按单 span 采样**。按 span 采样会导出一半节点，Langfuse 里全是孤儿。
   采样按 trace 分组，在根 span 结束时一次性裁决。
2. **成本核算与成功率不能依赖经过尾部采样的 Trace**。错误 trace 被优先保留，
   会引入统计偏差——成功率会被系统性低估。
3. **用户负反馈晚于任务结束**。已经采样丢弃的数据无法恢复，需要短期原始轨迹
   缓冲或独立的受控留存机制。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

__all__ = ["SamplingDecision", "TailSampler", "should_keep"]


@dataclass(frozen=True, slots=True)
class SamplingDecision:
    keep: bool
    reason: str


def should_keep(trace_id: str, ratio: float) -> bool:
    """按 `sha256(trace_id)` 确定性抽样。

    同一 trace 重跑结论一致，不会因随机数导致"这次有、下次没有"——
    可复现是排障的前提。
    """

    if ratio >= 1.0:
        return True
    if ratio <= 0.0:
        return False
    digest = hashlib.sha256(trace_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < ratio


class TailSampler:
    """尾部采样：整条 trace 齐了之后才裁决。

    `force_keep` 是**语义失败**标记，不是 HTTP 失败：
    业务失败、异常循环、预算耗尽要在 root 结束前打标，由这里读取。
    HTTP 200 + 预算耗尽必须保留——这正是最需要查的那类。
    """

    def __init__(
        self,
        *,
        ratio: float = 0.1,
        slow_threshold_ms: float = 3000.0,
        always_keep_errors: bool = True,
        always_keep_slow: bool = True,
    ) -> None:
        self.ratio = min(max(float(ratio), 0.0), 1.0)
        self.slow_threshold_ms = float(slow_threshold_ms)
        self.always_keep_errors = always_keep_errors
        self.always_keep_slow = always_keep_slow
        self.discarded = 0

    def decide(self, trace_id: str, spans: list[Any]) -> SamplingDecision:
        if self.ratio >= 1.0:
            return SamplingDecision(True, "ratio_full")

        if self.always_keep_errors and any(
            getattr(item, "status", "") == "error" for item in spans
        ):
            return SamplingDecision(True, "error")

        if any(
            _semantic_failure(getattr(item, "attributes", {}) or {}) for item in spans
        ):
            return SamplingDecision(True, "semantic_failure")

        if self.always_keep_slow and any(
            getattr(item, "latency_ms", 0.0) >= self.slow_threshold_ms for item in spans
        ):
            return SamplingDecision(True, "slow")

        if should_keep(trace_id, self.ratio):
            return SamplingDecision(True, "sampled")

        self.discarded += 1
        return SamplingDecision(False, "sampled_out")


def _semantic_failure(attributes: dict[str, Any]) -> bool:
    """语义失败：程序跑完了但任务没完成。

    与 `span.status == "error"` 是两件事。HTTP 200 + 预算耗尽属于这一类。
    """

    if attributes.get("agent.result_status") in ("aborted", "failed", "partial"):
        return True
    if attributes.get("agent.disposition") in ("exception", "interrupted"):
        return True
    return bool(attributes.get("agent.loop_detected")) or bool(
        attributes.get("agent.budget_exhausted")
    )
