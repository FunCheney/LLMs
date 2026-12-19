"""执行实例与记录协议。

`Execution` 是"一次实际运行"。一次逻辑任务（`Run`）可能对应多次 Execution：
审批等待 24 小时后由另一个 Worker 恢复执行，就是第二条 Execution，共享 run_id
但重新分配 execution_id、ordinal 与 trace。

**为什么不只用 run_id**：只按 run_id 记，就分不清第一次执行和恢复执行分别
产生了哪些成本、模型请求和工具调用。

**多个状态字段必须并存**，它们回答的是不同问题，可以同时成立：

| 字段 | 回答 |
|---|---|
| `disposition` | Runtime 外层怎么结束的 |
| | （returned / waiting_approval / cancelled / exception / interrupted） |
| `result_status` | 程序有没有正常执行完 |
| `stop_reason` | Agent 为什么停止 |
| `coverage` | 观测数据采集是否完整 |

典型例子：HTTP 200、disposition=returned、result_status=partial、
stop_reason=max_tokens、coverage=complete——五件事同时成立。

`task_outcome`（任务是否真的完成）**不在这里**：它由独立评测产出，
缺少验证结论时为 unknown，不能由完成状态推断。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from .trajectory import Trajectory

__all__ = ["Execution", "ExecutionUsage", "Recorder"]


@dataclass(frozen=True, slots=True)
class ExecutionUsage:
    """去重后的模型用量。成本只由 attempt 汇总，不与 Span / RunTrace / RequestLog 相加。

    四处都有成本数字时相加会造成重复计算。计费以独立账本为准。
    """

    model_calls: int
    model_attempts: int
    known_usd_micros: int
    unknown_cost_attempts: int
    known_input_tokens: int
    known_output_tokens: int

    @property
    def known_usd(self) -> float:
        return self.known_usd_micros / 1_000_000


@dataclass(frozen=True, slots=True)
class Execution:
    run_id: str
    run_key: str
    execution_id: str
    ordinal: int
    mode: str
    request_id: str
    trace_id: str
    span_id: str
    planner: str
    session_ref: str | None
    started_at: datetime
    ended_at: datetime
    disposition: str   # Runtime 外层怎么结束的
    result_status: str | None  # 程序有没有正常执行完
    stop_reason: str | None # Agent 为什么停止
    error_code: str | None
    checkpoint_state: str | None
    checkpoint_seq: int | None
    coverage: str  # 观测数据采集是否完整
    trajectory: Trajectory

    @property
    def usage(self) -> ExecutionUsage:
        """成本与用量只从去重后的尝试汇总。缓存命中零尝试、超时未知成本都如实反映。"""

        attempts = self.trajectory.attempts
        return ExecutionUsage(
            model_calls=len(self.trajectory.calls),
            model_attempts=len(attempts),
            known_usd_micros=sum(a.cost_usd_micros or 0 for a in attempts),
            unknown_cost_attempts=sum(1 for a in attempts if a.cost_usd_micros is None),
            known_input_tokens=sum(a.input_tokens or 0 for a in attempts),
            known_output_tokens=sum(a.output_tokens or 0 for a in attempts),
        )


class Recorder(Protocol):
    """Both methods must be local and non-blocking. Never perform network I/O here.

    采集失败绝不能触发模型或工具重试——观测是只读投影，不是执行依赖。
    """

    def reserve(self, run_key: str) -> int: ...
    def record(self, execution: Execution) -> None: ...
