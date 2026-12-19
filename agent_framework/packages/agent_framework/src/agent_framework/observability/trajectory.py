"""执行轨迹：Agent 做出了哪些决策和行动。

三层结构，各自解决不同的问题：

- `Node`    一次决策（规划 / 下一步 / 重规划 / 汇总）。`position` 是**逻辑顺序**。
- `Action`  一次工具动作。生命周期覆盖 selected → running → 终态，
            包含等待审批、续跑跳过、未调度等"没有真正执行"的分支。
- `ModelCall` / `ModelAttempt`  一次逻辑模型请求 / 一次真实上游尝试。

**为什么不直接扩展 `StepRecord`**：`StepRecord` 描述一次工具执行，无法表达
生成初始计划、重规划、模型直接给出答案、没有调用工具的决策、一次决策产生多次
模型请求、一次请求发生多次重试、多个工具并行、等待审批但尚未执行的动作。

**顺序约定**：计划 A、B 依次决策，工具 B 先完成。轨迹仍按 A、B 排，
完成时间由事件序号表达。不能用结束时间或参数摘要当主键——相同工具相同参数的
两次调用必须能分开。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from .events import Observation
from .snapshots import ContextSnapshot

__all__ = ["Action", "ModelAttempt", "ModelCall", "Node", "Trajectory"]


@dataclass(frozen=True, slots=True)
class Node:
    """一次决策节点。

    `phase` 对应 PlannerBase 的四个边界：propose_plan / next_action / replan / compose。
    自定义 Planner 绕过这四个方法时应显式调用同一接口，否则声明缺少决策覆盖，
    不能凭工具记录虚构决策。
    """

    node_id: str
    position: int
    phase: str
    started_at: datetime
    plan_step_id: str = ""
    plan_revision: int = 0
    turn: int | None = None
    batch_id: str = ""
    span_id: str = ""
    ended_at: datetime | None = None
    decision: str = ""
    plan_digest: str = ""
    error_code: str = ""


@dataclass(frozen=True, slots=True)
class Action:
    """一次工具动作。

    `executor_called` 与 `replayed` 必须分开：前者回答"是否真的进了执行器"，
    后者回答"是否命中续跑跳过"。把两者合成一个字段，就分不清"没调用"和
    "调了但用了历史结果"。

    `representation` 区分模型看到的是真实结果还是占位符。
    """

    action_id: str
    node_id: str
    tool: str
    status: str = "selected"
    span_id: str = ""
    code: str = ""
    started_at: datetime | None = None
    ended_at: datetime | None = None
    checkpoint_step_id: str = ""
    checkpoint_attempt: int | None = None
    args_tag: str = ""
    observation_tag: str = ""
    representation: str = ""
    executor_called: bool = False
    replayed: bool = False


@dataclass(frozen=True, slots=True)
class ModelCall:
    """一次逻辑模型请求。含重试与降级；`attempts` 才是真实上游调用数。

    可以无 node_id（Runtime 内部的辅助调用），此时靠 `purpose` 区分，
    避免把辅助请求算成一次决策。缓存命中允许零尝试。
    """

    call_id: str
    purpose: str
    status: str
    node_id: str = ""
    requested_model: str = ""
    snapshot_id: str = ""
    stream: bool = False
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class ModelAttempt:
    """一次真实上游调用。`attempt_no` 在整条候选链上连续编号，换 alias 也不归零。

    拿不到 usage 时 `cost_usd_micros` 留 None 并标 `usage_source="unknown"`，
    汇总时计入 unknown_cost_attempts，而不是当成 0——把未知当 0 会让总成本
    在故障期间看起来反而下降，正好在最需要成本数据时误导人。
    """

    call_id: str
    attempt_no: int
    provider: str
    model: str
    status: str
    usage_source: str = "unknown"
    span_id: str = ""
    error_code: str = ""
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd_micros: int | None = None


@dataclass(frozen=True, slots=True)
class Trajectory:
    """一次执行的有序决策与动作视图。查询单位是 execution_id，跨续跑按 ordinal 分段。"""

    nodes: tuple[Node, ...]
    actions: tuple[Action, ...]
    events: tuple[Observation, ...]
    calls: tuple[ModelCall, ...] = ()
    attempts: tuple[ModelAttempt, ...] = ()
    snapshots: tuple[ContextSnapshot, ...] = ()
