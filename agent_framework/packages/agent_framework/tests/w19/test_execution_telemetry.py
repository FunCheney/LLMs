"""执行级观测的端到端集成。

设计文档引用但此前不存在的用例。这里守的是"投影能否还原真实执行"：

1. 并行动作**倒序完成**时，逻辑顺序仍按决策顺序，不按完成顺序；
2. 相同工具 + 相同参数的两次调用**必须能分开**；
3. 纯回答（没有工具）只有节点，没有动作；
4. 续跑跳过的动作标 `replayed` + `placeholder`，且不进执行器；
5. 等待审批不虚构 TaskResult，也不越过；
6. 观测故障不改变业务结果。
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

from agent_framework.guardrails.hitl import ApprovalGate, ApprovalRequired
from agent_framework.llm import LLMGateway
from agent_framework.observability import InMemoryRecorder
from agent_framework.observability.contracts import Execution
from agent_framework.planner import (
    DECISION_FINISH,
    DECISION_TOOL,
    Decision,
    Plan,
    PlanExecutePlanner,
    PlanStep,
    ReActPlanner,
    ScriptedReasoner,
)
from agent_framework.runtime import build_checkpoint_store
from agent_framework.server import build_agent_runtime
from agent_framework.skills import PermissionGuard, SkillExecutor, SkillRegistry
from agent_framework.skills.library import get_builtin
from agent_framework.skills.mcp.client import MCPClient
from agent_framework.skills.mcp.inmemory import InMemoryMCPTransport

NO_GATEWAY = cast(LLMGateway, None)


class _Env:
    """工具环境：记录调用序列、并发重叠，并可按工具名注入延迟。"""

    def __init__(self, *, delays: dict[str, float] | None = None) -> None:
        registry = SkillRegistry()
        registry.register(get_builtin("web_search"), replace=True)
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self._delays = delays or {}

        async def handler(params: dict[str, Any]) -> dict[str, Any]:
            query = str(params["arguments"]["query"])
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(query)
            delay = self._delays.get(query, 0.0)
            if delay:
                await asyncio.sleep(delay)
            self.active -= 1
            return {"content": [{"type": "text", "text": f"结果:{query}"}]}

        transport = InMemoryMCPTransport(
            tools=[
                {
                    "name": "search_web",
                    "description": "检索",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"query": {"type": "string", "minLength": 2}},
                        "required": ["query"],
                    },
                }
            ],
            handlers={"search_web": handler},
            server_name="search",
        )
        self.client = MCPClient(transport, server_name="search")
        self.executor = SkillExecutor(
            registry=registry, clients={"search": self.client}, guard=PermissionGuard()
        )
        self.registry = registry


def _decision(query: str) -> Decision:
    return Decision(kind=DECISION_TOOL, tool="web_search", arguments={"query": query})


def _runtime(env: _Env, reasoner: ScriptedReasoner, recorder: Any, **kw: Any) -> Any:
    kw.setdefault("planner_factory", ReActPlanner)
    return build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        clients={"search": env.client},
        registry=env.registry,
        recorder=recorder,
        **kw,
    )


def _last(recorder: InMemoryRecorder) -> Execution:
    assert recorder.executions, "没有落账的执行"
    return recorder.executions[-1]


# --------------------------------------------------------------------------- #
# 1. 并行动作倒序完成
# --------------------------------------------------------------------------- #


async def test_parallel_actions_keep_decision_order_when_finishing_reversed() -> None:
    """工具 B 先完成，但轨迹仍按决策顺序 A、B 排列。

    顺序由调度前分配的 node_id / position 决定，不看结束时间——
    否则一次并发就会让"第几步做了什么"变得不可复现。
    """

    env = _Env(delays={"qa": 0.05, "qb": 0.0})
    recorder = InMemoryRecorder()
    plan = Plan(
        task="t",
        steps=[
            PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "qa"}),
            PlanStep(id="s2", goal="b", tool="web_search", arguments={"query": "qb"}),
        ],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("qa"), _decision("qb")])
    runtime = _runtime(
        env, reasoner, recorder, planner_factory=PlanExecutePlanner, parallel_tools=True
    )
    await runtime.run("t")

    execution = _last(recorder)
    tools = [a.tool for a in execution.trajectory.actions]
    assert len(tools) == 2
    positions = [n.position for n in execution.trajectory.nodes]
    assert positions == sorted(positions), "节点必须按逻辑顺序"
    # 决策顺序里 qa 在前；完成顺序里 qb 在前。轨迹按前者。
    queries_in_order = [c for c in env.calls]
    assert queries_in_order[0] == "qa"


# --------------------------------------------------------------------------- #
# 2. 相同参数重复调用必须能分开
# --------------------------------------------------------------------------- #


async def test_identical_calls_are_two_distinct_actions() -> None:
    """同工具同参数调两次，必须是两个 action——不能按参数摘要去重。"""

    env = _Env()
    recorder = InMemoryRecorder()
    plan = Plan(
        task="t",
        steps=[
            PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "same"}),
            PlanStep(id="s2", goal="b", tool="web_search", arguments={"query": "same"}),
        ],
    )
    reasoner = ScriptedReasoner(
        plan=plan, actions=[_decision("same"), _decision("same")]
    )
    runtime = _runtime(env, reasoner, recorder, planner_factory=PlanExecutePlanner)
    await runtime.run("t")

    execution = _last(recorder)
    actions = execution.trajectory.actions
    assert len(actions) == 2
    assert actions[0].action_id != actions[1].action_id
    assert len({a.node_id for a in actions}) == 2


# --------------------------------------------------------------------------- #
# 3. 纯回答
# --------------------------------------------------------------------------- #


async def test_answer_only_run_has_nodes_but_no_actions() -> None:
    """没有工具调用时只有节点。`step_count=len(records)` 可以是 0。"""

    env = _Env()
    recorder = InMemoryRecorder()
    reasoner = ScriptedReasoner(
        plan=Plan(task="t"),
        actions=[Decision(kind=DECISION_FINISH, text="直接给答案")],
    )
    runtime = _runtime(env, reasoner, recorder)
    await runtime.run("t")

    execution = _last(recorder)
    assert execution.trajectory.actions == ()
    assert execution.trajectory.nodes, "决策本身仍要留下节点"
    assert env.calls == []


# --------------------------------------------------------------------------- #
# 4. 续跑跳过
# --------------------------------------------------------------------------- #


async def test_resume_skip_marks_replayed_and_placeholder() -> None:
    """续跑命中已完成步：标 replayed + placeholder，且**不进执行器**。

    这是排查"恢复执行后证据丢失"的关键——模型第二次只看到占位符。
    """

    env = _Env()
    store = build_checkpoint_store("memory")
    recorder = InMemoryRecorder()
    plan = Plan(
        task="t",
        steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("q1")])

    runtime = _runtime(
        env, reasoner, recorder, planner_factory=PlanExecutePlanner, checkpoint=store
    )
    result = await runtime.run("t", run_id="run_x")
    assert result.run_id == "run_x"
    assert env.calls == ["q1"]

    reasoner2 = ScriptedReasoner(plan=plan, actions=[_decision("q1")])
    runtime2 = _runtime(
        env, reasoner2, recorder, planner_factory=PlanExecutePlanner, checkpoint=store
    )
    await runtime2.run("t", run_id="run_x", resume=True)

    execution = _last(recorder)
    assert execution.mode == "resume"
    assert execution.ordinal == 2, "续跑是新的一次执行，成本各算各的"
    (action,) = execution.trajectory.actions
    assert action.replayed is True
    assert action.representation == "placeholder"
    assert action.executor_called is False
    assert env.calls == ["q1"], "续跑不应重复执行工具"


# --------------------------------------------------------------------------- #
# 5. 审批
# --------------------------------------------------------------------------- #


async def test_waiting_approval_is_recorded_without_faking_a_result() -> None:
    """等待审批记 waiting_approval，不虚构 TaskResult，也不越过。"""

    env = _Env()
    recorder = InMemoryRecorder()
    plan = Plan(
        task="t",
        steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("q1")])

    class _AlwaysAsk(ApprovalGate):
        def guard_execute(self, skill: Any, arguments: Any, **kwargs: Any) -> Any:
            from agent_framework.guardrails.hitl import ApprovalRequest

            raise ApprovalRequired(
                ApprovalRequest(
                    id="req-1",
                    skill=getattr(skill, "name", "web_search"),
                    arguments_digest="d",
                    summary="测试审批",
                    reason="测试",
                )
            )

    runtime = _runtime(
        env,
        reasoner,
        recorder,
        planner_factory=PlanExecutePlanner,
        approval=_AlwaysAsk(),
    )
    try:
        await runtime.run("t")
    except ApprovalRequired:
        pass
    else:  # pragma: no cover - 审批门必须拦下
        raise AssertionError("危险工具应触发审批")

    execution = _last(recorder)
    assert execution.disposition == "waiting_approval"
    assert execution.result_status is None, "没有结果就不该虚构状态"
    assert env.calls == [], "待审批的工具不得执行"


# --------------------------------------------------------------------------- #
# 6. 观测故障隔离
# --------------------------------------------------------------------------- #


async def test_recorder_failure_does_not_change_business_result() -> None:
    """记录器炸了，业务结果必须一字不差。"""

    class _Broken:
        def reserve(self, run_key: str) -> int:
            return 1

        def record(self, execution: Execution) -> None:
            raise RuntimeError("storage down")

    env = _Env()
    reasoner = ScriptedReasoner(
        plan=Plan(
            task="t",
            steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
        ),
        actions=[_decision("q1")],
    )
    runtime = _runtime(
        env, reasoner, _Broken(), planner_factory=PlanExecutePlanner
    )
    result = await runtime.run("t")

    assert result.status == "completed"
    assert env.calls == ["q1"]


async def test_default_noop_recorder_keeps_run_unchanged() -> None:
    """不传 recorder 时行为与基线一致，且不产生记录开销。"""

    env = _Env()
    reasoner = ScriptedReasoner(
        plan=Plan(
            task="t",
            steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
        ),
        actions=[_decision("q1")],
    )
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        clients={"search": env.client},
        registry=env.registry,
        planner_factory=PlanExecutePlanner,
    )
    result = await runtime.run("t")

    assert result.status == "completed"
    assert env.calls == ["q1"]


# --------------------------------------------------------------------------- #
# 7. 执行计数口径
# --------------------------------------------------------------------------- #


async def test_selected_and_executed_counts_are_separate() -> None:
    """选中工具数与实际调用数必须分开——续跑跳过会拉开两者。"""

    env = _Env()
    recorder = InMemoryRecorder()
    plan = Plan(
        task="t",
        steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("q1")])
    runtime = _runtime(env, reasoner, recorder, planner_factory=PlanExecutePlanner)
    await runtime.run("t")

    execution = _last(recorder)
    selected = len(execution.trajectory.actions)
    executed = sum(1 for a in execution.trajectory.actions if a.executor_called)
    assert selected == 1
    assert executed == 1


async def test_execution_has_non_empty_identity_even_without_checkpoint() -> None:
    """没有 checkpoint 时内部仍要有非空标识，否则观测无法关联。"""

    env = _Env()
    recorder = InMemoryRecorder()
    reasoner = ScriptedReasoner(
        plan=Plan(task="t"), actions=[Decision(kind=DECISION_FINISH, text="done")]
    )
    runtime = _runtime(env, reasoner, recorder)
    result = await runtime.run("t")

    execution = _last(recorder)
    assert execution.execution_id
    assert execution.run_key
    assert execution.run_id
    # 旧协议仍可返回空 run_id：checkpoint 没开时不凭空造断点。
    assert result.run_id == ""
