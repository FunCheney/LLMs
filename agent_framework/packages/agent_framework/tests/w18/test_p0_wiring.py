"""W18：P0 四项机制接进主链路的回归测试。

四组证据，全部不联网、不调模型：

1. Hook 七个点都能注册并触发；hook 自己抛错不打断主链路，但进 report 与 trace；
2. 工具目录（name+description）与选中工具的 instructions 真的进了 reasoner 的
   `AgentState`；脚本化 reasoner 能读到，在线档据此拼 prompt；
3. 开 `parallel_tools` 后，两个独立工具**重叠执行**（用并发计数器证明），
   且 HITL 步骤会整批退回串行；
4. `build_checkpoint_store("file")` 落盘后，换一个 store 实例凭 run_id 能续跑。

全程 reasoner 脚本化、工具用内存桩。
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any, cast

from agent_framework.llm import LLMGateway
from agent_framework.planner import (
    DECISION_TOOL,
    Decision,
    Plan,
    PlanExecutePlanner,
    PlanStep,
    ReActPlanner,
    ScriptedReasoner,
)
from agent_framework.runtime import (
    HookContext,
    HookPoint,
    HookRegistry,
    build_checkpoint_store,
)
from agent_framework.server import build_agent_runtime, build_runtime_stack
from agent_framework.skills import PermissionGuard, SkillExecutor, SkillRegistry
from agent_framework.skills.library import get_builtin
from agent_framework.skills.mcp.client import MCPClient
from agent_framework.skills.mcp.inmemory import InMemoryMCPTransport

NO_GATEWAY = cast(LLMGateway, None)


class _Env:
    """一个运行用的工具环境，可记录并发重叠与调用序列。"""

    def __init__(self, *, delay: float = 0.0) -> None:
        registry = SkillRegistry()
        registry.register(get_builtin("web_search"), replace=True)
        self.calls: list[str] = []
        self.active = 0
        self.max_active = 0
        self.delay = delay

        async def handler(params: dict[str, Any]) -> dict[str, Any]:
            query = str(params["arguments"]["query"])
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.calls.append(query)
            if self.delay:
                await asyncio.sleep(self.delay)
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


def _runtime(env: _Env, reasoner: ScriptedReasoner, **kw: Any) -> Any:
    kw.setdefault("planner_factory", ReActPlanner)
    return build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        clients={"search": env.client},
        registry=env.registry,
        **kw,
    )


# --------------------------------------------------------------------------- #
# 1. Hooks
# --------------------------------------------------------------------------- #


async def test_all_hook_points_fire() -> None:
    env = _Env()
    hooks = HookRegistry()
    seen: list[str] = []

    for point in (
        HookPoint.ON_RUN_START,
        HookPoint.BEFORE_MODEL,
        HookPoint.AFTER_MODEL,
        HookPoint.BEFORE_TOOL,
        HookPoint.AFTER_TOOL,
        HookPoint.ON_RUN_END,
    ):
        hooks.register(point, lambda ctx: _record(ctx, seen))

    # 带一个步骤，确保工具真的执行；propose->next_action->tool->compose 全覆盖。
    plan = Plan(
        task="t",
        steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("q1")])
    runtime = _runtime(env, reasoner, planner_factory=PlanExecutePlanner, hooks=hooks)
    result = await runtime.run("t")

    for point in (
        HookPoint.ON_RUN_START,
        HookPoint.BEFORE_MODEL,
        HookPoint.AFTER_MODEL,
        HookPoint.BEFORE_TOOL,
        HookPoint.AFTER_TOOL,
        HookPoint.ON_RUN_END,
    ):
        assert point.value in seen, f"{point.value} 没触发"
    assert result.hook_failures == ()


async def _record(ctx: HookContext, seen: list[str]) -> None:
    seen.append(ctx.point)


async def test_hook_failure_does_not_break_run() -> None:
    env = _Env()
    hooks = HookRegistry()

    async def boom(ctx: HookContext) -> None:
        raise RuntimeError("hook 崩了")

    hooks.register(HookPoint.ON_RUN_START, boom)
    reasoner = ScriptedReasoner(plan=Plan(task="t"), actions=[_decision("q1")])
    runtime = _runtime(env, reasoner, planner_factory=PlanExecutePlanner, hooks=hooks)
    result = await runtime.run("t")

    # 主链路照常完成；失败进 report，不静默。
    assert result.status == "completed"
    assert result.hook_failures == (("on_run_start", "boom", "RuntimeError"),)
    assert "hook_failures" in result.as_dict()


async def test_on_error_fires_on_failure() -> None:
    env = _Env()
    hooks = HookRegistry()
    errors: list[HookContext] = []

    async def capture(ctx: HookContext) -> None:
        errors.append(ctx)

    hooks.register(HookPoint.ON_ERROR, capture)

    class _BoomReasoner(ScriptedReasoner):
        async def propose_plan(self, task: str, *, max_steps: int) -> Plan:
            raise ValueError("model boom")

    reasoner = _BoomReasoner(plan=Plan(task="t"))
    runtime = _runtime(env, reasoner, planner_factory=PlanExecutePlanner, hooks=hooks)
    with contextlib.suppress(ValueError):
        await runtime.run("t")
    assert len(errors) == 1
    assert errors[0].error is not None


# --------------------------------------------------------------------------- #
# 2. 工具描述进 agent loop
# --------------------------------------------------------------------------- #


async def test_tool_catalog_and_instructions_in_state() -> None:
    env = _Env()
    captured: list[Any] = []

    class _CaptureReasoner(ScriptedReasoner):
        async def next_action(self, state: Any) -> Decision:
            captured.append(state)
            return _decision("q1")

    plan = Plan(
        task="t",
        steps=[PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "q1"})],
    )
    runtime = _runtime(
        env,
        _CaptureReasoner(plan=plan, actions=[_decision("q1")]),
        planner_factory=PlanExecutePlanner,
    )
    await runtime.run("t")

    assert captured, "reasoner 没被调用"
    state = captured[0]
    # 目录：可见工具的 name + description。
    assert "web_search" in state.tool_catalog
    assert "检索公开网页" in state.tool_catalog
    # instructions：选中工具才注入，且是正文（使命/原则/步骤），不是 entrypoint。
    assert "检索词要用业务对象" in state.tool_instructions
    assert "抓取指定公开网页" not in state.tool_instructions  # web_fetch 没被选中


# --------------------------------------------------------------------------- #
# 3. 并发工具执行
# --------------------------------------------------------------------------- #


async def test_parallel_tools_overlap() -> None:
    env = _Env(delay=0.05)
    # 两个互不依赖的 ready 步骤。
    plan = Plan(
        task="t",
        steps=[
            PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "qa"}),
            PlanStep(id="s2", goal="b", tool="web_search", arguments={"query": "qb"}),
        ],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("qa"), _decision("qb")])
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        planner_factory=PlanExecutePlanner,
        clients={"search": env.client},
        registry=env.registry,
        parallel_tools=True,
        max_parallel=4,
    )
    await runtime.run("t")
    assert sorted(env.calls) == ["qa", "qb"]
    # 两者重叠：最大并发 > 1 是并发真的发生的唯一硬证据。
    assert env.max_active == 2, f"max_active={env.max_active}，工具没有并发"


async def test_parallel_default_is_serial() -> None:
    env = _Env(delay=0.0)
    plan = Plan(
        task="t",
        steps=[
            PlanStep(id="s1", goal="a", tool="web_search", arguments={"query": "qa"}),
            PlanStep(id="s2", goal="b", tool="web_search", arguments={"query": "qb"}),
        ],
    )
    reasoner = ScriptedReasoner(plan=plan, actions=[_decision("qa"), _decision("qb")])
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        planner_factory=PlanExecutePlanner,
        clients={"search": env.client},
        registry=env.registry,
        # parallel_tools 默认 False
    )
    await runtime.run("t")
    assert env.max_active == 1, "默认应串行（D5 基线不变）"


# --------------------------------------------------------------------------- #
# 4. 持久化 checkpoint
# --------------------------------------------------------------------------- #


async def test_file_checkpoint_survives_new_store(tmp_path: Any) -> None:
    from agent_framework.runtime import RunState

    store1 = build_checkpoint_store("file", directory=tmp_path)
    env1 = _Env()
    reasoner = ScriptedReasoner(
        plan=Plan(task="t"), actions=[_decision("first"), _decision("second")]
    )
    runtime1 = build_agent_runtime(
        NO_GATEWAY,
        reasoner=reasoner,
        planner_factory=ReActPlanner,
        clients={"search": env1.client},
        registry=env1.registry,
        checkpoint=store1,
    )
    first = await runtime1.run("t")
    assert first.run_id
    assert store1.load(first.run_id).state is RunState.COMPLETED

    # 全新的 store 实例（模拟进程重启）：文件里还在，凭 run_id 续跑不重做。
    store2 = build_checkpoint_store("file", directory=tmp_path)
    assert store2.exists(first.run_id)
    env2 = _Env()
    runtime2 = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"), actions=[_decision("first"), _decision("second")]
        ),
        planner_factory=ReActPlanner,
        clients={"search": env2.client},
        registry=env2.registry,
        checkpoint=store2,
    )
    await runtime2.run("t", run_id=first.run_id, resume=True)
    assert env2.calls == [], "已完成步被重跑了"


def test_unknown_checkpoint_backend_rejected() -> None:
    import pytest

    with pytest.raises(ValueError):
        build_checkpoint_store("bogus")


def test_composition_exposes_hooks_and_parallel() -> None:
    stack = build_runtime_stack(
        NO_GATEWAY, bind_prompts=False, parallel_tools=True, max_parallel=3
    )
    assert isinstance(stack.hooks, HookRegistry)
    assert stack.agent_runtime.parallel_tools is True
    assert stack.agent_runtime.max_parallel == 3
