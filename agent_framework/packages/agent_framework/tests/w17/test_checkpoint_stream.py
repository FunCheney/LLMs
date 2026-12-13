"""W17：Checkpoint 与流式事件接进 agent loop。

四组证据：
1. 续跑按 (tool, args_digest) 跳过已完成步，`RUNNING` 步重跑；
2. `WAITING_APPROVAL` 绝不越过（W10 红线在续跑路径上仍成立）；
3. 取消是软取消：当前步跑完、后续不再启动，断点留着；
4. 同一批 AgentEvent 既能落断点也能编 SSE 帧；协议层三个端点可用。

全程不联网、不调模型：reasoner 脚本化，工具用内存桩。
"""

from __future__ import annotations

from typing import Any, cast

import httpx
from agent_framework.guardrails import ApprovalGate, ApprovalRequired
from agent_framework.llm import LLMGateway
from agent_framework.planner import (
    DECISION_TOOL,
    Decision,
    Plan,
    ReActPlanner,
    ScriptedReasoner,
    args_digest,
)
from agent_framework.retrieval.acl import Principal
from agent_framework.runtime import (
    AgentEvent,
    AgentEventSink,
    AgentEventType,
    InMemoryCheckpointStore,
    Run,
    RunProjector,
    RunState,
    as_event_payload,
    event_of,
    step_key,
)
from agent_framework.server import RequestIDMiddleware, build_agent_runtime
from agent_framework.server.errors import install_error_handlers
from agent_framework.server.routes_agent import router as agent_router
from agent_framework.server.sse import decode_frame, encode_agent_event
from agent_framework.skills import PermissionGuard, SkillExecutor, SkillRegistry
from agent_framework.skills.library import get_builtin
from agent_framework.skills.mcp.client import MCPClient
from agent_framework.skills.mcp.inmemory import InMemoryMCPTransport
from fastapi import FastAPI

PRINCIPAL = Principal(subject_id="editor", groups=frozenset({"editor", "publisher"}))
NO_GATEWAY = cast(LLMGateway, None)


class _Env:
    """一次运行的内存工具环境。`calls` 精确记录真实副作用次数。"""

    def __init__(self) -> None:
        registry = SkillRegistry()
        self.skill = get_builtin("web_search")
        registry.register(self.skill, replace=True)
        self.calls: list[str] = []

        async def handler(params: dict[str, Any]) -> dict[str, Any]:
            self.calls.append(str(params["arguments"]["query"]))
            return {"content": [{"type": "text", "text": "结果"}]}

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
            registry=registry,
            clients={"search": self.client},
            guard=PermissionGuard(),
        )
        self.registry = registry


def _decision(query: str) -> Decision:
    return Decision(kind=DECISION_TOOL, tool="web_search", arguments={"query": query})


class _Collect(AgentEventSink):
    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    async def __call__(self, event: AgentEvent) -> None:
        self.events.append(event)


class _CancelAfterFirstTool(AgentEventSink):
    """第一个工具已经落完断点后再取消：验证"已完成步保留"。"""

    def __init__(self, store: InMemoryCheckpointStore, run_id: str) -> None:
        self.store = store
        self.run_id = run_id
        self.seen_tools = 0

    async def __call__(self, event: AgentEvent) -> None:
        if event.type is AgentEventType.TOOL_FINISHED:
            self.seen_tools += 1
        if event.type is AgentEventType.THINKING and self.seen_tools >= 1:
            self.store.cancel(self.run_id)


# --------------------------------------------------------------------------- #
# 1. 续跑：跳过已完成步，重跑结果未知步
# --------------------------------------------------------------------------- #


async def test_resume_skips_completed_steps() -> None:
    store = InMemoryCheckpointStore()
    env1 = _Env()
    runtime1 = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"),
            actions=[_decision("first"), _decision("second")],
        ),
        planner_factory=ReActPlanner,
        clients={"search": env1.client},
        registry=env1.registry,
        principal=PRINCIPAL,
        checkpoint=store,
    )
    first = await runtime1.run("跑一遍")
    assert env1.calls == ["first", "second"]
    assert first.run_id
    assert store.load(first.run_id).state is RunState.COMPLETED

    # 第二次用全新的工具环境：若真的重跑，calls 会非空。
    env2 = _Env()
    runtime2 = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"),
            actions=[_decision("first"), _decision("second")],
        ),
        planner_factory=ReActPlanner,
        clients={"search": env2.client},
        registry=env2.registry,
        principal=PRINCIPAL,
        checkpoint=store,
    )
    again = await runtime2.run("跑一遍", run_id=first.run_id, resume=True)

    assert env2.calls == []
    assert again.trace.step_count == 2
    assert all(record.replayed for record in again.trace.records)
    assert again.run_id == first.run_id


async def test_resume_reruns_interrupted_step_but_skips_completed() -> None:
    store = InMemoryCheckpointStore()
    digest_first = args_digest({"query": "first"})
    # 断点数据由投影器自己产生，避免手搓的 Run 与投影器的 step_id 口径不一致。
    projector, _ = RunProjector.start(store, "run_interrupt", "t")
    await projector(
        AgentEvent(
            type=AgentEventType.TOOL_STARTED,
            run_id="run_interrupt",
            step_id="s1",
            tool="web_search",
            data={"args_digest": digest_first},
        )
    )
    await projector(
        AgentEvent(
            type=AgentEventType.TOOL_FINISHED,
            run_id="run_interrupt",
            step_id="s1",
            tool="web_search",
            status="ok",
            data={"args_digest": digest_first},
        )
    )
    # 模拟进程死在第二步：留下一个 RUNNING 步，没有结果。
    projector.run.add_step("s2", "第二步", tool="web_search")
    projector.run.mark_step("s2", RunState.RUNNING)
    store.save(projector.run)

    env = _Env()
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"),
            actions=[_decision("first"), _decision("second")],
        ),
        planner_factory=ReActPlanner,
        clients={"search": env.client},
        registry=env.registry,
        principal=PRINCIPAL,
        checkpoint=store,
    )
    result = await runtime.run("续跑", run_id="run_interrupt", resume=True)

    assert env.calls == ["second"]
    assert [record.replayed for record in result.trace.records] == [True, False]


# --------------------------------------------------------------------------- #
# 2. 审批红线
# --------------------------------------------------------------------------- #


async def test_resume_never_bypasses_waiting_approval() -> None:
    store = InMemoryCheckpointStore()
    run = Run(run_id="run_approval", goal="t")
    run.start()
    run.add_step("s1", "发布", tool="publish_post")
    run.mark_step("s1", RunState.WAITING_APPROVAL)
    store.save(run)

    projector, skip = RunProjector.start(store, "run_approval", "t", resume=True)
    assert skip == frozenset()
    assert projector.run.step("s1").state is RunState.WAITING_APPROVAL
    # WAITING_APPROVAL 不在 _INTERRUPTED 里：续跑不会把它标成 TOOL_FAILED 重跑。
    assert step_key("publish_post", "") not in skip


async def test_unapproved_dangerous_tool_still_raises_with_gate() -> None:
    """断点开着也不改变 W15 的审批语义：未批 → ApprovalRequired → 不执行。"""

    registry = SkillRegistry()
    skill = get_builtin("publish_post")
    registry.register(skill, replace=True)
    calls: list[str] = []

    async def handler(params: dict[str, Any]) -> dict[str, Any]:
        calls.append("publish")
        return {"content": [{"type": "text", "text": "ok"}]}

    transport = InMemoryMCPTransport(
        tools=[
            {
                "name": "publish_post",
                "description": "发布",
                "inputSchema": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
                    "required": ["title", "body"],
                },
            }
        ],
        handlers={"publish_post": handler},
        server_name="workspace",
    )
    events = _Collect()
    from agent_framework.planner import StepRunner

    runner = StepRunner(
        SkillExecutor(
            registry=registry,
            clients={"workspace": MCPClient(transport, server_name="workspace")},
            guard=PermissionGuard(),
        ),
        principal=PRINCIPAL,
        stage="publish",
        approval=ApprovalGate(),
        events=events,
    )

    try:
        await runner.run(
            Decision(
                kind=DECISION_TOOL,
                tool="publish_post",
                arguments={"title": "标题", "body": "b" * 60},
            )
        )
    except ApprovalRequired:
        pass
    else:
        raise AssertionError("未审批的发布动作不该通过")

    assert calls == []
    assert [event.type for event in events.events] == [AgentEventType.APPROVAL_REQUIRED]


# --------------------------------------------------------------------------- #
# 3. 取消
# --------------------------------------------------------------------------- #


async def test_cancel_stops_later_steps_and_keeps_checkpoint() -> None:
    store = InMemoryCheckpointStore()
    env = _Env()
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"),
            actions=[_decision("first"), _decision("second"), _decision("third")],
        ),
        planner_factory=ReActPlanner,
        clients={"search": env.client},
        registry=env.registry,
        principal=PRINCIPAL,
        checkpoint=store,
        events=_CancelAfterFirstTool(store, "run_cancel"),
    )
    result = await runtime.run("取消测试", run_id="run_cancel")

    assert env.calls == ["first"]
    assert result.status == "aborted"
    assert result.stop_reason == "cancelled"
    cancelled_run = store.load("run_cancel")
    assert cancelled_run.state is RunState.CANCELLED
    done = [
        step
        for step in cancelled_run.steps
        if not step.step_id.startswith("__") and step.state is RunState.COMPLETED
    ]
    assert len(done) == 1


# --------------------------------------------------------------------------- #
# 4. 事件 → SSE 与协议端点
# --------------------------------------------------------------------------- #


async def test_events_are_decodable_sse_frames() -> None:
    env = _Env()
    collect = _Collect()
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"), actions=[_decision("first")], compose_text="答案"
        ),
        planner_factory=ReActPlanner,
        clients={"search": env.client},
        registry=env.registry,
        principal=PRINCIPAL,
        events=collect,
    )
    await runtime.run("流式测试")

    kinds = [event.type for event in collect.events]
    assert kinds[0] is AgentEventType.RUN_STARTED
    assert kinds[-1] is AgentEventType.RUN_FINISHED
    assert AgentEventType.THINKING in kinds
    assert AgentEventType.TOOL_STARTED in kinds
    assert AgentEventType.TOOL_FINISHED in kinds

    for event in collect.events:
        frame = encode_agent_event(event, request_id="req-1")
        name, payload = decode_frame(frame)
        assert name == event.type.value
        assert payload["request_id"] == "req-1"
        assert payload["type"] == event.type.value
        assert event_of(as_event_payload(event)).type is event.type


async def test_http_stream_run_status_and_cancel() -> None:
    store = InMemoryCheckpointStore()
    env = _Env()
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(
            plan=Plan(task="t"),
            actions=[_decision("first"), _decision("second")],
        ),
        planner_factory=ReActPlanner,
        clients={"search": env.client},
        registry=env.registry,
        principal=PRINCIPAL,
        checkpoint=store,
    )
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.state.agent_runtime = runtime
    app.state.checkpoint = store
    app.include_router(agent_router)
    install_error_handlers(app)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        with_stream = await client.post(
            "/v1/agent/run",
            json={"task": "流", "run_id": "run_http", "stream": True},
        )
        assert with_stream.status_code == 200
        assert with_stream.headers["content-type"].startswith("text/event-stream")
        names = [
            line[len("event: ") :]
            for line in with_stream.text.splitlines()
            if line.startswith("event: ")
        ]
        assert names[0] == "run_started"
        assert "tool_started" in names
        assert names[-2] == "run_finished"
        assert names[-1] == "result"

        status = await client.get("/v1/agent/runs/run_http")
        assert status.status_code == 200
        assert status.json()["state"] == "completed"
        assert status.json()["timeline"]["rows"]

        cancelled = await client.post("/v1/agent/runs/run_http/cancel")
        assert cancelled.status_code == 200
        # 终态不能被取消：这是 W11 的状态机红线。
        assert cancelled.json()["state"] == "completed"

        missing = await client.get("/v1/agent/runs/not_there")
        assert missing.status_code == 404


async def test_default_runtime_has_no_events_and_no_checkpoint() -> None:
    """W13–W16 基线：直接 build_agent_runtime 时一个事件都不发、不落断点。"""

    env = _Env()
    runtime = build_agent_runtime(
        NO_GATEWAY,
        reasoner=ScriptedReasoner(plan=Plan(task="t"), actions=[_decision("first")]),
        planner_factory=ReActPlanner,
        clients={"search": env.client},
        registry=env.registry,
        principal=PRINCIPAL,
    )
    result = await runtime.run("基线")

    assert result.run_id == ""
    assert env.calls == ["first"]
    assert result.status == "completed"
