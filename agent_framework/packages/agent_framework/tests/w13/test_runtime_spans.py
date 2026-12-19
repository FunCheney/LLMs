"""W13 运行时观测：四级 Span 树 / Span Events / 主体维度 / HTTP 端点。

这一组补的是「结构层」证据：ADR-W13-01 把 §3.1 的四级命名落到了代码里，
但「名字改了」不等于「树真的长出来了」。所以这里从三个高度各取一次样：

1. `semantics.py` 是唯一口径表，旧名只留在兼容映射里；
2. `span()` / `add_event()` / `run_scope()` 能拼出完整的四级树与时间点；
3. `RequestIDMiddleware` 与 `/v1/agent/run` 在生产入口上真的产出 root / step / tool 三层。

全程不联网、不调真模型：planner 用 `ScriptedReasoner`，工具用进程内只读桩。
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

import httpx
import pytest
from agent_framework.llm import LLMGateway
from agent_framework.observability import (
    bind_checkpoint,
    current_checkpoint_id,
    current_session_id,
    current_tenant_id,
    current_user_id,
    run_scope,
    trace_scope,
)
from agent_framework.observability.semantics import (
    A_FINISH_REASON,
    A_SESSION_ID,
    A_STEP_INDEX,
    A_TENANT_ID,
    A_TOTAL_STEPS,
    A_USER_ID,
    AGENT_RUN,
    AGENT_STEP,
    EVENT_FIRST_TOKEN,
    GEN_AI_CHAT,
    LEGACY_NAMES,
    TOOL_EXECUTE,
    SpanKind,
    step_name,
    tool_name,
)
from agent_framework.observability.tracing import (
    InMemoryExporter,
    add_event,
    configure_exporter,
    current_span,
    span,
)
from agent_framework.planner import Decision, Plan, PlanStep, ScriptedReasoner
from agent_framework.server import RequestIDMiddleware, build_agent_runtime, router
from fastapi import FastAPI
from fastapi.responses import JSONResponse


@pytest.fixture
def exporter() -> Iterator[InMemoryExporter]:
    target = InMemoryExporter()
    previous = configure_exporter(target)

    try:
        yield target
    finally:
        configure_exporter(previous)


# --------------------------------------------------------------------------- #
# 1. 语义口径
# --------------------------------------------------------------------------- #


def test_four_level_names_come_from_single_table() -> None:
    """旧名只允许出现在兼容映射里，新埋点一律取 `semantics.py`。"""

    assert AGENT_RUN == "agent.run"
    assert step_name(3) == "agent.step.3"
    assert GEN_AI_CHAT == "gen_ai.chat"
    assert tool_name("web_search") == "tool.execute.web_search"
    assert LEGACY_NAMES == {
        "llm.call": GEN_AI_CHAT,
        "request": AGENT_RUN,
        "task.step": AGENT_STEP,
    }


# --------------------------------------------------------------------------- #
# 2. 树与事件
# --------------------------------------------------------------------------- #


async def test_four_level_tree_shares_trace_and_parent(exporter: InMemoryExporter) -> None:
    with trace_scope("trace_w13"):
        async with span(AGENT_RUN, kind=SpanKind.AGENT) as root, span(
            step_name(1), kind=SpanKind.AGENT, attributes={A_STEP_INDEX: 1}
        ) as step_span:
            assert step_span.name == "agent.step.1"
            async with span(GEN_AI_CHAT, kind=SpanKind.GENERATION):
                pass
            async with span(tool_name("web_search"), kind=SpanKind.TOOL):
                pass

    by_name = {item.name: item for item in exporter.spans}
    assert set(by_name) == {
        AGENT_RUN,
        "agent.step.1",
        GEN_AI_CHAT,
        "tool.execute.web_search",
    }
    assert all(item.trace_id == "trace_w13" for item in exporter.spans)
    assert by_name[AGENT_RUN].parent_span_id is None
    assert by_name["agent.step.1"].parent_span_id == root.span_id
    assert by_name[GEN_AI_CHAT].parent_span_id == by_name["agent.step.1"].span_id
    assert by_name["tool.execute.web_search"].parent_span_id == by_name[
        "agent.step.1"
    ].span_id
    assert by_name[GEN_AI_CHAT].kind == SpanKind.GENERATION
    assert by_name["tool.execute.web_search"].kind == SpanKind.TOOL


async def test_events_attach_to_current_span_only(exporter: InMemoryExporter) -> None:
    """护栏 / HITL 不持有 Span 对象也能打事件；没有当前 span 时静默跳过。"""

    assert current_span() is None
    add_event(EVENT_FIRST_TOKEN, latency_ms=1.0)  # 无 span：不抛

    with trace_scope("trace_evt"):
        async with span(GEN_AI_CHAT, kind=SpanKind.GENERATION) as item:
            add_event(EVENT_FIRST_TOKEN, latency_ms=12.5, dropped=None)
            assert len(item.events) == 1
            assert item.events[0].name == EVENT_FIRST_TOKEN
            # None 属性要被丢掉，否则看板里全是 null 列
            assert item.events[0].attributes == {"latency_ms": 12.5}

    assert current_span() is None
    add_event(EVENT_FIRST_TOKEN)  # 退出后同样不抛
    assert [event.name for event in exporter.spans[0].events] == [EVENT_FIRST_TOKEN]


def test_run_scope_binds_subject_and_checkpoint() -> None:
    assert current_session_id() == ""

    with run_scope(session_id="sess_1", user_id="user_1", tenant_id="tenant_1"):
        assert current_session_id() == "sess_1"
        assert current_user_id() == "user_1"
        assert current_tenant_id() == "tenant_1"
        bind_checkpoint("trace_x:1")
        assert current_checkpoint_id() == "trace_x:1"

    # 退出后主体维度与 checkpoint 一起清空，不能串到下一个请求
    assert current_session_id() == ""
    assert current_user_id() == ""
    assert current_tenant_id() == ""
    assert current_checkpoint_id() == ""


# --------------------------------------------------------------------------- #
# 3. HTTP 入口
# --------------------------------------------------------------------------- #


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    )


async def test_middleware_opens_root_span_with_subject_headers(
    exporter: InMemoryExporter,
) -> None:
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str]:
        return {"ok": "1"}

    async with _client(app) as client:
        response = await client.get(
            "/ping",
            headers={
                "x-request-id": "req_1",
                "x-trace-id": "trace_1",
                "x-session-id": "sess_1",
                "x-user-id": "user_1",
                "x-tenant-id": "tenant_1",
            },
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req_1"
    assert response.headers["X-Trace-ID"] == "trace_1"

    roots = exporter.by_name(AGENT_RUN)
    assert len(roots) == 1
    root = roots[0]
    assert root.parent_span_id is None
    assert root.trace_id == "trace_1"
    assert root.kind == SpanKind.AGENT
    assert root.attributes[A_SESSION_ID] == "sess_1"
    assert root.attributes[A_USER_ID] == "user_1"
    assert root.attributes[A_TENANT_ID] == "tenant_1"
    assert root.attributes[A_FINISH_REASON] == "completed"


async def test_middleware_marks_error_finish_reason(
    exporter: InMemoryExporter,
) -> None:
    """按 HTTP 状态码写 run 级结论，与 span.status（工作单元异常）分开。"""

    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)

    @app.get("/bad")
    async def bad() -> JSONResponse:
        return JSONResponse({"error": "x"}, status_code=500)

    async with _client(app) as client:
        response = await client.get("/bad")

    assert response.status_code == 500
    assert exporter.by_name(AGENT_RUN)[0].attributes[A_FINISH_REASON] == "error"


async def test_agent_run_endpoint_emits_step_and_tool_spans(
    exporter: InMemoryExporter,
) -> None:
    """W9 planner 真的进了 HTTP 服务：一次请求产出 root / step / tool 三层。"""

    reasoner = ScriptedReasoner(
        plan=Plan(
            task="查一下",
            steps=[
                PlanStep(
                    id="s1",
                    goal="检索",
                    tool="web_search",
                    arguments={"query": "q"},
                )
            ],
        ),
        actions=[
            Decision(
                kind="tool", tool="web_search", arguments={"query": "q"}, tokens=5
            )
        ],
        compose_text="答案。",
    )
    # 注入 ScriptedReasoner 后 gateway 不会被调用；这里只为满足装配签名。
    runtime = build_agent_runtime(cast(LLMGateway, None), reasoner=reasoner)

    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.state.agent_runtime = runtime
    app.include_router(router)

    async with _client(app) as client:
        response = await client.post("/v1/agent/run", json={"task": "查一下"})

    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    assert body["status"]
    assert body["request_id"]
    assert body["trace_id"]
    assert body["trace"]

    names = [item.name for item in exporter.spans]
    assert AGENT_RUN in names
    assert any(name.startswith(f"{AGENT_STEP}.") for name in names)
    assert any(name.startswith(f"{TOOL_EXECUTE}.") for name in names)

    root = exporter.by_name(AGENT_RUN)[0]
    assert root.parent_span_id is None
    assert all(item.trace_id == root.trace_id for item in exporter.spans)
    # AgentRuntime 把编排器结论写回 root，而不是让中间件按 200 伪装成 completed
    assert root.attributes[A_TOTAL_STEPS] >= 1
    assert A_FINISH_REASON in root.attributes
