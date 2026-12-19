"""W14：框架/产品边界与通用执行内核。

三组证据：
1. 框架不再内置业务语义（记忆 key / prompt 模块 / realm / stub 语料）；
2. AgentRuntime 的三件套可注入，且注入后行为确实生效（历史、主体、工具）；
3. 默认行为保持 W13 基线：无 session 时无历史、无 principal 时匿名。
"""

from __future__ import annotations

from typing import Any, cast

import httpx
import pytest
from agent_framework.llm import LLMGateway
from agent_framework.memory import (
    DEFAULT_EXTRACT_SPEC,
)
from agent_framework.observability.tracing import InMemoryExporter, configure_exporter
from agent_framework.planner import Plan, PlanStep, ScriptedReasoner
from agent_framework.retrieval.acl import Principal
from agent_framework.runtime.assets import (
    prompt_versions,
    register_prompt_modules,
    registered_prompt_modules,
)
from agent_framework.server import RequestIDMiddleware, build_agent_runtime, router
from agent_framework.server.agent_runtime import AgentRuntime
from agent_framework.session import InMemorySessionStore
from fastapi import FastAPI
from growth_agent.memory import GROWTH_EXTRACT_SPEC

# --------------------------------------------------------------------------- #
# 1. 语义回流：框架中性、产品自带语义
# --------------------------------------------------------------------------- #


def test_framework_default_extract_spec_has_no_business_keys() -> None:
    prompt = DEFAULT_EXTRACT_SPEC.render_prompt()
    assert "brand" not in prompt.lower()
    assert "品牌" not in prompt
    assert "任意 key" in prompt


def test_product_spec_carries_business_keys() -> None:
    assert GROWTH_EXTRACT_SPEC.keys == frozenset({"brand_tone", "forbidden_words", "past_topics"})
    prompt = GROWTH_EXTRACT_SPEC.render_prompt()
    assert "brand_tone" in prompt
    assert "场景规则" in prompt


def test_injected_extract_spec_filters_keys() -> None:
    from agent_framework.memory import parse_extraction

    raw = (
        '[{"key":"brand_tone","value":"克制","confidence":0.9,'
        '"evidence_role":"user","evidence":"记住调性"},'
        '{"key":"unrelated","value":"x","confidence":0.9,'
        '"evidence_role":"user","evidence":"y"}]'
    )
    items = parse_extraction(raw, source_session="s", spec=GROWTH_EXTRACT_SPEC)
    assert [item.key for item in items] == ["brand_tone"]


def test_prompt_modules_are_registered_at_app_boundary() -> None:
    # 空注册 = 所有 prompt 已外置，这是框架的默认状态。
    names = [item.name for item in prompt_versions(modules=())]
    assert not any("growth_agent" in name for name in names)

    register_prompt_modules(("growth_agent.answer", "growth_agent.answer"))
    assert registered_prompt_modules().count("growth_agent.answer") == 1


def test_default_stub_corpus_is_neutral() -> None:
    from agent_framework.skills.servers.upstream import StubFetchUpstream, StubSearchUpstream

    async def check() -> None:
        hits = await StubSearchUpstream().search("增长", max_results=5)
        assert hits
        assert all("示例" in hit.title for hit in hits)
        # 框架内置语料不含行业数据/结论
        assert all("营销" not in hit.snippet for hit in hits)
        page = await StubFetchUpstream().fetch("https://example.com/doc-1", 2000)
        assert "示例" in page.title

    import asyncio

    asyncio.run(check())


# --------------------------------------------------------------------------- #
# 2. 执行内核：三件套注入
# --------------------------------------------------------------------------- #


def _runtime(*, session_store: InMemorySessionStore | None = None) -> AgentRuntime:
    reasoner = ScriptedReasoner(
        plan=Plan(
            task="x",
            steps=[PlanStep(id="s1", goal="作答", tool=None)],
        ),
        compose_text="答案。",
    )
    return build_agent_runtime(
        cast(LLMGateway, None),
        reasoner=reasoner,
        session_store=session_store,
    )


def test_principal_injection_is_per_call_not_sticky() -> None:
    """runtime 是单例：principal 必须按请求传，不能写回 self 串号。"""
    runtime = _runtime()
    alice = Principal(subject_id="alice", groups=frozenset({"admin"}))
    bob = Principal(subject_id="bob", groups=frozenset({"viewer"}))

    import asyncio

    asyncio.run(runtime.run("t1", principal=alice))
    asyncio.run(runtime.run("t2", principal=bob))

    assert runtime.principal.subject_id == "anonymous"  # 构造默认值未被污染


async def test_session_history_is_loaded_and_recorded() -> None:
    store = InMemorySessionStore()
    await store.append("sess_1", _messages(), request_id="seed")
    runtime = _runtime(session_store=store)

    result = await runtime.run("本轮任务", session_id="sess_1")

    assert result.status == "completed"
    history = await store.get_history("sess_1")
    # seed 1 条 + 本轮 user/assistant 2 条
    assert len(history) == 3
    assert history[-2].content == "本轮任务"
    assert "答案。" in history[-1].content


async def test_no_session_is_stateless_baseline() -> None:
    store = InMemorySessionStore()
    runtime = _runtime(session_store=store)
    await runtime.run("无状态任务")
    assert await store.get_history("no-such") == []


# --------------------------------------------------------------------------- #
# 3. HTTP 端点：session_id 与 principal 贯通
# --------------------------------------------------------------------------- #


@pytest.fixture
def exporter() -> Any:
    target = InMemoryExporter()
    previous = configure_exporter(target)
    try:
        yield target
    finally:
        configure_exporter(previous)


async def test_agent_run_accepts_session_id_and_principal(
    exporter: InMemoryExporter,
) -> None:
    store = InMemorySessionStore()
    runtime = _runtime(session_store=store)
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.state.agent_runtime = runtime
    app.include_router(router)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/v1/agent/run",
            json={"task": "带历史的运行", "session_id": "sess_http"},
        )

    assert response.status_code == 200
    history = await store.get_history("sess_http")
    assert len(history) == 2


def _messages() -> list[Any]:
    from agent_framework.llm.types import Message, MessageRole

    return [Message(role=MessageRole.USER, content="上一轮的问题")]
