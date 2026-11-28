"""新生产门面测试：`MemoryRuntime` → `TargetMemoryRuntime` 的映射。

不连 PG、不调 LLM：target runtime 用内存版，门面用假 gateway/settings。
守的是切换后最容易失配的三件事：

1. `MemoryResult` → `MemoryItem` 的字段映射（answer.py 靠 key/confidence 组装 ContextItem）；
2. `session_view` 走双游标与结构化摘要，不再返回裸消息列表；
3. `record_turn` 把用户/助手消息写进事件日志，显式指令才走长期候选管线。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from agent_framework.llm import Message, MessageRole
from agent_framework.memory import (
    EvidenceType,
    MemoryKind,
    MemoryResult,
    MemoryScope,
    build_in_memory_target_runtime,
)
from agent_framework.memory.schema import utc_now
from growth_agent.memory import MemoryRuntime

SCOPE = MemoryScope("org", "orders")


class _FakeSummarizer:
    """返回合法结构化摘要，不调 LLM。"""

    async def __call__(self, previous: Any, events: Any) -> Any:
        from agent_framework.memory import StructuredSummary, SummaryEntry

        refs = tuple(event.seq for event in events)[:1]
        return StructuredSummary(
            decisions=(SummaryEntry("已确定数据库为 MySQL", refs),)
            if refs
            else ()
        )


def _make_runtime(*, summarizer: Any = None) -> MemoryRuntime:
    target = build_in_memory_target_runtime(summarizer=summarizer)
    settings = SimpleNamespace(memory_recall_k=3)
    gateway = SimpleNamespace(
        catalog=SimpleNamespace(routes={"cheap": SimpleNamespace(primary="m")})
    )
    from agent_framework.memory import MemoryExtractor

    return MemoryRuntime(
        target=target,
        gateway=gateway,  # type: ignore[arg-type]
        settings=settings,  # type: ignore[arg-type]
        extractor=MemoryExtractor(gateway),  # type: ignore[arg-type]
        scope=SCOPE,
    )


async def _seed_memory(rt: MemoryRuntime, content: str = "订单项目使用 MySQL") -> None:
    await rt.target.add_source(
        SimpleNamespace(
            id="s1",
            kind="message",
            scope=SCOPE,
            created_at=utc_now().isoformat(),
            excerpt="",
            content_ref="",
        )
    )
    from agent_framework.memory import Candidate
    from agent_framework.memory import EvidenceType as ET

    await rt.target.propose(
        "s1",
        (
            Candidate(
                kind=MemoryKind.SEMANTIC,
                subject="orders_project",
                predicate="database",
                content=content,
                evidence_type=ET.TOOL_OBSERVATION,
                scope=SCOPE,
            ),
        ),
    )


@pytest.mark.asyncio
async def test_recall_maps_memory_result_to_legacy_contract() -> None:
    """MemoryResult → MemoryItem：key 取 predicate，content 取正文，score 归一化。"""
    rt = _make_runtime()
    await _seed_memory(rt)

    items = await rt.recall_for_query("database")

    assert len(items) == 1
    assert items[0].key == "database"
    assert items[0].value == "订单项目使用 MySQL"
    assert 0.0 <= items[0].confidence <= 1.0
    assert items[0].trust == "external"  # tool_observation 不是用户陈述


@pytest.mark.asyncio
async def test_session_view_uses_short_term_event_log() -> None:
    """session_view 返回结构化视图，历史来自事件日志而非裸 SessionStore。"""
    rt = _make_runtime()
    task_key = rt._task_key("s-A")
    await rt.target.save_user_turn(
        task_key, Message(role=MessageRole.USER, content="第一问")
    )
    await rt.target.on_final_answer(
        task_key, Message(role=MessageRole.ASSISTANT, content="第一答")
    )

    view = await rt.session_view("s-A")

    assert [message.content for message in view] == ["第一问", "第一答"]


@pytest.mark.asyncio
async def test_record_turn_writes_events_and_keeps_off_extraction() -> None:
    """普通回答只写事件；没有显式指令时不调长期提取。"""
    rt = _make_runtime()
    called: list[Any] = []

    async def fake_extract(*args: Any, **kwargs: Any) -> Any:
        called.append(kwargs)
        return SimpleNamespace(candidates=())

    rt.extractor.extract = fake_extract  # type: ignore[method-assign]

    await rt.record_turn("s-A", "普通问题", "普通回答")

    material = await rt.target.context_material(rt._task_key("s-A"))
    assert [event.payload for event in material.interactions]  # 事件已落
    assert called == []  # 未触发提取


@pytest.mark.asyncio
async def test_forget_key_removes_matching_predicate() -> None:
    """运维删除按 predicate 定位，而不是旧版 key 白名单。"""
    rt = _make_runtime()
    await _seed_memory(rt)

    deleted = await rt.forget_key("database")

    assert deleted == 1
    assert await rt.recall_for_query("database") == []


@pytest.mark.asyncio
async def test_memory_result_carries_identity_coordinates() -> None:
    """MemoryResult 带 subject/predicate——产品侧按 key 定位依赖它。"""
    result = MemoryResult(
        content="x",
        scope=SCOPE,
        memory_id="mem_1",
        revision=1,
        evidence_type=EvidenceType.USER_STATEMENT,
        subject="orders_project",
        predicate="database",
    )
    assert result.subject == "orders_project"
    assert result.predicate == "database"
