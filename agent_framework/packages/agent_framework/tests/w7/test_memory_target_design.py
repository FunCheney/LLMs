"""W7 目标态记忆系统的固定测试（docs/w7/design/memory_long-09.md §7 八项 + memory_short-10.md）。

这些用例守的是**目标态契约**，不替代精简版的 test_long_term_memory.py /
test_working_memory.py（那些继续守现有公共 API）。分两层：
- 用户纠正偏好 / 项目事实变化 / 两项目不串用 / Agent 猜测 / 删除来源 / 索引延迟
  / 并发修改 → VersionedMemory；
- 双游标恢复 / 交互组边界 / 超预算明确报错 / 摘要校验失败不推进游标 → 短期侧。

风格：全部走内存参考实现，不连 PG、不调 LLM；时间用注入 clock 固定。
"""

from __future__ import annotations

import pytest
from agent_framework.llm.types import Message, MessageRole
from agent_framework.memory.compaction import (
    ValidateError,
    before_model_call,
    choose_compressible_prefix,
    compact_history,
    validate_summary,
)
from agent_framework.memory.schema import (
    ContextBudgetExceeded,
    DerivationStatus,
    Event,
    EvidenceType,
    MemoryIdentity,
    MemoryKind,
    MemoryRevision,
    MemoryScope,
    MemoryStatus,
    OperationType,
    OutboxEvent,
    Source,
    StructuredSummary,
    SummaryEntry,
    utc_now,
)
from agent_framework.memory.short_term import (
    InMemoryShortTermStores,
    ShortTermMemory,
)
from agent_framework.memory.versioned import (
    Candidate,
    InMemoryMemoryStoreV2,
    VersionConflictError,
    VersionedMemory,
    outbox_task_is_stale,
)


def _vm() -> tuple[VersionedMemory, InMemoryMemoryStoreV2, MemoryScope]:
    store = InMemoryMemoryStoreV2()
    vm = VersionedMemory(store)
    scope = MemoryScope("org_a", "orders")
    return vm, store, scope


async def _seed_source(store: InMemoryMemoryStoreV2, scope: MemoryScope) -> None:
    await store.put_source(
        Source(id="s1", kind="message", scope=scope, created_at=utc_now().isoformat())
    )


def _candidate(**kwargs: object) -> Candidate:
    base = {
        "kind": MemoryKind.SEMANTIC,
        "subject": "orders_project",
        "predicate": "database",
        "content": "值",
        "evidence_type": EvidenceType.TOOL_OBSERVATION,
        "scope": MemoryScope("org_a", "orders"),
    }
    base.update(kwargs)
    return Candidate(**base)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# memory_long-09.md §7 八项固定测试
# --------------------------------------------------------------------------- #


@pytest.mark.asyncio
async def test_user_correction_replaces_old_value() -> None:
    """用户纠正偏好：下一轮不再使用旧值（旧 revision 标 superseded）。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    first = (
        await vm.propose_from_source(
            "s1",
            [
                _candidate(
                    predicate="response_language",
                    content="默认中文",
                    evidence_type=EvidenceType.USER_STATEMENT,
                )
            ],
        )
    )[0]
    second = await vm.correct(
        scope,
        "orders_project",
        "response_language",
        "默认英文",
        evidence_type=EvidenceType.USER_STATEMENT,
    )
    assert first.status is MemoryStatus.ACTIVE
    assert second.status is MemoryStatus.ACTIVE and second.revision == 2
    revisions = await store.revisions_of(second.memory_id)
    assert revisions[0].status is MemoryStatus.SUPERSEDED
    current = await vm.query_attribute(
        scope, subject="orders_project", predicate="response_language"
    )
    assert current is not None and current.content == "默认英文"


@pytest.mark.asyncio
async def test_fact_change_keeps_history() -> None:
    """项目事实变化：当前查询与历史查询各自正确。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    await vm.propose_from_source("s1", [_candidate(content="PostgreSQL")])
    changed = await vm.correct(
        scope,
        "orders_project",
        "database",
        "MySQL",
        evidence_type=EvidenceType.TOOL_OBSERVATION,
    )
    revisions = await store.revisions_of(changed.memory_id)
    assert [r.revision for r in revisions] == [1, 2]
    assert revisions[0].content == "PostgreSQL"
    assert revisions[0].supersedes is None
    assert revisions[1].supersedes == revisions[0].key


@pytest.mark.asyncio
async def test_two_projects_do_not_leak() -> None:
    """两个项目内容相似：不串用范围。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    other = MemoryScope("org_a", "billing")
    await _seed_source(store, other)
    await vm.propose_from_source("s1", [_candidate(content="orders 用 PG")])
    await vm.propose_from_source("s1", [_candidate(content="billing 用 PG", scope=other)])
    orders = await vm.query_attribute(scope, subject="orders_project", predicate="database")
    billing = await vm.query_attribute(other, subject="orders_project", predicate="database")
    assert orders and orders.content == "orders 用 PG"
    assert billing and billing.content == "billing 用 PG"
    assert (
        await vm.query_attribute(
            MemoryScope("org_a", "third"), subject="orders_project", predicate="database"
        )
        is None
    )


@pytest.mark.asyncio
async def test_agent_guess_stays_candidate() -> None:
    """Agent 产生猜测：不自动变成已确认事实。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    outcome = (
        await vm.propose_from_source(
            "s1", [_candidate(content="大概用 PG", evidence_type=EvidenceType.INFERENCE)]
        )
    )[0]
    assert outcome.status is MemoryStatus.CANDIDATE
    assert await vm.query_attribute(scope, subject="orders_project", predicate="database") is None


@pytest.mark.asyncio
async def test_delete_source_stops_derivation_propagation() -> None:
    """删除来源：派生总结不会继续传播旧内容（依赖标 stale + 撤回）。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    outcome = (await vm.propose_from_source("s1", [_candidate(content="PG")]))[0]
    await vm.add_derivation(
        "summary_1",
        "项目用 PG",
        scope=scope,
        kind=MemoryKind.SEMANTIC,
        depends_on=(f"{outcome.memory_id}:1",),
    )
    await vm.retract(outcome.memory_id)
    derivation = await store.derivation("summary_1")
    assert derivation and derivation.status is DerivationStatus.STALE


@pytest.mark.asyncio
async def test_stale_outbox_task_is_skipped() -> None:
    """索引更新延迟：不返回失效版本（outbox 执行前版本检查）。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    old = (await vm.propose_from_source("s1", [_candidate(content="PG")]))[0]
    new = await vm.correct(
        scope,
        "orders_project",
        "database",
        "MySQL",
        evidence_type=EvidenceType.TOOL_OBSERVATION,
    )
    stale_task = OutboxEvent(
        operation_id="op_stale",
        memory_id=new.memory_id,
        revision=old.revision,
        operation=OperationType.INDEX_REFRESH,
        created_at=utc_now().isoformat(),
    )
    assert outbox_task_is_stale(stale_task, await store.current_revision(new.memory_id))
    fresh_task = OutboxEvent(
        operation_id="op_fresh",
        memory_id=new.memory_id,
        revision=new.revision,
        operation=OperationType.INDEX_REFRESH,
        created_at=utc_now().isoformat(),
    )
    assert not outbox_task_is_stale(fresh_task, await store.current_revision(new.memory_id))


@pytest.mark.asyncio
async def test_concurrent_modification_does_not_silently_overwrite() -> None:
    """多任务并发修改：不静默覆盖（乐观锁）。"""
    _, store, scope = _vm()
    await store.commit(
        identities=(
            MemoryIdentity(
                memory_id="mem_x",
                scope=scope,
                kind=MemoryKind.SEMANTIC,
                subject="s",
                predicate="p",
                current_revision=1,
                updated_at="",
            ),
        )
    )
    await store.commit(
        revisions=(
            MemoryRevision(
                memory_id="mem_x",
                revision=1,
                content="v1",
                status=MemoryStatus.ACTIVE,
                evidence_type=EvidenceType.TOOL_OBSERVATION,
            ),
        )
    )
    with pytest.raises(VersionConflictError):
        await store.commit(
            revisions=(
                MemoryRevision(
                    memory_id="mem_x",
                    revision=2,
                    content="v2",
                    status=MemoryStatus.ACTIVE,
                    evidence_type=EvidenceType.TOOL_OBSERVATION,
                ),
            ),
            expected_revisions={"mem_x": 0},  # 过期版本
        )
    current = await store.current_revision("mem_x")
    assert current is not None and current.content == "v1"


@pytest.mark.asyncio
async def test_tenant_scope_memory_inherited_by_project() -> None:
    """租户级记忆对其下项目可见：两条读取路径的 contains 方向必须一致。"""
    vm, store, _ = _vm()
    tenant = MemoryScope("org_a")
    await store.put_source(
        Source(id="s_tenant", kind="message", scope=tenant, created_at=utc_now().isoformat())
    )
    await vm.propose_from_source(
        "s_tenant",
        [
            _candidate(
                predicate="response_language",
                content="默认中文",
                evidence_type=EvidenceType.USER_STATEMENT,
                scope=tenant,
                confirmed_by_user=True,
            )
        ],
    )
    project = MemoryScope("org_a", "orders")
    result = await vm.query_attribute(
        project, subject="orders_project", predicate="response_language"
    )
    assert result is not None and result.content == "默认中文"
    recalled = await vm.recall("默认中文", scope=project, k=3)
    assert any(r.content == "默认中文" for r in recalled)
    # 别的租户不能继承
    other = await vm.query_attribute(
        MemoryScope("org_b", "orders"),
        subject="orders_project",
        predicate="response_language",
    )
    assert other is None


@pytest.mark.asyncio
async def test_weaker_source_does_not_silently_supersede() -> None:
    """来源矛盾按证据优先级处理：文档陈述不能顶替工具观察。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    strong = (await vm.propose_from_source("s1", [_candidate(content="MySQL")]))[0]
    assert strong.status is MemoryStatus.ACTIVE

    weak = await vm.correct(
        scope,
        "orders_project",
        "database",
        "PostgreSQL",
        evidence_type=EvidenceType.DOCUMENT_CLAIM,
    )
    assert weak.status is MemoryStatus.CONFLICT
    assert "weaker_source" in weak.policy_decision
    current = await vm.query_attribute(scope, subject="orders_project", predicate="database")
    assert current and current.content == "MySQL"
    revisions = await store.revisions_of(weak.memory_id)
    assert revisions[0].status is MemoryStatus.ACTIVE  # 旧值未被顶替


@pytest.mark.asyncio
async def test_candidate_does_not_evict_active_fact() -> None:
    """Agent 猜测留作旁支候选，不把已确认事实挤出当前值。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    active = (await vm.propose_from_source("s1", [_candidate(content="MySQL")]))[0]
    guess = (
        await vm.propose_from_source(
            "s1",
            [_candidate(content="大概是 PostgreSQL", evidence_type=EvidenceType.INFERENCE)],
        )
    )[0]
    assert guess.status is MemoryStatus.CANDIDATE
    current = await vm.query_attribute(scope, subject="orders_project", predicate="database")
    assert current and current.content == "MySQL"
    revisions = await store.revisions_of(active.memory_id)
    assert [r.status for r in revisions] == [
        MemoryStatus.ACTIVE,
        MemoryStatus.CANDIDATE,
    ]


@pytest.mark.asyncio
async def test_recall_improves_result() -> None:
    """类似任务重现：记忆是否改善最终执行结果（至少能被召回并带来源）。"""
    vm, store, scope = _vm()
    await _seed_source(store, scope)
    outcome = (
        await vm.propose_from_source(
            "s1",
            [
                _candidate(
                    kind=MemoryKind.EPISODIC,
                    subject="并发问题",
                    predicate="incident",
                    content="并发测试产生重复订单，唯一约束解决",
                    evidence_refs=("s1",),
                )
            ],
        )
    )[0]
    results = await vm.recall("重复订单", scope=scope, k=3)
    assert any(r.memory_id == outcome.memory_id for r in results)
    matched = next(r for r in results if r.memory_id == outcome.memory_id)
    assert matched.evidence_refs == ("s1",)


# --------------------------------------------------------------------------- #
# memory_short-10.md 关键不变量
# --------------------------------------------------------------------------- #


@pytest.fixture
def stm() -> ShortTermMemory:
    stores = InMemoryShortTermStores.create()
    return ShortTermMemory(
        state_store=stores.state,
        event_log=stores.events,
        summary_store=stores.summaries,
        checkpoint_store=stores.checkpoints,
    )


@pytest.mark.asyncio
async def test_checkpoint_replays_only_after_state_applied_seq(stm: ShortTermMemory) -> None:
    key = stm.task_key("org", "user", "task")
    for content in ("q1", "a1", "q2", "a2"):
        await stm.on_user_message(key, Message(role=MessageRole.USER, content=content))
    await stm.checkpoint(key, thread_id="t", next_node="model", state_applied_seq=2)
    state, replay, checkpoint = await stm.resume(key)
    assert checkpoint and checkpoint.state_applied_seq == 2
    assert [e.seq for e in replay] == [3, 4]


@pytest.mark.asyncio
async def test_compression_boundary_keeps_tool_pair() -> None:
    events = [
        Event(1, "a", "g1", "assistant", "call"),
        Event(2, "b", "g1", "tool", "result"),
        Event(3, "c", "g2", "user", "q"),
        Event(4, "d", "g3", "assistant", "ans"),
    ]
    assert [e.seq for e in choose_compressible_prefix(events, keep_recent_groups=2)] == [1, 2]


@pytest.mark.asyncio
async def test_summary_validation_rejects_speculation_and_bad_refs() -> None:
    events = [Event(1, "a", "g1", "assistant", "call")]
    with pytest.raises(ValidateError, match="推测"):
        validate_summary(
            StructuredSummary(verified_observations=(SummaryEntry("可能成功", (1,)),)),
            source_events=events,
            previous=None,
        )
    with pytest.raises(ValidateError, match="来源"):
        validate_summary(
            StructuredSummary(decisions=(SummaryEntry("结论", (999,)),)),
            source_events=events,
            previous=None,
        )


@pytest.mark.asyncio
async def test_budget_exceeded_raises_instead_of_dropping_request(stm: ShortTermMemory) -> None:
    key = stm.task_key("org", "user", "task")
    await stm.on_user_message(key, Message(role=MessageRole.USER, content="长" * 500))

    async def summarizer(
        prev: StructuredSummary | None, prefix: tuple[Event, ...]
    ) -> StructuredSummary:
        return StructuredSummary(decisions=(SummaryEntry("结论", (1,)),))

    with pytest.raises(ContextBudgetExceeded):
        await before_model_call(
            stm,
            key,
            input_budget=10,
            current_message=Message(role=MessageRole.USER, content="当前要求"),
            summarizer=summarizer,
        )


@pytest.mark.asyncio
async def test_failed_summary_does_not_advance_cursor(stm: ShortTermMemory) -> None:
    key = stm.task_key("org", "user", "task")
    await stm.on_user_message(key, Message(role=MessageRole.USER, content="q1"))
    await stm.on_user_message(key, Message(role=MessageRole.USER, content="q2"))
    await stm.on_user_message(key, Message(role=MessageRole.USER, content="q3"))
    events = (await stm.read_context_material(key)).interactions

    async def bad_summarizer(
        prev: StructuredSummary | None, prefix: tuple[Event, ...]
    ) -> StructuredSummary:
        return StructuredSummary(decisions=(SummaryEntry("结论", (999,)),))  # 非法引用

    result = await compact_history(
        stm, key, summarizer=bad_summarizer, events=events, previous=None
    )
    assert result and result.action.value == "skipped"
    assert (await stm.read_context_material(key)).summary is None
