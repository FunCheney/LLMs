"""长期记忆目标态存储与写入（docs/w7/design/memory_long-09.md §核心存储/功能一/二 + 功能六）。

六表在 `migrations.py` 定义 DDL，本模块定义**协议与编排**：

- `MemoryStoreV2` 协议：六表的读写（源、身份、revision、evidence、派生、outbox）；
- `VersionedMemory` 编排器：两类入口 + 候选→校验→生效 + 乐观锁 + outbox 同事务；
- `InMemoryMemoryStoreV2`：内存参考实现（测试/演练）；生产由 apps 层注入 PG 实现。

三类记忆的差异化更新策略（文档明确"不用同一种覆盖旧文本操作处理三者"）：

- SEMANTIC（事实/偏好）：同 `(scope, subject, predicate)` 新值 → 旧 revision 标
  `superseded`，新 revision 标 `active`。显式纠正与事实变化都走这条路。
- EPISODIC（经历/案例）：**追加**，不顶替。每次经历一条新 identity（subject 带
  时间/事件区分），不进"当前值"召回竞争。
- PROCEDURAL（方法/流程）：保持 `candidate`，验证后发布新版本——`verify_method()`
  显式把候选升为 active。

写入策略与冲突：

- `SourcePolicy` 按 predicate 定义"哪类证据可以直接生效"。用户对自己语言
  偏好的表达直接成立；运行状态必须工具确认。没有策略时保守保持候选。
- 来源矛盾（两个 active 冲突）标 `conflict` 触发复核，不盲目"最新即正确"。

索引一致性：每次版本变化与 outbox 事件在**同一个 upsert 调用**里提交——
与精简版 `MemoryStore.upsert` 的原子单元纪律一致。outbox 消费方执行前必须
检查 revision 与撤回状态（本模块提供 `outbox_task_is_stale()` 判定）。
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable
from uuid import uuid4

from .schema import (
    DerivationStatus,
    EvidenceType,
    MemoryDerivation,
    MemoryEvidence,
    MemoryIdentity,
    MemoryKind,
    MemoryResult,
    MemoryRevision,
    MemoryScope,
    MemoryStatus,
    OperationType,
    OutboxEvent,
    Source,
    SourcePolicy,
    actor_key,
    scope_key,
    utc_now,
)

__all__ = [
    "Candidate",
    "InMemoryMemoryStoreV2",
    "MemoryStoreV2",
    "ProposeOutcome",
    "RetentionPolicy",
    "VersionConflictError",
    "VersionedMemory",
    "outbox_task_is_stale",
    "source_policy_for",
    "evidence_priority",
]


class VersionConflictError(RuntimeError):
    """乐观锁失败：expected_revision 与当前不符，调用方重读再试。"""


@dataclass(frozen=True, slots=True)
class Candidate:
    """原子候选。LLM 输出的 suggested_scope / operation_hint 只作为建议。"""

    kind: MemoryKind
    subject: str
    predicate: str
    content: str
    evidence_type: EvidenceType
    evidence_refs: tuple[str, ...] = ()
    scope: MemoryScope | None = None
    suggested_scope: str | None = None  # "user" / "project" / "tenant"，仅建议
    operation_hint: str | None = None  # "add" / "replace"，仅建议
    confirmed_by_user: bool = False
    observed_at: str = ""
    valid_from: str | None = None
    review_after: str | None = None
    applicability: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class ProposeOutcome:
    """一次 propose 的逐条去向。审计字段直接进报告。"""

    memory_id: str
    revision: int
    status: MemoryStatus
    action: str  # created / superseded / appended / kept_candidate / conflict
    policy_decision: str
    outbox_id: str = ""


@runtime_checkable
class MemoryStoreV2(Protocol):
    """六表存储协议。所有写操作必须原子（outbox 与 revision 同事务）。"""

    @property
    def name(self) -> str: ...

    async def put_source(self, source: Source) -> None: ...

    async def get_source(self, source_id: str) -> Source | None: ...

    async def identity(
        self, scope: MemoryScope, kind: MemoryKind, subject: str, predicate: str
    ) -> MemoryIdentity | None: ...

    async def put_identity(self, identity: MemoryIdentity) -> None: ...

    async def revision(self, memory_id: str, revision: int) -> MemoryRevision | None: ...

    async def current_revision(self, memory_id: str) -> MemoryRevision | None: ...

    async def revisions_of(self, memory_id: str) -> tuple[MemoryRevision, ...]: ...

    async def active_identities(self, scope: MemoryScope) -> tuple[MemoryIdentity, ...]: ...

    async def all_identities(self) -> tuple[MemoryIdentity, ...]: ...

    async def identity_by_id(self, memory_id: str) -> MemoryIdentity | None: ...

    async def put_evidence(self, evidence: MemoryEvidence) -> None: ...

    async def evidence_of(self, revision_ref: str) -> tuple[MemoryEvidence, ...]: ...

    async def commit(
        self,
        *,
        identities: Sequence[MemoryIdentity] = (),
        revisions: Sequence[MemoryRevision] = (),
        evidence: Sequence[MemoryEvidence] = (),
        outbox: Sequence[OutboxEvent] = (),
        expected_revisions: dict[str, int] | None = None,
    ) -> None:
        """单次原子提交。expected_revisions: memory_id → 期望的 current_revision；
        不符抛 VersionConflictError，整批回滚（真实 PG 实现用事务 + FOR UPDATE）。"""
        ...

    async def derivation(self, derivation_id: str) -> MemoryDerivation | None: ...

    async def put_derivation(self, derivation: MemoryDerivation) -> None: ...

    async def derivations_depending_on(self, revision_ref: str) -> tuple[MemoryDerivation, ...]: ...

    async def pending_outbox(self) -> tuple[OutboxEvent, ...]: ...

    async def acknowledge_outbox(self, operation_id: str) -> None: ...

    async def search_hybrid(
        self, query: str, *, scope: MemoryScope, top_k: int
    ) -> tuple[tuple[MemoryRevision, float], ...]: ...


class InMemoryMemoryStoreV2:
    """内存参考实现。字段可变处用普通 dict，读取返回不可变 dataclass 副本。"""

    def __init__(self) -> None:
        self._sources: dict[str, Source] = {}
        self._identities: dict[str, MemoryIdentity] = {}
        self._revisions: dict[str, dict[int, MemoryRevision]] = {}
        self._evidence: dict[str, list[MemoryEvidence]] = {}
        self._derivations: dict[str, MemoryDerivation] = {}
        self._outbox: dict[str, OutboxEvent] = {}

    @property
    def name(self) -> str:
        return "in_memory_v2"

    async def put_source(self, source: Source) -> None:
        self._sources[source.id] = source

    async def get_source(self, source_id: str) -> Source | None:
        return self._sources.get(source_id)

    @staticmethod
    def _identity_id(scope: MemoryScope, kind: MemoryKind, subject: str, predicate: str) -> str:
        # 必须与 VersionedMemory._propose/_append_episodic 里的 memory_id 生成式
        # 完全一致，否则 identity() 永远查不到、乐观锁把每次写入都判成冲突。
        return f"mem_{scope_key(scope)}:{actor_key(kind, subject, predicate)}"

    async def identity(
        self, scope: MemoryScope, kind: MemoryKind, subject: str, predicate: str
    ) -> MemoryIdentity | None:
        return self._identities.get(self._identity_id(scope, kind, subject, predicate))

    async def put_identity(self, identity: MemoryIdentity) -> None:
        self._identities[identity.memory_id] = identity

    async def revision(self, memory_id: str, revision: int) -> MemoryRevision | None:
        return self._revisions.get(memory_id, {}).get(revision)

    async def current_revision(self, memory_id: str) -> MemoryRevision | None:
        identity = self._identities.get(memory_id)
        if identity is None:
            return None
        return await self.revision(memory_id, identity.current_revision)

    async def revisions_of(self, memory_id: str) -> tuple[MemoryRevision, ...]:
        items = self._revisions.get(memory_id, {})
        return tuple(items[r] for r in sorted(items))

    async def active_identities(self, scope: MemoryScope) -> tuple[MemoryIdentity, ...]:
        return tuple(
            identity
            for identity in self._identities.values()
            if identity.scope.contains(scope) and identity.current_revision > 0
        )

    async def all_identities(self) -> tuple[MemoryIdentity, ...]:
        return tuple(self._identities.values())

    async def identity_by_id(self, memory_id: str) -> MemoryIdentity | None:
        return self._identities.get(memory_id)

    async def put_evidence(self, evidence: MemoryEvidence) -> None:
        self._evidence.setdefault(evidence.revision_ref, []).append(evidence)

    async def evidence_of(self, revision_ref: str) -> tuple[MemoryEvidence, ...]:
        return tuple(self._evidence.get(revision_ref, ()))

    async def commit(
        self,
        *,
        identities: Sequence[MemoryIdentity] = (),
        revisions: Sequence[MemoryRevision] = (),
        evidence: Sequence[MemoryEvidence] = (),
        outbox: Sequence[OutboxEvent] = (),
        expected_revisions: dict[str, int] | None = None,
    ) -> None:
        for memory_id, expected in (expected_revisions or {}).items():
            identity = self._identities.get(memory_id)
            actual = identity.current_revision if identity else 0
            if actual != expected:
                raise VersionConflictError(
                    f"memory {memory_id} 版本冲突：expected={expected} actual={actual}"
                )
        # 先校验再写：内存实现靠"校验全过才落笔"模拟事务原子性。
        for identity in identities:
            self._identities[identity.memory_id] = identity
        for revision in revisions:
            self._revisions.setdefault(revision.memory_id, {})[revision.revision] = revision
        for evidence_item in evidence:
            await self.put_evidence(evidence_item)
        for outbox_item in outbox:
            self._outbox[outbox_item.operation_id] = outbox_item

    async def derivation(self, derivation_id: str) -> MemoryDerivation | None:
        return self._derivations.get(derivation_id)

    async def put_derivation(self, derivation: MemoryDerivation) -> None:
        self._derivations[derivation.id] = derivation

    async def derivations_depending_on(self, revision_ref: str) -> tuple[MemoryDerivation, ...]:
        return tuple(d for d in self._derivations.values() if revision_ref in d.depends_on)

    async def pending_outbox(self) -> tuple[OutboxEvent, ...]:
        return tuple(self._outbox.values())

    async def acknowledge_outbox(self, operation_id: str) -> None:
        self._outbox.pop(operation_id, None)

    async def search_hybrid(
        self, query: str, *, scope: MemoryScope, top_k: int
    ) -> tuple[tuple[MemoryRevision, float], ...]:
        """朴素字重叠打分。PG 实现换成全文 + 向量混合；接口不变。"""
        terms = [t for t in query.lower().split() if t]
        scored: list[tuple[MemoryRevision, float]] = []
        for identity in await self.active_identities(scope):
            revision = await self.current_revision(identity.memory_id)
            if revision is None or revision.status is not MemoryStatus.ACTIVE:
                continue
            # 索引文本含身份坐标：产品侧按属性名查（"数据库"）时，
            # 正文可能只有值（"订单项目使用 MySQL"），纯正文重叠会漏召回。
            haystack = f"{revision.content} {identity.subject} {identity.predicate}".lower()
            overlap = sum(1 for t in terms if t in haystack) / max(len(terms), 1)
            if overlap > 0:
                scored.append((revision, overlap))
        scored.sort(key=lambda x: -x[1])
        return tuple(scored[:top_k])


@dataclass(frozen=True, slots=True)
class RetentionPolicy:
    """遗忘策略（memory_long-09.md 功能五）。

    稳定偏好不因长期未访问删除；环境配置/运行状态要复核；历史案例转冷；
    被顶替的事实退出当前召回；无依据候选超期清理。这里实现的是**判定**，
    真正的物理清理由存储层按 mode 执行。
    """

    candidate_ttl_s: float = 30 * 86400
    superseded_ttl_s: float = 90 * 86400

    def should_forget(self, identity: MemoryIdentity, revision: MemoryRevision, now: float) -> bool:
        if identity.kind is MemoryKind.EPISODIC:
            return False  # 历史案例保留，转冷由存储层策略决定
        if revision.status is MemoryStatus.CANDIDATE:
            age = now - (revision.created_at and _parse_epoch(revision.created_at) or now)
            return age > self.candidate_ttl_s
        return revision.status is MemoryStatus.RETRACTED


def _parse_epoch(iso: str) -> float:
    """ISO 字符串 → epoch。解析失败回退 0（视为很老，可被清理）。"""
    if not iso:
        return 0.0
    try:
        from datetime import datetime

        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


class _PredicatedPolicy:
    def __init__(self, predicate: str, accepted: frozenset[EvidenceType]) -> None:
        self._predicate = predicate
        self._accepted = accepted

    @property
    def predicate(self) -> str:
        return self._predicate

    def accepts(self, evidence_type: EvidenceType, *, confirmed_by_user: bool) -> bool:
        return evidence_type in self._accepted or confirmed_by_user


DEFAULT_POLICIES: tuple[SourcePolicy, ...] = (
    _PredicatedPolicy("response_language", frozenset({EvidenceType.USER_STATEMENT})),
    _PredicatedPolicy(
        "database", frozenset({EvidenceType.TOOL_OBSERVATION, EvidenceType.DOCUMENT_CLAIM})
    ),
    _PredicatedPolicy("deployment_status", frozenset({EvidenceType.TOOL_OBSERVATION})),
)


def source_policy_for(
    predicate: str, policies: Sequence[SourcePolicy] = DEFAULT_POLICIES
) -> SourcePolicy | None:
    return next((p for p in policies if p.predicate == predicate), None)


def evidence_priority(evidence_type: EvidenceType, *, confirmed_by_user: bool = False) -> int:
    """来源优先级：显式用户确认 > 用户陈述/工具观察 > 文档陈述 > 推断。

    文档要求"来源矛盾按属性来源策略处理"，而不是"最新写入一定正确"。
    没有优先级时，两个都被策略接受但结论相反的来源（例如旧文档说 PostgreSQL、
    当前配置显示 MySQL）只能静默 supersede——既不标冲突，也不标旧文档过期。
    """
    if confirmed_by_user:
        return 4
    return {
        EvidenceType.USER_STATEMENT: 3,
        EvidenceType.TOOL_OBSERVATION: 3,
        EvidenceType.DOCUMENT_CLAIM: 2,
        EvidenceType.INFERENCE: 0,
    }[evidence_type]


def outbox_task_is_stale(task: OutboxEvent, current: MemoryRevision | None) -> bool:
    """执行前版本检查：任务 revision 落后、或记忆已撤回 → 跳过。

    防止旧任务覆盖新版本，或把已删除内容重新写回索引。
    """
    if current is None:
        return True
    if task.revision < current.revision:
        return True
    return current.status in {MemoryStatus.RETRACTED, MemoryStatus.ARCHIVED}


class VersionedMemory:
    """长期记忆目标态编排器。与精简版 `LongTermMemory` 并存，不共享状态。"""

    def __init__(
        self,
        store: MemoryStoreV2,
        *,
        policies: Sequence[SourcePolicy] = DEFAULT_POLICIES,
        default_scope: MemoryScope | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._store = store
        self._policies = tuple(policies)
        self._default_scope = default_scope or MemoryScope(tenant_id="default")
        self._clock = clock

    # -- 来源登记：自动提取的前置步骤 ------------------------------------ #

    async def add_source(self, source: Source) -> None:
        """登记原始来源。自动提取候选前必须先有 source_id。"""
        await self._store.put_source(source)

    async def list_identities(
        self, *, scope: MemoryScope | None = None
    ) -> tuple[MemoryIdentity, ...]:
        """运维面：列出记忆身份（可按 scope 过滤），用于查看/删除。"""
        identities = await self._store.all_identities()
        if scope is None:
            return identities
        return tuple(i for i in identities if scope.contains(i.scope) or i.scope.contains(scope))

    # -- 入口一：从来源自动提取（候选 → 校验 → 生效） -------------------- #

    async def propose_from_source(
        self, source_id: str, candidates: Sequence[Candidate]
    ) -> tuple[ProposeOutcome, ...]:
        source = await self._store.get_source(source_id)
        if source is None:
            raise ValueError(f"来源不存在：{source_id}")
        return await self._propose(candidates, fallback_scope=source.scope)

    # -- 入口二：显式"记住 X" --------------------------------------------- #

    async def remember_explicitly(
        self,
        content: str,
        *,
        scope: MemoryScope,
        predicate: str = "user_preference",
        subject: str = "user",
    ) -> ProposeOutcome:
        candidate = Candidate(
            kind=MemoryKind.SEMANTIC,
            subject=subject,
            predicate=predicate,
            content=content,
            evidence_type=EvidenceType.USER_STATEMENT,
            confirmed_by_user=True,
            scope=scope,
        )
        outcomes = await self._propose((candidate,), fallback_scope=scope)
        return outcomes[0]

    # -- 功能二：纠错 / 事实变化 / 冲突 ----------------------------------- #

    async def correct(
        self,
        scope: MemoryScope,
        subject: str,
        predicate: str,
        new_content: str,
        *,
        evidence_type: EvidenceType,
        evidence_refs: Sequence[str] = (),
    ) -> ProposeOutcome:
        """显式纠正：新版本替代旧值，旧 revision 标 superseded。"""
        candidate = Candidate(
            kind=MemoryKind.SEMANTIC,
            subject=subject,
            predicate=predicate,
            content=new_content,
            evidence_type=evidence_type,
            evidence_refs=tuple(evidence_refs),
            scope=scope,
        )
        return (await self._propose((candidate,), fallback_scope=scope))[0]

    async def verify_method(
        self, scope: MemoryScope, subject: str, predicate: str
    ) -> ProposeOutcome:
        """方法经验证后发布：candidate → active。未验证的方法不参与默认召回。"""
        identity = await self._store.identity(scope, MemoryKind.PROCEDURAL, subject, predicate)
        if identity is None:
            raise ValueError("待验证的方法不存在")
        current = await self._store.current_revision(identity.memory_id)
        if current is None or current.status is not MemoryStatus.CANDIDATE:
            # 候选是旁支 revision（current_revision 仍指向旧的 active 或 0），
            # 从历史里找最近一条候选——方法验证的对象是它，不是当前生效版本。
            pending = tuple(
                rev
                for rev in await self._store.revisions_of(identity.memory_id)
                if rev.status is MemoryStatus.CANDIDATE
            )
            current = pending[-1] if pending else None
        if current is None or current.status is not MemoryStatus.CANDIDATE:
            raise ValueError("只有候选方法需要验证")
        existing = await self._store.revisions_of(identity.memory_id)
        next_revision = (existing[-1].revision if existing else current.revision) + 1
        new_revision = replace(
            current,
            revision=next_revision,
            status=MemoryStatus.ACTIVE,
            supersedes=current.key,
            created_at=utc_now().isoformat(),
        )
        await self._store.commit(
            identities=(replace(identity, current_revision=next_revision),),
            revisions=(new_revision,),
            expected_revisions={identity.memory_id: identity.current_revision},
        )
        return ProposeOutcome(
            memory_id=identity.memory_id,
            revision=new_revision.revision,
            status=MemoryStatus.ACTIVE,
            action="verified",
            policy_decision="method_verified",
        )

    # -- 功能六：outbox 消费辅助 ------------------------------------------ #

    async def stale_outbox_tasks(self) -> tuple[OutboxEvent, ...]:
        stale: list[OutboxEvent] = []
        for task in await self._store.pending_outbox():
            current = await self._store.current_revision(task.memory_id)
            if outbox_task_is_stale(task, current):
                stale.append(task)
        return tuple(stale)

    # -- 功能三：三条读取路径 --------------------------------------------- #

    async def read_resident(
        self, scope: MemoryScope, keys: Sequence[tuple[str, str, MemoryKind]]
    ) -> tuple[MemoryResult, ...]:
        """路径一·常驻读取：按明确的 `(subject, predicate, kind)` 键读取。

        只用于少量高频偏好与关键约束，调用方控制大小——常驻部分借鉴 Letta
        分层但**限制大小**，避免记忆越多每轮输入越大。
        """
        results: list[MemoryResult] = []
        for subject, predicate, kind in keys:
            identity = await self._identity_with_inheritance(scope, kind, subject, predicate)
            if identity is None:
                continue
            revision = await self._store.current_revision(identity.memory_id)
            if revision is None or not revision.active_at():
                continue
            results.append(self._to_result(revision, scope, identity, score=1.0))
        return tuple(results)

    async def query_attribute(
        self,
        scope: MemoryScope,
        *,
        subject: str,
        predicate: str,
        kind: MemoryKind = MemoryKind.SEMANTIC,
    ) -> MemoryResult | None:
        """路径二·属性查询：按范围 + 实体 + 属性取当前值。"""
        identity = await self._identity_with_inheritance(scope, kind, subject, predicate)
        if identity is None:
            return None
        revision = await self._store.current_revision(identity.memory_id)
        if revision is None or not revision.active_at():
            return None
        return self._to_result(revision, scope, identity, score=1.0)

    async def recall(
        self,
        query: str,
        *,
        scope: MemoryScope,
        k: int = 3,
        budget_tokens: int | None = None,
        tokenizer: Callable[[str], int] | None = None,
    ) -> tuple[MemoryResult, ...]:
        """路径三·经验检索：全文 + 向量混合召回，回主库复核后按预算返回。

        完整流程：确定授权范围 → 混合召回 → 回主库核对版本/状态/权限/时间
        → 检查适用条件 → 去重重排 → 按预算返回正文与来源。
        """
        if k <= 0 or not query.strip():
            return ()

        hits = await self._store.search_hybrid(query, scope=scope, top_k=max(k * 3, k))
        picked: list[MemoryResult] = []
        seen: set[str] = set()
        used = 0
        count = tokenizer or (lambda text: len(text) // 4)
        for revision, score in hits:
            # 回主库复核：不信任索引里的旧快照。
            fresh = await self._store.revision(revision.memory_id, revision.revision)
            identity = await self._store.identity_by_id(revision.memory_id)
            if fresh is None or identity is None or not fresh.active_at():
                continue
            # 权限复核：索引按 scope 召回，这里用主库里的 identity 再验一次，
            # 防止索引和主库的 scope 不一致（迁移/并发写入时会发生）。
            # 方向与 `active_identities` 一致：记忆的 scope 覆盖查询 scope 才可见——
            # 租户级记忆（project=None）对其下所有项目可见，项目级记忆不串到其他项目。
            # 写成 scope.contains(identity.scope) 会把租户级记忆召回后又过滤掉。
            if not identity.scope.contains(scope):
                continue
            if not self._applicable(fresh):
                continue
            if fresh.memory_id in seen:
                continue
            seen.add(fresh.memory_id)
            result = MemoryResult(
                content=fresh.content,
                scope=scope,
                memory_id=fresh.memory_id,
                revision=fresh.revision,
                evidence_type=fresh.evidence_type,
                evidence_refs=fresh.evidence_refs,
            observed_at=fresh.observed_at,
            applicability=dict(fresh.applicability),
            score=score,
            subject=identity.subject,
            predicate=identity.predicate,
        )
            cost = count(result.content)
            if budget_tokens is not None and used + cost > budget_tokens:
                continue
            used += cost
            picked.append(result)
            if len(picked) >= k:
                break
        return tuple(picked)

    # -- 功能四：派生记忆与依赖失效 --------------------------------------- #

    async def add_derivation(
        self,
        derivation_id: str,
        content: str,
        *,
        scope: MemoryScope,
        kind: MemoryKind,
        depends_on: Sequence[str],
    ) -> MemoryDerivation:
        """记录派生记忆（概览/方法）依赖了哪些 revision。"""
        derivation = MemoryDerivation(
            id=derivation_id,
            scope=scope,
            kind=kind,
            content=content,
            depends_on=tuple(depends_on),
            status=DerivationStatus.DERIVED,
            created_at=utc_now().isoformat(),
        )
        await self._store.put_derivation(derivation)
        return derivation

    async def mark_derivations_stale(self, revision_ref: str) -> int:
        """底层事实变化时，把它依赖的派生记忆标 stale 并投重建任务。

        这是文档里"优先补齐的能力"：有总结功能，还要有"原信息变化后总结
        如何更新"的机制。stale 的派生记忆暂停当确定依据。
        """
        affected = await self._store.derivations_depending_on(revision_ref)
        now = utc_now().isoformat()
        for derivation in affected:
            await self._store.put_derivation(replace(derivation, status=DerivationStatus.STALE))
            await self._store.commit(
                outbox=(
                    OutboxEvent(
                        operation_id=f"op_{uuid4().hex[:16]}",
                        memory_id=derivation.id,
                        revision=1,
                        operation=OperationType.DERIVATION_REBUILD,
                        created_at=now,
                    ),
                )
            )
        return len(affected)

    # -- 功能五：失效、归档、撤回、删除 ----------------------------------- #

    async def revalidate(self, memory_id: str) -> ProposeOutcome | None:
        """复核：易变事实到期后重新查询来源。这里把超期 revision 标回候选，
        等下一次 propose 用新来源覆盖——不臆造"复核通过"。
        """
        identity = await self._store.identity_by_id(memory_id)
        if identity is None:
            return None
        current = await self._store.current_revision(memory_id)
        if current is None or current.review_after is None:
            return None
        stale = replace(current, status=MemoryStatus.CANDIDATE)
        await self._store.commit(
            revisions=(stale,),
            expected_revisions={memory_id: identity.current_revision},
        )
        return ProposeOutcome(
            memory_id=memory_id,
            revision=current.revision,
            status=MemoryStatus.CANDIDATE,
            action="revalidate",
            policy_decision="expired_review",
        )

    async def archive(self, memory_id: str) -> bool:
        """归档：保留历史，退出默认召回。"""
        return await self._set_status(memory_id, MemoryStatus.ARCHIVED)

    async def retract(self, memory_id: str) -> bool:
        """撤回：立即停止使用，并处理派生影响。"""
        identity = await self._find_identity_by_id(memory_id)
        if identity is None:
            return False
        current = await self._store.current_revision(memory_id)
        if current is None:
            return False
        ok = await self._set_status(memory_id, MemoryStatus.RETRACTED)
        if ok:
            await self.mark_derivations_stale(current.key)
        return ok

    async def delete(self, memory_id: str, *, mode: str = "soft") -> bool:
        """删除：soft=归档退出召回；hard=清理 revision/索引缓存并让派生 stale。

        真实 PG 实现的 hard 还要清 mf_memory_revisions / evidence / outbox 与
        向量行。本编排器不假装能物理删——它发出 DERIVATION_REBUILD 任务，
        由存储实现按 mode 决定清理范围。
        """
        if mode not in {"soft", "hard"}:
            raise ValueError(f"未知删除模式：{mode}")
        identity = await self._find_identity_by_id(memory_id)
        if identity is None:
            return False
        if mode == "soft":
            return await self.archive(memory_id)
        current = await self._store.current_revision(memory_id)
        await self._store.commit(
            outbox=(
                OutboxEvent(
                    operation_id=f"op_{uuid4().hex[:16]}",
                    memory_id=memory_id,
                    revision=current.revision if current else 0,
                    operation=OperationType.CACHE_INVALIDATE,
                    created_at=utc_now().isoformat(),
                ),
            )
        )
        if current:
            await self.mark_derivations_stale(current.key)
        return await self._set_status(memory_id, MemoryStatus.RETRACTED)

    async def forget_orphans(self, policy: RetentionPolicy | None = None) -> int:
        """按遗忘策略清理：稳定偏好不因未访问删除；无依据候选超期清理。"""
        policy = policy or RetentionPolicy()
        now = time.time()
        removed = 0
        for _, identity in await self._all_identities():
            current = await self._store.current_revision(identity.memory_id)
            if current is None or not policy.should_forget(identity, current, now):
                continue
            await self._set_status(identity.memory_id, MemoryStatus.ARCHIVED)
            removed += 1
        return removed

    # -- 内部 -------------------------------------------------------------- #

    async def _identity_with_inheritance(
        self,
        scope: MemoryScope,
        kind: MemoryKind,
        subject: str,
        predicate: str,
    ) -> MemoryIdentity | None:
        """精确 scope 优先，未命中时回退到租户级（project=None）。

        `active_identities()` 的 contains 语义是"记忆的 scope 覆盖查询 scope"：
        租户级偏好应当被其下所有项目读取。但 `identity()` 按 scope 精确建键，
        项目查询默认拿不到租户级记录。这里补上回退，否则召回路径改对之后，
        常驻读取/属性查询仍读不到继承来的偏好——两条读取路径会互相矛盾。
        """
        identity = await self._store.identity(scope, kind, subject, predicate)
        if identity is not None:
            return identity
        if scope.project_id is None:
            return None
        tenant_scope = MemoryScope(tenant_id=scope.tenant_id)
        candidate = await self._store.identity(tenant_scope, kind, subject, predicate)
        if candidate is None:
            return None
        # 再验一次 contains：防止索引/主库 scope 漂移时读到不该读的记录。
        return candidate if candidate.scope.contains(scope) else None

    async def _find_identity_by_id(self, memory_id: str) -> MemoryIdentity | None:
        return await self._store.identity_by_id(memory_id)

    async def _all_identities(self) -> tuple[tuple[MemoryScope, MemoryIdentity], ...]:
        return tuple((identity.scope, identity) for identity in await self._store.all_identities())

    async def _set_status(self, memory_id: str, status: MemoryStatus) -> bool:
        identity = await self._find_identity_by_id(memory_id)
        if identity is None:
            return False
        current = await self._store.current_revision(memory_id)
        if current is None:
            return False
        await self._store.commit(
            revisions=(replace(current, status=status),),
            expected_revisions={memory_id: identity.current_revision},
        )
        return True

    @staticmethod
    def _applicable(revision: MemoryRevision) -> bool:
        """适用条件检查。disabled=true 的 revision 不参与召回。

        更丰富的条件（环境/版本/时间窗）由 applicability 的键扩展，
        读取方只认自己理解的键，未知键不误判为不适用。
        """
        return revision.applicability.get("disabled", "").lower() != "true"

    @staticmethod
    def _to_result(
        revision: MemoryRevision, scope: MemoryScope, identity: MemoryIdentity, score: float
    ) -> MemoryResult:
        return MemoryResult(
            content=revision.content,
            scope=scope,
            memory_id=identity.memory_id,
            revision=revision.revision,
            evidence_type=revision.evidence_type,
            evidence_refs=revision.evidence_refs,
            observed_at=revision.observed_at,
            applicability=dict(revision.applicability),
            score=score,
            subject=identity.subject,
            predicate=identity.predicate,
        )

    # -- 内部：候选 → 校验 → 生效 ----------------------------------------- #

    async def _propose(
        self, candidates: Sequence[Candidate], *, fallback_scope: MemoryScope
    ) -> tuple[ProposeOutcome, ...]:
        outcomes: list[ProposeOutcome] = []
        now = utc_now().isoformat()

        for candidate in candidates:
            scope = candidate.scope or self._resolve_scope(candidate, fallback_scope)
            identity = await self._store.identity(
                scope, candidate.kind, candidate.subject, candidate.predicate
            )

            # 经历类：追加，不进"当前值"竞争。
            if candidate.kind is MemoryKind.EPISODIC:
                outcomes.append(await self._append_episodic(candidate, scope, now))
                continue

            # 缺少来源证据的候选不自动生效（Agent 推断保持候选）。
            policy = source_policy_for(candidate.predicate, self._policies)
            policy_decision = "no_policy"
            status = MemoryStatus.CANDIDATE
            if policy is not None and policy.accepts(
                candidate.evidence_type,
                confirmed_by_user=candidate.confirmed_by_user,
            ):
                status = MemoryStatus.ACTIVE
                policy_decision = f"policy:{candidate.predicate}"
            elif candidate.confirmed_by_user:
                status = MemoryStatus.ACTIVE
                policy_decision = "explicit_user"

            # 方法类：未验证前一律候选，即便策略允许。
            if candidate.kind is MemoryKind.PROCEDURAL and status is MemoryStatus.ACTIVE:
                status = MemoryStatus.CANDIDATE
                policy_decision = "method_needs_verification"

            old = await self._store.current_revision(identity.memory_id) if identity else None
            # 来源矛盾按证据优先级处理，不盲信"最新写入正确"。
            # 两个都被策略接受、但结论相反的来源（旧文档 PostgreSQL vs 当前配置
            # MySQL）必须走这里：弱来源不顶替强来源，同级异源标冲突待复核。
            if (
                old is not None
                and old.status is MemoryStatus.ACTIVE
                and status is MemoryStatus.ACTIVE
                and old.content.strip() != candidate.content.strip()
            ):
                old_priority = evidence_priority(
                    old.evidence_type,
                    confirmed_by_user=old.policy_decision == "explicit_user",
                )
                new_priority = evidence_priority(
                    candidate.evidence_type,
                    confirmed_by_user=candidate.confirmed_by_user,
                )
                if new_priority < old_priority:
                    status = MemoryStatus.CONFLICT
                    policy_decision = f"conflict:weaker_source({new_priority}<{old_priority})"
                elif (
                    new_priority == old_priority
                    and old.evidence_type is not candidate.evidence_type
                ):
                    status = MemoryStatus.CONFLICT
                    policy_decision = "conflict:equal_source_disagreement"
                else:
                    policy_decision = f"{policy_decision}:dominates({new_priority}>{old_priority})"

            key = actor_key(candidate.kind, candidate.subject, candidate.predicate)
            memory_id = identity.memory_id if identity else f"mem_{scope_key(scope)}:{key}"
            existing_revs = await self._store.revisions_of(memory_id) if identity else ()
            # 编号按历史最大 revision 递增：旁支候选不推进 current_revision，
            # 若继续用 current+1 会与已有旁支撞主键。
            revision_no = (existing_revs[-1].revision if existing_revs else 0) + 1

            new_revision = MemoryRevision(
                memory_id=memory_id,
                revision=revision_no,
                content=candidate.content,
                status=status,
                evidence_type=candidate.evidence_type,
                evidence_refs=tuple(candidate.evidence_refs),
                observed_at=candidate.observed_at or now,
                valid_from=candidate.valid_from,
                review_after=candidate.review_after,
                supersedes=old.key if old and status is MemoryStatus.ACTIVE else None,
                applicability=dict(candidate.applicability or {}),
                created_at=now,
                policy_decision=policy_decision,
            )

            # 只有 ACTIVE 才推进 current_revision 并顶替旧值。CANDIDATE/CONFLICT
            # 作为旁支 revision 留痕——否则一条 Agent 猜测会把已确认事实从
            # "当前值"里挤掉，query_attribute 直接返回 None。
            promote = status is MemoryStatus.ACTIVE
            expected: dict[str, int] | None
            if promote:
                new_identity = MemoryIdentity(
                    memory_id=memory_id,
                    scope=scope,
                    kind=candidate.kind,
                    subject=candidate.subject,
                    predicate=candidate.predicate,
                    current_revision=revision_no,
                    updated_at=now,
                )
                expected = {memory_id: identity.current_revision if identity else 0}
            elif identity is None:
                # 全新候选：建身份但 current_revision=0（active_identities 不召回）。
                new_identity = MemoryIdentity(
                    memory_id=memory_id,
                    scope=scope,
                    kind=candidate.kind,
                    subject=candidate.subject,
                    predicate=candidate.predicate,
                    current_revision=0,
                    updated_at=now,
                )
                expected = {}
            else:
                new_identity = None
                expected = None

            writes: list[MemoryRevision] = [new_revision]
            if promote and old is not None and old.status is MemoryStatus.ACTIVE:
                writes.append(replace(old, status=MemoryStatus.SUPERSEDED))

            outbox_id = ""
            outbox_events: tuple[OutboxEvent, ...] = ()
            if promote:
                outbox_id = f"op_{uuid4().hex[:16]}"
                outbox_events = (
                    OutboxEvent(
                        operation_id=outbox_id,
                        memory_id=memory_id,
                        revision=revision_no,
                        operation=OperationType.INDEX_REFRESH,
                        created_at=now,
                    ),
                )

            await self._store.commit(
                identities=(new_identity,) if new_identity is not None else (),
                revisions=writes,
                evidence=tuple(
                    MemoryEvidence(revision_ref=new_revision.key, source_id=ref)
                    for ref in candidate.evidence_refs
                ),
                outbox=outbox_events,
                expected_revisions=expected,
            )
            action = (
                "superseded"
                if old is not None and old.status is MemoryStatus.ACTIVE
                else "created"
            )
            if status is MemoryStatus.CANDIDATE:
                action = "kept_candidate"
            elif status is MemoryStatus.CONFLICT:
                action = "conflict"
            outcomes.append(
                ProposeOutcome(
                    memory_id=memory_id,
                    revision=revision_no,
                    status=status,
                    action=action,
                    policy_decision=policy_decision,
                    outbox_id=outbox_id,
                )
            )
        return tuple(outcomes)

    async def _append_episodic(
        self, candidate: Candidate, scope: MemoryScope, now: str
    ) -> ProposeOutcome:
        """经历类：每次一条新 identity，subject 带区分后缀，永不顶替。"""
        suffix = hashlib.sha256(f"{candidate.content}{now}{uuid4().hex}".encode()).hexdigest()[:8]
        subject = f"{candidate.subject}@{suffix}"
        key = actor_key(MemoryKind.EPISODIC, subject, candidate.predicate)
        memory_id = f"mem_{scope_key(scope)}:{key}"
        revision = MemoryRevision(
            memory_id=memory_id,
            revision=1,
            content=candidate.content,
            status=MemoryStatus.ACTIVE,
            evidence_type=candidate.evidence_type,
            evidence_refs=tuple(candidate.evidence_refs),
            observed_at=candidate.observed_at or now,
            created_at=now,
        )
        await self._store.commit(
            identities=(
                MemoryIdentity(
                    memory_id=memory_id,
                    scope=scope,
                    kind=MemoryKind.EPISODIC,
                    subject=subject,
                    predicate=candidate.predicate,
                    current_revision=1,
                    updated_at=now,
                ),
            ),
            revisions=(revision,),
            outbox=(
                OutboxEvent(
                    operation_id=f"op_{uuid4().hex[:16]}",
                    memory_id=memory_id,
                    revision=1,
                    operation=OperationType.INDEX_REFRESH,
                    created_at=now,
                ),
            ),
        )
        return ProposeOutcome(
            memory_id=memory_id,
            revision=1,
            status=MemoryStatus.ACTIVE,
            action="appended",
            policy_decision="episodic_append",
        )

    @staticmethod
    def _resolve_scope(candidate: Candidate, fallback: MemoryScope) -> MemoryScope:
        """suggested_scope 只是建议，应用重新检查：不允许越出 fallback 的租户。"""
        hint = candidate.suggested_scope
        if hint == "project" and fallback.project_id:
            return fallback
        if hint == "tenant":
            return MemoryScope(tenant_id=fallback.tenant_id)
        return fallback
