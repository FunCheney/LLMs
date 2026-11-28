"""生产记忆运行时：把框架目标态 `TargetMemoryRuntime` 装配到 PostgreSQL。

为什么单独一层而不是塞进 `memory.py`：框架层零外部依赖（psycopg 属于 apps），
`MemoryStoreV2` / 短期四存储都是 Protocol，连接、事务、线程池和 embedding 都是
装配侧的事。这里按 `migrations.py` 的 DDL 实现六个长期表 + 四个短期表，并让
`TargetMemoryRuntime` 直接可用于 `/v1/answer` 与 `/v1/memory`。

三条纪律：

1. **索引可重建**：向量列 `mf_memory_revisions.embedding` 是派生数据；embedding
   由注入的 embedder 生成，框架不知道用的是哪个模型。没有 embedder 时退化为
   关键词召回（接口不变，只是召回质量下降）。
2. **原子提交**：`commit()` 先对所有 `expected_revisions` 做 `FOR UPDATE` 校验，
   再写 identity/revision/evidence/outbox，同一事务；版本不符整批回滚。
3. **表级隔离**：表名前缀 `mf_` 固定，绝不使用知识库表 `rag_chunks`。
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from agent_framework.llm import LLMGateway
from agent_framework.memory import (
    Checkpoint,
    DerivationStatus,
    Event,
    EvidenceType,
    MemoryDerivation,
    MemoryEvidence,
    MemoryIdentity,
    MemoryKind,
    MemoryRevision,
    MemoryScope,
    MemoryStatus,
    OperationType,
    OutboxEvent,
    ShortTermMemory,
    Source,
    StateConflictError,
    StructuredSummary,
    Summary,
    TargetMemoryRuntime,
    TaskState,
    VersionConflictError,
    VersionedMemory,
    utc_now,
)
from agent_framework.memory.migrations import MIGRATIONS

logger = logging.getLogger(__name__)

KNOWLEDGE_TABLE = "rag_chunks"
_MF_PREFIX = "mf_"


def _vec_literal(vector: Sequence[float]) -> str:
    return json.dumps(list(vector))


def _json_dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _json_load(value: Any, default: Any) -> Any:
    if not value:
        return default
    if isinstance(value, (list, dict)):
        return value
    return json.loads(value)


def _scope_of(tenant_id: str, project_id: str | None) -> MemoryScope:
    return MemoryScope(tenant_id=tenant_id, project_id=project_id)


# --------------------------------------------------------------------------- #
# 行映射
# --------------------------------------------------------------------------- #


def _rev_from_row(row: Any) -> MemoryRevision:
    return MemoryRevision(
        memory_id=row[0],
        revision=int(row[1]),
        content=row[2],
        status=MemoryStatus(row[3]),
        evidence_type=EvidenceType(row[4]),
        evidence_refs=tuple(_json_load(row[5], [])),
        observed_at=row[6] or "",
        valid_from=row[7],
        review_after=row[8],
        supersedes=row[9],
        applicability=dict(_json_load(row[10], {})),
        policy_decision=row[11] or "",
        created_at=row[12] or "",
    )


_REV_COLUMNS = (
    "memory_id, revision, content, status, evidence_type, evidence_refs, "
    "observed_at, valid_from, review_after, supersedes, applicability, "
    "policy_decision, created_at"
)


def _identity_from_row(row: Any) -> MemoryIdentity:
    return MemoryIdentity(
        memory_id=row[0],
        scope=_scope_of(row[1], row[2]),
        kind=MemoryKind(row[3]),
        subject=row[4],
        predicate=row[5],
        current_revision=int(row[6]),
        updated_at=row[7] or "",
    )


_IDENTITY_COLUMNS = (
    "memory_id, tenant_id, project_id, kind, subject, predicate, current_revision, updated_at"
)


def _source_from_row(row: Any) -> Source:
    return Source(
        id=row[0],
        kind=row[1],
        scope=_scope_of(row[2], row[3]),
        created_at=row[6] or "",
        excerpt=row[5] or "",
        content_ref=row[4] or "",
    )


def _derivation_from_row(row: Any) -> MemoryDerivation:
    return MemoryDerivation(
        id=row[0],
        scope=_scope_of(row[1], row[2]),
        kind=MemoryKind(row[3]),
        content=row[4],
        depends_on=tuple(_json_load(row[5], [])),
        status=DerivationStatus(row[6]),
        version=int(row[7]),
        created_at=row[8] or "",
    )


def _outbox_from_row(row: Any) -> OutboxEvent:
    return OutboxEvent(
        operation_id=row[0],
        memory_id=row[1],
        revision=int(row[2]),
        operation=OperationType(row[3]),
        created_at=row[4] or "",
        attempts=int(row[5] or 0),
    )


# --------------------------------------------------------------------------- #
# 长期：MemoryStoreV2 的 PG 实现
# --------------------------------------------------------------------------- #


class PgMemoryStoreV2:
    """`MemoryStoreV2` 协议的 PG 六表实现。

    与知识库同库不同表（`mf_*` 前缀）；构造时执行版本化迁移，幂等。
    """

    def __init__(
        self,
        dsn: str,
        *,
        embedder: Any = None,
        dimension: int = 1024,
        executor: ThreadPoolExecutor | None = None,
        auto_migrate: bool = True,
    ) -> None:
        import psycopg

        self._embedder = embedder
        self._dimension = dimension
        self._owns_executor = executor is None
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="memory-v2"
        )
        self._conn: Any = psycopg.connect(dsn, autocommit=False)
        if auto_migrate:
            self._migrate_sync()

    @property
    def name(self) -> str:
        return f"pg_v2:{_MF_PREFIX}"

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    # -- 迁移（与框架 migrations.migrate 同语义，同步版供装配线程用） ----- #

    def _migrate_sync(self) -> None:
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_version ("
            "name TEXT PRIMARY KEY, version INTEGER NOT NULL, applied_at TEXT NOT NULL)"
        )
        row = self._conn.execute(
            "SELECT version FROM schema_version WHERE name = %s", ("agent_memory",)
        ).fetchone()
        applied = int(row[0]) if row else 0
        for migration in MIGRATIONS:
            if migration.version <= applied:
                continue
            for sql in migration.up:
                self._conn.execute(sql)
            self._conn.execute(
                "INSERT INTO schema_version (name, version, applied_at) VALUES (%s, %s, %s) "
                "ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, "
                "applied_at = EXCLUDED.applied_at",
                ("agent_memory", migration.version, utc_now().isoformat()),
            )
            applied = migration.version
        self._conn.commit()

    # -- 来源 -------------------------------------------------------------- #

    async def put_source(self, source: Source) -> None:
        await self._run(
            self._put_source_sync,
            (
                source.id,
                source.kind,
                source.scope.tenant_id,
                source.scope.project_id,
                source.content_ref,
                source.excerpt,
                source.created_at,
            ),
        )

    def _put_source_sync(self, values: tuple) -> None:
        self._conn.execute(
            "INSERT INTO mf_sources "
            "(id, kind, tenant_id, project_id, content_ref, excerpt, created_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (id) DO UPDATE SET kind=EXCLUDED.kind, tenant_id=EXCLUDED.tenant_id, "
            "project_id=EXCLUDED.project_id, content_ref=EXCLUDED.content_ref, "
            "excerpt=EXCLUDED.excerpt, created_at=EXCLUDED.created_at",
            values,
        )
        self._conn.commit()

    async def get_source(self, source_id: str) -> Source | None:
        row = await self._run(
            self._fetchone, "SELECT * FROM mf_sources WHERE id = %s", (source_id,)
        )
        return _source_from_row(row) if row else None

    # -- 身份 / revision --------------------------------------------------- #

    async def identity(
        self, scope: MemoryScope, kind: MemoryKind, subject: str, predicate: str
    ) -> MemoryIdentity | None:
        row = await self._run(
            self._fetchone,
            f"SELECT {_IDENTITY_COLUMNS} FROM mf_memory_items "
            "WHERE tenant_id=%s AND project_id IS NOT DISTINCT FROM %s "
            "AND kind=%s AND subject=%s AND predicate=%s",
            (scope.tenant_id, scope.project_id, kind.value, subject, predicate),
        )
        return _identity_from_row(row) if row else None

    async def put_identity(self, identity: MemoryIdentity) -> None:
        await self._run(self._put_identity_sync, identity)

    def _put_identity_sync(self, identity: MemoryIdentity) -> None:
        self._conn.execute(
            "INSERT INTO mf_memory_items "
            "(memory_id, tenant_id, project_id, kind, subject, predicate, "
            "current_revision, updated_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (memory_id) DO UPDATE SET "
            "current_revision=EXCLUDED.current_revision, "
            "updated_at=EXCLUDED.updated_at",
            (
                identity.memory_id,
                identity.scope.tenant_id,
                identity.scope.project_id,
                identity.kind.value,
                identity.subject,
                identity.predicate,
                identity.current_revision,
                identity.updated_at,
            ),
        )
        self._conn.commit()

    async def revision(self, memory_id: str, revision: int) -> MemoryRevision | None:
        row = await self._run(
            self._fetchone,
            f"SELECT {_REV_COLUMNS} FROM mf_memory_revisions "
            "WHERE memory_id=%s AND revision=%s",
            (memory_id, revision),
        )
        return _rev_from_row(row) if row else None

    async def current_revision(self, memory_id: str) -> MemoryRevision | None:
        row = await self._run(
            self._fetchone,
            "SELECT r.memory_id, r.revision, r.content, r.status, r.evidence_type, "
            "r.evidence_refs, r.observed_at, r.valid_from, r.review_after, r.supersedes, "
            "r.applicability, r.policy_decision, r.created_at "
            "FROM mf_memory_revisions r JOIN mf_memory_items i ON i.memory_id = r.memory_id "
            "WHERE i.memory_id=%s AND r.revision=i.current_revision",
            (memory_id,),
        )
        return _rev_from_row(row) if row else None

    async def revisions_of(self, memory_id: str) -> tuple[MemoryRevision, ...]:
        rows = await self._run(
            self._fetchall,
            f"SELECT {_REV_COLUMNS} FROM mf_memory_revisions WHERE memory_id=%s ORDER BY revision",
            (memory_id,),
        )
        return tuple(_rev_from_row(row) for row in rows)

    async def active_identities(self, scope: MemoryScope) -> tuple[MemoryIdentity, ...]:
        """记忆 scope 覆盖查询 scope：租户级对其下所有项目可见。"""
        rows = await self._run(
            self._fetchall,
            f"SELECT {_IDENTITY_COLUMNS} FROM mf_memory_items "
            "WHERE tenant_id=%s AND (project_id IS NULL OR project_id=%s) AND current_revision>0",
            (scope.tenant_id, scope.project_id),
        )
        return tuple(_identity_from_row(row) for row in rows)

    async def all_identities(self) -> tuple[MemoryIdentity, ...]:
        rows = await self._run(
            self._fetchall, f"SELECT {_IDENTITY_COLUMNS} FROM mf_memory_items"
        )
        return tuple(_identity_from_row(row) for row in rows)

    async def identity_by_id(self, memory_id: str) -> MemoryIdentity | None:
        row = await self._run(
            self._fetchone,
            f"SELECT {_IDENTITY_COLUMNS} FROM mf_memory_items WHERE memory_id=%s",
            (memory_id,),
        )
        return _identity_from_row(row) if row else None

    # -- evidence / derivation / outbox ------------------------------------ #

    async def put_evidence(self, evidence: MemoryEvidence) -> None:
        await self._run(
            self._execute_sync,
            "INSERT INTO mf_memory_evidence (revision_ref, source_id, excerpt) "
            "VALUES (%s,%s,%s) ON CONFLICT (revision_ref, source_id) DO NOTHING",
            (evidence.revision_ref, evidence.source_id, evidence.excerpt),
        )

    async def evidence_of(self, revision_ref: str) -> tuple[MemoryEvidence, ...]:
        rows = await self._run(
            self._fetchall,
            "SELECT revision_ref, source_id, excerpt FROM mf_memory_evidence WHERE revision_ref=%s",
            (revision_ref,),
        )
        return tuple(MemoryEvidence(row[0], row[1], row[2] or "") for row in rows)

    async def derivation(self, derivation_id: str) -> MemoryDerivation | None:
        row = await self._run(
            self._fetchone, "SELECT * FROM mf_memory_derivations WHERE id=%s", (derivation_id,)
        )
        return _derivation_from_row(row) if row else None

    async def put_derivation(self, derivation: MemoryDerivation) -> None:
        await self._run(
            self._execute_sync,
            "INSERT INTO mf_memory_derivations "
            "(id, tenant_id, project_id, kind, content, depends_on, status, version, created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (id) DO UPDATE SET content=EXCLUDED.content, "
            "depends_on=EXCLUDED.depends_on, status=EXCLUDED.status, version=EXCLUDED.version",
            (
                derivation.id,
                derivation.scope.tenant_id,
                derivation.scope.project_id,
                derivation.kind.value,
                derivation.content,
                _json_dump(derivation.depends_on),
                derivation.status.value,
                derivation.version,
                derivation.created_at,
            ),
        )

    async def derivations_depending_on(
        self, revision_ref: str
    ) -> tuple[MemoryDerivation, ...]:
        rows = await self._run(self._fetchall, "SELECT * FROM mf_memory_derivations")
        hit = tuple(
            _derivation_from_row(row)
            for row in rows
            if revision_ref in _json_load(row[5], [])
        )
        return hit

    async def pending_outbox(self) -> tuple[OutboxEvent, ...]:
        rows = await self._run(self._fetchall, "SELECT * FROM mf_outbox ORDER BY created_at")
        return tuple(_outbox_from_row(row) for row in rows)

    async def acknowledge_outbox(self, operation_id: str) -> None:
        await self._run(
            self._execute_sync, "DELETE FROM mf_outbox WHERE operation_id=%s", (operation_id,)
        )

    # -- 原子提交 ---------------------------------------------------------- #

    async def commit(
        self,
        *,
        identities: Sequence[MemoryIdentity] = (),
        revisions: Sequence[MemoryRevision] = (),
        evidence: Sequence[MemoryEvidence] = (),
        outbox: Sequence[OutboxEvent] = (),
        expected_revisions: dict[str, int] | None = None,
    ) -> None:
        vectors: Sequence[Sequence[float]] = ()
        if revisions and self._embedder is not None:
            texts = [f"{r.memory_id}:{r.content}" for r in revisions]
            loop = asyncio.get_running_loop()
            embedded = await loop.run_in_executor(
                self._executor, self._embedder.embed_documents, texts
            )
            vectors = [item.vector for item in embedded]
        await self._run(
            self._commit_sync,
            identities,
            revisions,
            evidence,
            outbox,
            expected_revisions or {},
            vectors,
        )

    def _commit_sync(
        self,
        identities: Sequence[MemoryIdentity],
        revisions: Sequence[MemoryRevision],
        evidence: Sequence[MemoryEvidence],
        outbox: Sequence[OutboxEvent],
        expected: dict[str, int],
        vectors: Sequence[Sequence[float]],
    ) -> None:
        try:
            # 乐观锁：先锁住要改的行，版本不符整批回滚（真实 FOR UPDATE）。
            for memory_id, expected_revision in expected.items():
                row = self._conn.execute(
                    "SELECT current_revision FROM mf_memory_items WHERE memory_id=%s FOR UPDATE",
                    (memory_id,),
                ).fetchone()
                actual = int(row[0]) if row else 0
                if actual != expected_revision:
                    raise VersionConflictError(
                        f"memory {memory_id} 版本冲突：expected={expected_revision} actual={actual}"
                    )

            for identity in identities:
                self._conn.execute(
                    "INSERT INTO mf_memory_items "
                    "(memory_id, tenant_id, project_id, kind, subject, predicate, "
                    "current_revision, updated_at) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (memory_id) DO UPDATE SET "
                    "current_revision=EXCLUDED.current_revision, "
                    "kind=EXCLUDED.kind, subject=EXCLUDED.subject, predicate=EXCLUDED.predicate, "
                    "updated_at=EXCLUDED.updated_at",
                    (
                        identity.memory_id,
                        identity.scope.tenant_id,
                        identity.scope.project_id,
                        identity.kind.value,
                        identity.subject,
                        identity.predicate,
                        identity.current_revision,
                        identity.updated_at,
                    ),
                )

            for index, revision in enumerate(revisions):
                vector = _vec_literal(vectors[index]) if index < len(vectors) else None
                self._conn.execute(
                    "INSERT INTO mf_memory_revisions "
                    "(memory_id, revision, content, status, evidence_type, evidence_refs, "
                    "observed_at, valid_from, review_after, supersedes, applicability, "
                    "policy_decision, created_at, embedding) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) "
                    "ON CONFLICT (memory_id, revision) DO UPDATE SET "
                    "content=EXCLUDED.content, status=EXCLUDED.status, "
                    "evidence_refs=EXCLUDED.evidence_refs, applicability=EXCLUDED.applicability, "
                    "policy_decision=EXCLUDED.policy_decision, embedding=EXCLUDED.embedding",
                    (
                        revision.memory_id,
                        revision.revision,
                        revision.content,
                        revision.status.value,
                        revision.evidence_type.value,
                        _json_dump(revision.evidence_refs),
                        revision.observed_at,
                        revision.valid_from,
                        revision.review_after,
                        revision.supersedes,
                        _json_dump(revision.applicability),
                        revision.policy_decision,
                        revision.created_at,
                        vector,
                    ),
                )

            for item in evidence:
                self._conn.execute(
                    "INSERT INTO mf_memory_evidence (revision_ref, source_id, excerpt) "
                    "VALUES (%s,%s,%s) ON CONFLICT (revision_ref, source_id) DO NOTHING",
                    (item.revision_ref, item.source_id, item.excerpt),
                )

            for event in outbox:
                self._conn.execute(
                    "INSERT INTO mf_outbox "
                    "(operation_id, memory_id, revision, operation, created_at, attempts) "
                    "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT (operation_id) DO NOTHING",
                    (
                        event.operation_id,
                        event.memory_id,
                        event.revision,
                        event.operation.value,
                        event.created_at,
                        event.attempts,
                    ),
                )
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise

    # -- 混合召回 ---------------------------------------------------------- #

    async def search_hybrid(
        self, query: str, *, scope: MemoryScope, top_k: int
    ) -> tuple[tuple[MemoryRevision, float], ...]:
        if not query.strip() or top_k <= 0:
            return ()
        literal: str | None = None
        if self._embedder is not None:
            loop = asyncio.get_running_loop()
            embedded = await loop.run_in_executor(
                self._executor, self._embedder.embed_documents, [query]
            )
            literal = _vec_literal(embedded[0].vector)
            rows = await self._run(
                self._fetchall,
                f"SELECT {_REV_COLUMNS}, "
                "1 - (r.embedding <=> %s::vector) AS score "
                "FROM mf_memory_revisions r JOIN mf_memory_items i ON i.memory_id=r.memory_id "
                "WHERE i.tenant_id=%s AND (i.project_id IS NULL OR i.project_id=%s) "
                "AND r.status='active' AND r.embedding IS NOT NULL "
                "ORDER BY r.embedding <=> %s::vector LIMIT %s",
                (literal, scope.tenant_id, scope.project_id, literal, top_k),
            )
            return tuple((_rev_from_row(row), float(row[13])) for row in rows)

        # 无 embedder：关键词召回（偏保守，宁可漏也不误召回）。
        rows = await self._run(
            self._fetchall,
            f"SELECT {_REV_COLUMNS}, i.subject, i.predicate "
            "FROM mf_memory_revisions r "
            "JOIN mf_memory_items i ON i.memory_id=r.memory_id "
            "WHERE i.tenant_id=%s AND (i.project_id IS NULL OR i.project_id=%s) "
            "AND r.status='active'",
            (scope.tenant_id, scope.project_id),
        )
        terms = [term for term in query.lower().split() if term]
        scored: list[tuple[MemoryRevision, float]] = []
        for row in rows:
            revision = _rev_from_row(row)
            # 身份坐标参与关键词召回：按属性名查（"数据库"）也能命中只写值的正文。
            haystack = f"{revision.content} {row[13]} {row[14]}".lower()
            overlap = sum(1 for term in terms if term in haystack) / max(len(terms), 1)
            if overlap > 0:
                scored.append((revision, overlap))
        scored.sort(key=lambda item: -item[1])
        return tuple(scored[:top_k])

    # -- 同步执行辅助 ------------------------------------------------------ #

    def _fetchone(self, sql: str, args: Sequence[Any] = ()) -> Any:
        return self._conn.execute(sql, tuple(args)).fetchone()

    def _fetchall(self, sql: str, args: Sequence[Any] = ()) -> list[Any]:
        return self._conn.execute(sql, tuple(args)).fetchall()

    def _execute_sync(self, sql: str, args: Sequence[Any] = ()) -> None:
        self._conn.execute(sql, tuple(args))
        self._conn.commit()

    async def _run(self, func: Any, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, functools.partial(func, *args)
        )


# --------------------------------------------------------------------------- #
# 短期：四个存储的 PG 实现
# --------------------------------------------------------------------------- #


class PgTaskStateStore:
    def __init__(self, conn: Any, run: Any) -> None:
        self._conn = conn
        self._run = run

    async def read(self, task_key: tuple[str, str, str]) -> TaskState | None:
        row = await self._run(
            self._fetchone,
            "SELECT state_json FROM mf_task_state WHERE tenant_id=%s AND user_id=%s AND task_id=%s",
            task_key,
        )
        return TaskState.from_dict(_json_load(row[0], {})) if row else None

    async def save(
        self, task_key: tuple[str, str, str], state: TaskState, *, expected_version: int
    ) -> TaskState:
        return await self._run(self._save_sync, task_key, state, expected_version)

    def _save_sync(
        self, task_key: tuple[str, str, str], state: TaskState, expected_version: int
    ) -> TaskState:
        stored = TaskState(**{**state.to_dict(), "version": expected_version + 1})
        if expected_version == 0:
            cursor = self._conn.execute(
                "INSERT INTO mf_task_state "
                    "(tenant_id, user_id, task_id, state_json, version, updated_at) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (*task_key, _json_dump(state.to_dict()), stored.version, utc_now().isoformat()),
            )
        else:
            cursor = self._conn.execute(
                "UPDATE mf_task_state SET state_json=%s, version=%s, updated_at=%s "
                "WHERE tenant_id=%s AND user_id=%s AND task_id=%s AND version=%s",
                (
                    _json_dump(state.to_dict()),
                    stored.version,
                    utc_now().isoformat(),
                    *task_key,
                    expected_version,
                ),
            )
        self._conn.commit()
        if cursor.rowcount == 0:
            raise StateConflictError(
                f"task_state 版本冲突：expected={expected_version}，重读再试"
            )
        return stored

    def _fetchone(self, sql: str, args: Sequence[Any]) -> Any:
        return self._conn.execute(sql, tuple(args)).fetchone()


class PgEventLog:
    def __init__(self, conn: Any, run: Any) -> None:
        self._conn = conn
        self._run = run

    async def append(self, task_key: tuple[str, str, str], event: Event) -> bool:
        return await self._run(self._append_sync, task_key, event)

    def _append_sync(self, task_key: tuple[str, str, str], event: Event) -> bool:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq),0)+1 FROM mf_events "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s",
            task_key,
        ).fetchone()
        seq = int(row[0])
        cursor = self._conn.execute(
            "INSERT INTO mf_events "
            "(tenant_id, user_id, task_id, seq, event_id, interaction_id, role, "
            "payload, created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (tenant_id, user_id, task_id, event_id) DO NOTHING",
            (
                *task_key,
                seq,
                event.event_id,
                event.interaction_id,
                event.role,
                event.payload,
                event.created_at,
            ),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    async def read_after(self, task_key: tuple[str, str, str], seq: int) -> tuple[Event, ...]:
        rows = await self._run(
            self._fetchall,
            "SELECT seq, event_id, interaction_id, role, payload, created_at FROM mf_events "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s AND seq>%s ORDER BY seq",
            (*task_key, seq),
        )
        return tuple(self._to_event(row) for row in rows)

    async def all_events(self, task_key: tuple[str, str, str]) -> tuple[Event, ...]:
        rows = await self._run(
            self._fetchall,
            "SELECT seq, event_id, interaction_id, role, payload, created_at FROM mf_events "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s ORDER BY seq",
            task_key,
        )
        return tuple(self._to_event(row) for row in rows)

    @staticmethod
    def _to_event(row: Any) -> Event:
        return Event(
            seq=int(row[0]),
            event_id=row[1],
            interaction_id=row[2],
            role=row[3],
            payload=row[4],
            created_at=float(row[5]),
        )

    def _fetchall(self, sql: str, args: Sequence[Any]) -> list[Any]:
        return self._conn.execute(sql, tuple(args)).fetchall()


class PgSummaryStore:
    def __init__(self, conn: Any, run: Any) -> None:
        self._conn = conn
        self._run = run

    async def latest(self, task_key: tuple[str, str, str]) -> Summary | None:
        row = await self._run(
            self._fetchone,
            "SELECT body_json, covered_through_seq, source_refs, version FROM mf_summaries "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s ORDER BY version DESC LIMIT 1",
            task_key,
        )
        if row is None:
            return None
        return Summary(
            body=StructuredSummary.from_dict(_json_load(row[0], {})),
            covered_through_seq=int(row[1]),
            source_refs=tuple(_json_load(row[2], [])),
            version=int(row[3]),
        )

    async def save(
        self, task_key: tuple[str, str, str], summary: Summary, *, expected_version: int
    ) -> Summary:
        return await self._run(self._save_sync, task_key, summary, expected_version)

    def _save_sync(
        self, task_key: tuple[str, str, str], summary: Summary, expected_version: int
    ) -> Summary:
        current = self._conn.execute(
            "SELECT COALESCE(MAX(version),0) FROM mf_summaries "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s",
            task_key,
        ).fetchone()
        actual = int(current[0])
        if actual != expected_version:
            raise StateConflictError(
                f"summary 版本冲突：expected={expected_version} actual={actual}"
            )
        stored = Summary(
            body=summary.body,
            covered_through_seq=summary.covered_through_seq,
            source_refs=summary.source_refs,
            version=expected_version + 1,
        )
        self._conn.execute(
            "INSERT INTO mf_summaries "
            "(tenant_id, user_id, task_id, body_json, covered_through_seq, "
                "source_refs, version, created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                *task_key,
                _json_dump(stored.body.to_dict()),
                stored.covered_through_seq,
                _json_dump(stored.source_refs),
                stored.version,
                utc_now().isoformat(),
            ),
        )
        self._conn.commit()
        return stored

    def _fetchone(self, sql: str, args: Sequence[Any]) -> Any:
        return self._conn.execute(sql, tuple(args)).fetchone()


class PgCheckpointStore:
    def __init__(self, conn: Any, run: Any) -> None:
        self._conn = conn
        self._run = run

    async def save(self, checkpoint: Checkpoint) -> None:
        await self._run(self._save_sync, checkpoint)

    def _save_sync(self, checkpoint: Checkpoint) -> None:
        self._conn.execute(
            "INSERT INTO mf_checkpoints "
            "(tenant_id, user_id, task_id, thread_id, version, state_json, "
            "state_applied_seq, next_node, pending_calls, created_at) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (tenant_id, user_id, task_id, version) DO UPDATE SET "
            "state_json=EXCLUDED.state_json, state_applied_seq=EXCLUDED.state_applied_seq, "
            "next_node=EXCLUDED.next_node, pending_calls=EXCLUDED.pending_calls",
            (
                checkpoint.tenant_id,
                checkpoint.user_id,
                checkpoint.task_id,
                checkpoint.thread_id,
                checkpoint.version,
                _json_dump(checkpoint.state.to_dict()),
                checkpoint.state_applied_seq,
                checkpoint.next_node,
                _json_dump(checkpoint.pending_calls),
                checkpoint.created_at,
            ),
        )
        self._conn.commit()

    async def latest(self, task_key: tuple[str, str, str]) -> Checkpoint | None:
        row = await self._run(
            self._fetchone,
            "SELECT thread_id, version, state_json, state_applied_seq, next_node, "
            "pending_calls, created_at FROM mf_checkpoints "
            "WHERE tenant_id=%s AND user_id=%s AND task_id=%s ORDER BY version DESC LIMIT 1",
            task_key,
        )
        if row is None:
            return None
        return Checkpoint(
            tenant_id=task_key[0],
            user_id=task_key[1],
            task_id=task_key[2],
            thread_id=row[0],
            version=int(row[1]),
            state=TaskState.from_dict(_json_load(row[2], {})),
            state_applied_seq=int(row[3]),
            next_node=row[4] or "",
            pending_calls=tuple(_json_load(row[5], [])),
            created_at=row[6] or "",
        )

    def _fetchone(self, sql: str, args: Sequence[Any]) -> Any:
        return self._conn.execute(sql, tuple(args)).fetchone()


# --------------------------------------------------------------------------- #
# 装配
# --------------------------------------------------------------------------- #


def build_pg_target_runtime(
    dsn: str,
    *,
    gateway: LLMGateway | None = None,
    embedder: Any = None,
    summarizer: Any = None,
    counter: Any = None,
    tenant_id: str = "default",
) -> TargetMemoryRuntime:
    """直接构造生产可用的目标态运行时。

    `gateway` 保留在签名里便于调用方统一装配形状；结构化摘要器由调用方注入
    （需要 cheap 档 LLM 时从 gateway 构造），框架不替应用决定谁来摘要。
    """
    del gateway  # 门面参数，摘要器由调用方注入
    store = PgMemoryStoreV2(dsn, embedder=embedder)
    run = store._run  # noqa: SLF001 - 同包装配，四个短期 store 共用同一执行器

    async def run_sql(func: Any, *args: Any) -> Any:
        return await run(func, *args)

    short_term = ShortTermMemory(
        state_store=PgTaskStateStore(store._conn, run_sql),  # noqa: SLF001
        event_log=PgEventLog(store._conn, run_sql),  # noqa: SLF001
        summary_store=PgSummaryStore(store._conn, run_sql),  # noqa: SLF001
        checkpoint_store=PgCheckpointStore(store._conn, run_sql),  # noqa: SLF001
    )
    versioned = VersionedMemory(store, default_scope=MemoryScope(tenant_id=tenant_id))
    return TargetMemoryRuntime(
        versioned=versioned,
        short_term=short_term,
        counter=counter,
        summarizer=summarizer,
        closer=store.close,
    )


__all__ = [
    "KNOWLEDGE_TABLE",
    "PgMemoryStoreV2",
    "PgTaskStateStore",
    "PgEventLog",
    "PgSummaryStore",
    "PgCheckpointStore",
    "build_pg_target_runtime",
]
