"""记忆系统的版本化 DDL（docs/w7/design/memory_long-09.md 六表 + memory_short-10.md 三结构）。

为什么需要这个文件：仓库此前只有 `growth_agent/memory.py:55` 一条
`CREATE TABLE IF NOT EXISTS agent_memories`，没有 alembic/migrations。文档目标态
有 9 张表（长期 6 + 短期 3），字段还会演进——继续用裸 CREATE 会出现三种
事故：旧库缺列运行时报错、新库表名拼错、升级脚本重放一半。

设计选择：

- **不用 Alembic 依赖**：框架零 ML/零重依赖的纪律同样适用于迁移。这里是
  纯 SQL 字符串 + 一个 `schema_version` 表，任何能执行 SQL 的连接都能用
  （ psycopg / asyncpg / 测试里的假 conn）。
- **`IF NOT EXISTS` + 版本表**：DDL 幂等；`current_version()` 读版本表，
  `migrate()` 只执行大于当前版本的步骤。新增字段写新版本而不是改旧 SQL
  （改旧 SQL 会让已升级的库和应用认为的不一致）。
- **不自动删表**：`down` 只降到目标版本，且默认禁用（破坏性操作必须显式）。
- **SQL 只是契约**：本模块不连数据库。实现了 `_Executor` 协议的连接对象
  由 apps 层注入（与 embedding/LLM 同一纪律）。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "LATEST_VERSION",
    "Migration",
    "MigrationError",
    "MIGRATIONS",
    "current_version",
    "migrate",
    "render_sql",
    "target_ddl",
]


class MigrationError(RuntimeError):
    """迁移失败：版本表与实际 DDL 不一致，或降级被拒绝。"""


@runtime_checkable
class _Executor(Protocol):
    """最小执行器协议。asyncpg 的 Connection/Pool、测试假对象都能满足。

    `execute` 带可变参数是为了兼容两种驱动： psycopg 用 `%s`、asyncpg 用
    `$1`，绑定参数都走同一入口；没有参数的 DDL 直接传 SQL 即可。
    """

    async def execute(self, sql: str, *args: Any) -> Any: ...

    async def fetchval(self, sql: str, *args: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class Migration:
    version: int
    name: str
    up: tuple[str, ...]
    down: tuple[str, ...]

    @property
    def filename(self) -> str:
        return f"{self.version:03d}_{self.name}.sql"


_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS schema_version (
    name        TEXT PRIMARY KEY,
    version     INTEGER NOT NULL,
    applied_at  TEXT NOT NULL
);
"""

# 版本 1：长期记忆六表。表前缀 `mf_` 避免与知识库 pgvector 表撞名——
# 与 docs/w7/memory-vs-knowledge-02.md 的"namespace 隔离"对应。
_V1 = (
    """
    CREATE TABLE IF NOT EXISTS mf_sources (
        id           TEXT PRIMARY KEY,
        kind         TEXT NOT NULL,
        tenant_id    TEXT NOT NULL,
        project_id   TEXT,
        content_ref  TEXT,
        excerpt      TEXT,
        created_at   TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_memory_items (
        memory_id        TEXT PRIMARY KEY,
        tenant_id        TEXT NOT NULL,
        project_id       TEXT,
        kind             TEXT NOT NULL,
        subject          TEXT NOT NULL,
        predicate        TEXT NOT NULL,
        current_revision INTEGER NOT NULL DEFAULT 0,
        updated_at       TEXT NOT NULL,
        UNIQUE (tenant_id, project_id, kind, subject, predicate)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_memory_revisions (
        memory_id       TEXT NOT NULL,
        revision        INTEGER NOT NULL,
        content         TEXT NOT NULL,
        status          TEXT NOT NULL,
        evidence_type   TEXT NOT NULL,
        evidence_refs   TEXT NOT NULL DEFAULT '[]',
        observed_at     TEXT,
        valid_from      TEXT,
        review_after    TEXT,
        supersedes      TEXT,
        applicability   TEXT NOT NULL DEFAULT '{}',
        policy_decision TEXT NOT NULL DEFAULT '',
        created_at      TEXT NOT NULL,
        PRIMARY KEY (memory_id, revision),
        FOREIGN KEY (memory_id) REFERENCES mf_memory_items(memory_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_memory_evidence (
        revision_ref TEXT NOT NULL,
        source_id    TEXT NOT NULL,
        excerpt      TEXT NOT NULL DEFAULT '',
        PRIMARY KEY (revision_ref, source_id),
        FOREIGN KEY (source_id) REFERENCES mf_sources(id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_memory_derivations (
        id          TEXT PRIMARY KEY,
        tenant_id   TEXT NOT NULL,
        project_id  TEXT,
        kind        TEXT NOT NULL,
        content     TEXT NOT NULL,
        depends_on  TEXT NOT NULL DEFAULT '[]',
        status      TEXT NOT NULL DEFAULT 'derived',
        version     INTEGER NOT NULL DEFAULT 1,
        created_at  TEXT NOT NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_outbox (
        operation_id TEXT PRIMARY KEY,
        memory_id    TEXT NOT NULL,
        revision     INTEGER NOT NULL,
        operation    TEXT NOT NULL,
        created_at   TEXT NOT NULL,
        attempts     INTEGER NOT NULL DEFAULT 0
    );
    """,
    # 索引：按 scope + 属性查询是最常用的常驻/属性读取路径。
    "CREATE INDEX IF NOT EXISTS idx_mf_items_scope ON mf_memory_items(tenant_id, project_id);",
    "CREATE INDEX IF NOT EXISTS idx_mf_revisions_status ON mf_memory_revisions(status);",
    "CREATE INDEX IF NOT EXISTS idx_mf_outbox_pending ON mf_outbox(operation, attempts);",
)

# 版本 2：短期记忆三结构 + 版本化检查点。与长期表同库但语义独立——
# 短期随任务走、任务完成归档后清理；长期跨任务、几乎不物理删。
_V2 = (
    """
    CREATE TABLE IF NOT EXISTS mf_task_state (
        tenant_id    TEXT NOT NULL,
        user_id      TEXT NOT NULL,
        task_id      TEXT NOT NULL,
        state_json   TEXT NOT NULL,
        version      INTEGER NOT NULL DEFAULT 0,
        updated_at   TEXT NOT NULL,
        PRIMARY KEY (tenant_id, user_id, task_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_events (
        tenant_id      TEXT NOT NULL,
        user_id        TEXT NOT NULL,
        task_id        TEXT NOT NULL,
        seq            INTEGER NOT NULL,
        event_id       TEXT NOT NULL,
        interaction_id TEXT NOT NULL,
        role           TEXT NOT NULL,
        payload        TEXT NOT NULL,
        created_at     REAL NOT NULL,
        PRIMARY KEY (tenant_id, user_id, task_id, seq),
        UNIQUE (tenant_id, user_id, task_id, event_id)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_summaries (
        tenant_id            TEXT NOT NULL,
        user_id              TEXT NOT NULL,
        task_id              TEXT NOT NULL,
        body_json            TEXT NOT NULL,
        covered_through_seq  INTEGER NOT NULL,
        source_refs          TEXT NOT NULL DEFAULT '[]',
        version              INTEGER NOT NULL DEFAULT 0,
        created_at           TEXT NOT NULL,
        PRIMARY KEY (tenant_id, user_id, task_id, version)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS mf_checkpoints (
        tenant_id          TEXT NOT NULL,
        user_id            TEXT NOT NULL,
        task_id            TEXT NOT NULL,
        thread_id          TEXT NOT NULL,
        version            INTEGER NOT NULL,
        state_json         TEXT NOT NULL,
        state_applied_seq  INTEGER NOT NULL DEFAULT 0,
        next_node          TEXT NOT NULL DEFAULT '',
        pending_calls      TEXT NOT NULL DEFAULT '[]',
        created_at         TEXT NOT NULL,
        PRIMARY KEY (tenant_id, user_id, task_id, version)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_mf_events_read "
    "ON mf_events(tenant_id, user_id, task_id, seq);",
    "CREATE INDEX IF NOT EXISTS idx_mf_checkpoints_latest "
    "ON mf_checkpoints(tenant_id, user_id, task_id, version DESC);",
)

# 版本 3：向量列。设计文档要求全文 + 向量混合召回，索引是可重建的读取结构；
# 列加在 revision 上（内容都在 revision），embedding 由 store 实现侧生成，
# 框架不依赖任何 embedding 模型。
_V3 = (
    """
    ALTER TABLE mf_memory_revisions
        ADD COLUMN IF NOT EXISTS embedding vector(1024);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_mf_revisions_embedding
        ON mf_memory_revisions USING hnsw (embedding vector_cosine_ops);
    """,
)

MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="long_term_six_tables",
        up=_V1,
        down=(
            "DROP TABLE IF EXISTS mf_outbox;",
            "DROP TABLE IF EXISTS mf_memory_derivations;",
            "DROP TABLE IF EXISTS mf_memory_evidence;",
            "DROP TABLE IF EXISTS mf_memory_revisions;",
            "DROP TABLE IF EXISTS mf_memory_items;",
            "DROP TABLE IF EXISTS mf_sources;",
        ),
    ),
    Migration(
        version=2,
        name="short_term_state_events_summaries",
        up=_V2,
        down=(
            "DROP TABLE IF EXISTS mf_checkpoints;",
            "DROP TABLE IF EXISTS mf_summaries;",
            "DROP TABLE IF EXISTS mf_events;",
            "DROP TABLE IF EXISTS mf_task_state;",
        ),
    ),
    Migration(
        version=3,
        name="revision_embedding",
        up=_V3,
        down=("ALTER TABLE mf_memory_revisions DROP COLUMN IF EXISTS embedding;",),
    ),
)

LATEST_VERSION = max(m.version for m in MIGRATIONS)


async def current_version(executor: _Executor, *, name: str = "agent_memory") -> int:
    """读当前版本。版本表不存在时返回 0（全新库）。"""
    try:
        value = await executor.fetchval("SELECT version FROM schema_version WHERE name = $1", name)
    except Exception:  # noqa: BLE001 - 表不存在由具体驱动报不同异常，统一当 0
        return 0
    return int(value) if value is not None else 0


async def migrate(
    executor: _Executor,
    *,
    target: int | None = None,
    name: str = "agent_memory",
    allow_down: bool = False,
    clock: Callable[[], str] | None = None,
    statements: list[str] | None = None,
) -> int:
    """把 schema 升到 target（默认最新）。返回执行后的版本号。

    `statements` 是测试注入点：生产传 None 用真实 SQL，测试传记录 SQL 的
    列表即可断言"执行了哪些语句"，不需要真数据库。

    降级默认拒绝——删表是不可逆操作，必须显式 `allow_down=True`。
    """
    dest = LATEST_VERSION if target is None else int(target)
    if dest < 0 or dest > LATEST_VERSION:
        raise MigrationError(f"未知目标版本：{dest}（可用 0..{LATEST_VERSION}）")

    now = (
        clock
        or (
            lambda: (
                __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
            )
        )
    )()
    await executor.execute(_VERSION_TABLE)

    applied = await current_version(executor, name=name)
    if applied == dest:
        return applied
    if applied > dest and not allow_down:
        raise MigrationError(f"拒绝降级：当前 {applied} → {dest}；确需删表请传 allow_down=True")

    plan: list[Migration] = (
        [m for m in MIGRATIONS if applied < m.version <= dest]
        if dest > applied
        else [m for m in reversed(MIGRATIONS) if dest < m.version <= applied]
    )

    for migration in plan:
        sqls = migration.up if dest > applied else migration.down
        for sql in sqls:
            await executor.execute(sql)
            if statements is not None:
                statements.append(sql)
        version = dest if dest > applied else migration.version - 1
        await executor.execute(
            "INSERT INTO schema_version (name, version, applied_at) "
            "VALUES ($1, $2, $3) "
            "ON CONFLICT (name) DO UPDATE SET version = EXCLUDED.version, "
            "applied_at = EXCLUDED.applied_at",
            name,
            version,
            now,
        )
        applied = version
    return applied


def render_sql(*, target: int | None = None) -> str:
    """导出 SQL 文本，供 DBA 人工审核或离线执行。"""
    dest = LATEST_VERSION if target is None else int(target)
    parts = [_VERSION_TABLE]
    for migration in MIGRATIONS:
        if migration.version <= dest:
            parts.append(f"-- {migration.filename}")
            parts.extend(migration.up)
    return "\n".join(parts)


def target_ddl() -> str:
    """兼容旧调用的别名：导出全部 DDL。"""
    return render_sql()
