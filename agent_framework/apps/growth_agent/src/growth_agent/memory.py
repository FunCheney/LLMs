"""W7 记忆运行时（产品层的**唯一装配点**）。

依赖方向与 `rag.py` 相同：growth_agent → rag_mvp（embedding/pgvector），
框架侧只拿到 `MemoryStore` 协议的实现。

三个刻意决策：

1. **记忆用独立的表和独立的 schema**（`agent_memories`，字段按 MemoryRecord
   逐列建），而不是塞进 `rag_chunks`。namespace 隔离的最强形态是"表级"：
   同库不同表，检索互不污染，也不用借 metadata 字段模拟结构。
2. **复用检索链路已加载的 bge-m3**（`AsyncRetriever` 内部的 embedder），
   不再实例化第二份模型——那是 18 秒冷启动 ×2，只为了让记忆用一个
   "自己的" embedder，不值得。sparse 模式没有 embedder：记忆降级关闭
   并打 WARNING（CI 的 sparse 档本来就跑不到真记忆）。
3. **提取只在"显式记忆指令"出现时跑 LLM**（"记住/以后要/不要…"的字面
   匹配，零成本正则）。每轮都提取是 W7 任务清单点名的成本陷阱；
   字面预筛 + 命中才调 cheap 档，把提取成本压到"只在用户真的想记住时"。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from agent_framework import Settings
from agent_framework.llm import ChatCall, LLMGateway, Message, MessageRole
from agent_framework.memory import (
    Candidate,
    EvidenceType,
    ExtractionSpec,
    MemoryExtractor,
    MemoryItem,
    MemoryKind,
    MemoryRecord,
    MemoryResult,
    MemoryScope,
    Source,
    StructuredSummary,
    TargetMemoryRuntime,
    WriteOutcome,
    is_explicit_instruction,
)
from agent_framework.memory.compaction import build_messages_from_material
from agent_framework.memory.schema import utc_now

from growth_agent.memory_target import build_pg_target_runtime

logger = logging.getLogger(__name__)


# 品牌场景的提取词表：这段是**产品语义**，放在产品层。
# 框架只提供 ExtractionSpec 与格式/信任级规则，不知识别 brand_tone 是什么。
GROWTH_EXTRACT_SPEC = ExtractionSpec(
    keys=frozenset({"brand_tone", "forbidden_words", "past_topics"}),
    scene_rules=(
        "- brand_tone 只收品牌整体语气/人设（如 专业克制、年轻活泼）；"
        "写作手法（句长、标点、排版）不是调性，不要归到 brand_tone\n"
        "- forbidden_words 只收具体的词或固定表述（如「最」「第一」「最好用」）\n"
        "- past_topics 只收做过的选题/内容主题"
    ),
)


def _vec_literal(vector: Sequence[float]) -> str:
    """pgvector 的文本向量形态（"[1.0,2.0]"）。json.dumps 恰好同构。"""
    return json.dumps(list(vector))


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS {table} (
    id TEXT PRIMARY KEY,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    confidence REAL NOT NULL,
    source_session TEXT NOT NULL,
    trust TEXT NOT NULL,
    created_at DOUBLE PRECISION NOT NULL,
    expires_at DOUBLE PRECISION,
    dedupe_hash TEXT NOT NULL,
    superseded_by TEXT,
    embedding vector({dimension})
);
CREATE INDEX IF NOT EXISTS {table}_embedding_idx
    ON {table} USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS {table}_key_idx ON {table} (key);
"""

_UPSERT_SQL = """
INSERT INTO {table} (id, key, value, confidence, source_session, trust,
                     created_at, expires_at, dedupe_hash, superseded_by, embedding)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (id) DO UPDATE SET
    key = EXCLUDED.key,
    value = EXCLUDED.value,
    confidence = EXCLUDED.confidence,
    source_session = EXCLUDED.source_session,
    trust = EXCLUDED.trust,
    expires_at = EXCLUDED.expires_at,
    dedupe_hash = EXCLUDED.dedupe_hash,
    superseded_by = EXCLUDED.superseded_by,
    embedding = EXCLUDED.embedding
"""

_SEARCH_SQL = """
SELECT id, key, value, confidence, source_session, trust, created_at,
       expires_at, dedupe_hash, superseded_by,
       1 - (embedding <=> %s::vector) AS score
FROM {table}
ORDER BY embedding <=> %s::vector
LIMIT %s
"""

_SELECT_ALL_SQL = """
SELECT id, key, value, confidence, source_session, trust, created_at,
       expires_at, dedupe_hash, superseded_by
FROM {table}
"""

_DELETE_SQL = "DELETE FROM {table} WHERE id = ANY(%s)"

_IDENTIFIER = re.compile(r"^[A-Za-z0-9_]+$")

# 知识库的表名（W5/W6 的 rag_chunks）。只用于"记忆不许借住"这条断言，
# 不在这里读写它——跨表操作会让两条链路重新耦合。
KNOWLEDGE_TABLE = "rag_chunks"

_COLUMNS = (
    "id",
    "key",
    "value",
    "confidence",
    "source_session",
    "trust",
    "created_at",
    "expires_at",
    "dedupe_hash",
    "superseded_by",
)


class PgVectorMemoryStore:
    """`MemoryStore` 协议的 pgvector 实现。

    与 `rag_chunks` 同一个数据库、**不同的表**（namespace 隔离）。
    写路径单事务批量提交（顶替记录 + 新记录一起写，失败整体回滚）——
    对齐框架协议注释里的"单次 upsert 是一个提交单元"。
    """

    def __init__(
        self,
        dsn: str,
        embedder: Any,
        *,
        table: str = "agent_memories",
        dimension: int = 1024,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        if not _IDENTIFIER.match(table):
            raise ValueError(f"非法表名：{table!r}")
        # 记忆与知识库**必须**不同表（Gate 7 #5 的隔离判据）。把它们配成同一张表
        # 不会立刻报错，只会让记忆项混进检索候选、编号指到记忆上——症状是
        # "引用里出现了一条谁都没写过的资料"。在构造函数里挡住这类配置。
        if table == KNOWLEDGE_TABLE:
            raise ValueError(
                f"记忆表不能是知识库表 {KNOWLEDGE_TABLE!r}："
                f"记忆与知识库必须表级隔离（见 docs/w7/memory-vs-knowledge-02.md）"
            )
        self._dsn = dsn
        self._embedder = embedder
        self._table = table
        self._dimension = dimension
        self._owns_executor = executor is None
        # 单线程：写库串行（同表同索引），与 AsyncDocumentStore 同一取舍。
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="memory-store"
        )
        self._conn: Any = None
        self._connect_and_init()

    # -- 协议实现 ---------------------------------------------------------- #

    @property
    def name(self) -> str:
        return f"pgvector:{self._table}"

    async def upsert(self, records: Sequence[MemoryRecord]) -> int:
        if not records:
            return 0
        texts = [f"{r.key}: {r.value}" for r in records]
        vectors = await self._embed(texts)
        rows = [
            (
                r.id,
                r.key,
                r.value,
                r.confidence,
                r.source_session,
                r.trust,
                r.created_at,
                r.expires_at,
                r.dedupe_hash,
                r.superseded_by,
                _vec_literal(v),
            )
            for r, v in zip(records, vectors, strict=True)
        ]
        return await self._run(self._upsert_sync, rows)

    async def search(self, query: str, *, top_k: int) -> list[tuple[MemoryRecord, float]]:
        if top_k <= 0 or not query.strip():
            return []
        vectors = await self._embed([query])
        literal = _vec_literal(vectors[0])
        return await self._run(self._search_sync, literal, top_k)

    async def delete(self, memory_ids: Sequence[str]) -> int:
        if not memory_ids:
            return 0
        return await self._run(self._delete_sync, list(memory_ids))

    async def all_records(self) -> list[MemoryRecord]:
        return await self._run(self._select_all_sync)

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    # -- 同步部分（线程池里跑） -------------------------------------------- #

    def _connect_and_init(self) -> None:
        import psycopg

        self._conn = psycopg.connect(self._dsn, autocommit=False)
        self._conn.execute(_SCHEMA_SQL.format(table=self._table, dimension=self._dimension))
        self._conn.commit()

    def _upsert_sync(self, rows: list[tuple]) -> int:
        sql = _UPSERT_SQL.format(table=self._table)
        # 单事务：新记录与顶替记录一起提交或一起回滚（不留半条）。
        try:
            for row in rows:
                self._conn.execute(sql, row)
            self._conn.commit()
        except Exception:
            self._conn.rollback()
            raise
        return len(rows)

    def _search_sync(self, literal: str, top_k: int) -> list[tuple[MemoryRecord, float]]:
        sql = _SEARCH_SQL.format(table=self._table)
        cursor = self._conn.execute(sql, [literal, literal, top_k])
        return [(self._to_record(row), float(row[10])) for row in cursor.fetchall()]

    def _delete_sync(self, ids: list[str]) -> int:
        cursor = self._conn.execute(_DELETE_SQL.format(table=self._table), [ids])
        self._conn.commit()
        return cursor.rowcount

    def _select_all_sync(self) -> list[MemoryRecord]:
        cursor = self._conn.execute(_SELECT_ALL_SQL.format(table=self._table))
        return [self._to_record(row) for row in cursor.fetchall()]

    @staticmethod
    def _to_record(row: Any) -> MemoryRecord:
        values = dict(zip(_COLUMNS, row[:10], strict=False))
        return MemoryRecord(**values)

    async def _embed(self, texts: list[str]) -> list[list[float]]:
        loop = asyncio.get_running_loop()
        results = await loop.run_in_executor(self._executor, self._embedder.embed_documents, texts)
        return [r.vector for r in results]

    async def _run(self, func: Any, *args: Any) -> Any:
        import functools

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, functools.partial(func, *args))


def make_target_summarizer(gateway: LLMGateway, *, max_tokens: int = 600) -> Any:
    """cheap 档结构化摘要器。输出 StructuredSummary 四段，失败退回旧摘要。"""

    async def summarize(
        previous: StructuredSummary | None, events: Sequence[Any]
    ) -> StructuredSummary:
        lines = [f"[{event.seq}] {event.role}: {event.payload[:800]}" for event in events]
        prompt = (
            "把下面的交互历史压缩成结构化 JSON，只输出 JSON，不要其他文字。\n"
            '格式：{"decisions":[{"content":"...","source_refs":[1]}],'
            '"verified_observations":[{"content":"...","source_refs":[2]}],'
            '"failed_attempts":[{"content":"...","source_refs":[3]}],'
            '"unresolved":["..."]}\n'
            "source_refs 只能取下面事件方括号里的序号。\n"
        )
        if previous is not None:
            prompt += f"已有摘要：{json.dumps(previous.to_dict(), ensure_ascii=False)}\n"
        prompt += "\n交互历史：\n" + "\n".join(lines)

        call = ChatCall(
            messages=[Message(role=MessageRole.USER, content=prompt)],
            task="chat",
            model=gateway.catalog.routes["cheap"].primary,
            opts={"max_tokens": max_tokens, "temperature": 0.2, "thinking": False},
        )
        try:
            outcome = await gateway.chat(call)
            raw = outcome.response.text or ""
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                return StructuredSummary.from_dict(json.loads(match.group(0)))
        except Exception:  # noqa: BLE001 - 摘要失败保留旧视图
            logger.warning("target summarizer 失败，保留旧摘要", exc_info=True)
        return previous or StructuredSummary()

    return summarize


def _epoch_of(iso: str) -> float:
    if not iso:
        return 0.0
    try:
        return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return 0.0


def _to_memory_item(result: MemoryResult) -> MemoryItem:
    """目标态检索结果 → 生产链路的 MemoryItem 契约。"""
    return MemoryItem(
        key=result.predicate or result.subject or result.memory_id,
        value=result.content,
        confidence=max(0.0, min(1.0, result.score)),
        source_session=result.observed_at or "",
        trust=("user" if result.evidence_type is EvidenceType.USER_STATEMENT else "external"),
        created_at=_epoch_of(result.observed_at),
    )


@dataclass
class MemoryRuntime:
    """生产记忆门面：内部是新 TargetMemoryRuntime，对外保持旧门面签名。

    旧门面签名是 `answer.py` / `runtime.py` / 测试假对象共同依赖的契约；
    直接换成 TargetMemoryRuntime 的 `recall(scope=...)` / `prepare_messages(...)`
    会让这三处同时失配。这里做一层薄适配，门面背后已经是六表 + 事件日志 +
    双游标的目标态实现——生产跑的是新系统，不是精简版。
    """

    target: TargetMemoryRuntime
    gateway: LLMGateway
    settings: Settings
    extractor: MemoryExtractor
    scope: MemoryScope
    _source_seq: int = 0

    @property
    def long_term(self) -> MemoryRuntime:
        """兼容旧穿透点（/v1/memory 与 _brand_profile 已改用门面方法）。"""
        return self

    async def recall(self, query: str, *, k: int | None = None) -> list[MemoryItem]:
        try:
            results = await self.target.recall(
                query,
                scope=self.scope,
                k=k or self.settings.memory_recall_k,
            )
            return [_to_memory_item(result) for result in results]
        except Exception:  # noqa: BLE001
            logger.warning("memory.recall 失败，本次回答不带记忆注入", exc_info=True)
            return []

    async def recall_for_query(self, question: str) -> list[MemoryItem]:
        """长期记忆召回：按当前 scope 取当前有效版本，失败不挡回答。"""
        return await self.recall(question)

    async def session_view(self, session_id: str) -> list[Message]:
        """短期记忆视图：[任务状态] + [结构化摘要] + 摘要之后的完整交互。"""
        try:
            material = await self.target.context_material(self._task_key(session_id))
            return build_messages_from_material(material)
        except Exception:  # noqa: BLE001
            logger.warning("memory.session_view 失败，退回空历史", exc_info=True)
            return []

    async def record_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        request_id: str | None = None,
    ) -> None:
        """回答落地：追加事件 → 最终回答 → 显式指令才提取长期候选。"""
        del request_id  # 目标态事件用 event_id 幂等，不依赖 request_id
        task_key = self._task_key(session_id)
        try:
            await self.target.save_user_turn(
                task_key, Message(role=MessageRole.USER, content=question)
            )
            await self.target.on_final_answer(
                task_key, Message(role=MessageRole.ASSISTANT, content=answer)
            )
        except Exception:  # noqa: BLE001
            logger.warning("memory.record_turn: 事件写入失败", exc_info=True)
            return

        if not self.should_extract(question):
            return
        try:
            await self.extract_and_write(
                [
                    Message(role=MessageRole.USER, content=question),
                    Message(role=MessageRole.ASSISTANT, content=answer),
                ],
                source_session=session_id,
            )
        except Exception:  # noqa: BLE001
            logger.warning("memory.record_turn: 提取失败", exc_info=True)

    def should_extract(self, question: str) -> bool:
        return is_explicit_instruction(question)

    async def extract_and_write(
        self, messages: list[Message], *, source_session: str
    ) -> WriteOutcome | None:
        """提取 → 登记来源 → 目标态候选管线（候选→校验→生效）。"""
        result = await self.extractor.extract(messages, source_session=source_session)
        if not result.candidates:
            return None

        self._source_seq += 1
        source_id = f"src_{source_session[:24]}_{self._source_seq}_{int(time.time())}"
        await self.target.add_source(
            Source(
                id=source_id,
                kind="message",
                scope=self.scope,
                created_at=utc_now().isoformat(),
                excerpt=(
                    messages[0].content[:200]
                    if messages and isinstance(messages[0].content, str)
                    else ""
                ),
            )
        )
        candidates = tuple(
            Candidate(
                kind=MemoryKind.SEMANTIC,
                subject=item.key,
                predicate=item.key,
                content=item.value,
                evidence_type=(
                    EvidenceType.USER_STATEMENT
                    if item.trust == "user"
                    else EvidenceType.DOCUMENT_CLAIM
                ),
                evidence_refs=(source_id,),
                scope=self.scope,
                confirmed_by_user=item.confirmed_by_user,
            )
            for item in result.candidates
        )
        outcomes = await self.target.propose(source_id, candidates)
        return WriteOutcome(
            written=sum(1 for outcome in outcomes if outcome.status.value == "active")
        )

    async def forget_key(self, key: str) -> int:
        """运维删除：按 predicate/subject 定位并撤回。"""
        identities = await self.target.list_memories(scope=self.scope)
        targets = [
            identity
            for identity in identities
            if identity.predicate == key or identity.subject == key
        ]
        for identity in targets:
            await self.target.forget(identity.memory_id, mode="hard")
        return len(targets)

    def _task_key(self, session_id: str) -> tuple[str, str, str]:
        return (self.scope.tenant_id, "session", session_id)

    def close(self) -> None:
        self.target.close()


def build_memory_runtime(
    settings: Settings,
    gateway: LLMGateway,
    *,
    embedder: Any,
    session_store: Any = None,
) -> MemoryRuntime:
    """装配生产记忆运行时——直接使用目标态 TargetMemoryRuntime。

    `session_store` 为旧签名保留（新短期四存储走 PG 表），传入不会被使用，
    W7 的装配调用点因此无需改签名。
    """
    del session_store
    if embedder is None:
        raise ValueError("目标态记忆需要 embedder（dense 检索链路的 bge-m3）")
    dsn_value = settings.pgvector_dsn
    if dsn_value is None:
        raise ValueError("目标态记忆需要 PGVECTOR_DSN")

    target = build_pg_target_runtime(
        dsn_value.get_secret_value(),
        gateway=gateway,
        embedder=embedder,
        summarizer=make_target_summarizer(gateway),
        tenant_id="default",
    )
    logger.info("target memory ready: pg six tables + short-term stores")
    return MemoryRuntime(
        target=target,
        gateway=gateway,
        settings=settings,
        extractor=MemoryExtractor(gateway, spec=GROWTH_EXTRACT_SPEC),
        scope=MemoryScope(tenant_id="default"),
    )
