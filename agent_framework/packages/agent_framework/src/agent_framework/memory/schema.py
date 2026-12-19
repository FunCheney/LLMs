"""记忆系统目标态数据契约（docs/w7/design/memory_long-09.md + memory_short-10.md）。

本模块只定义**契约**（结构、枚举、协议），不含任何存储或业务逻辑。这样
分层的理由是：长期/短期两套实现都要用这些结构，若把定义散进各自模块，
第二个实现必然复制一遍，然后某处漏一个字段——这种漂移在"回主库复核"
时才会暴露，届时已经写了一批带旧形态的记录。

与 `long_term.py` 的关系：那里的 `MemoryItem`/`MemoryRecord` 是**当前精简版**
的存储形态（单表、key 白名单、superseded_by），公共 API 已发布、测试已钉。
本模块的 `AtomicMemory`/`MemoryRevision` 是目标态六表形态。两者并存，由
`versioned.py` 负责把精简形态迁移/映射到目标形态——不直接改旧类型，避免
"升级框架 = 所有调用方一起改"。

三条贯穿两份文档的纪律，落在类型设计上：

1. **历史不删**：revision 是追加的，`status` 表达当前有效性；`superseded`
   只改状态不改内容。审计要能回答"这条结论当时依据什么"。
2. **证据分性质**：`EvidenceType` 把"用户说的 / 工具观察 / 文档陈述 /
   Agent 推断"分开——用户说配置是 MySQL 和配置文件显示 MySQL 不是一回事。
3. **双游标不混用**：短期记忆的 `state_applied_seq`（哪些事件已进入任务状态）
   与 `covered_through_seq`（哪些事件已被摘要覆盖）解决不同问题，字段分开。
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "ContextBudgetExceeded",
    "Checkpoint",
    "DerivationStatus",
    "EvidenceType",
    "Event",
    "MemoryDerivation",
    "MemoryEvidence",
    "MemoryIdentity",
    "MemoryKind",
    "MemoryResult",
    "MemoryRevision",
    "MemoryScope",
    "MemoryStatus",
    "OperationType",
    "OutboxEvent",
    "Source",
    "SourcePolicy",
    "StructuredSummary",
    "SummaryEntry",
    "TaskState",
    "TaskContextMaterial",
    "actor_key",
    "revision_key",
    "scope_key",
    "utc_now",
]


def utc_now() -> datetime:
    """统一时间源。记录里存 ISO-8601 带时区字符串，不做 naive datetime。"""
    return datetime.now(UTC)


def scope_key(scope: MemoryScope) -> str:
    """scope 的稳定字符串形态，用于索引键与日志。"""
    return f"{scope.tenant_id}:{scope.project_id or '-'}"


def revision_key(memory_id: str, revision: int) -> str:
    """`mem_101:2` 这类引用键——派生依赖和 outbox 都用它精确定位版本。"""
    return f"{memory_id}:{revision}"


def actor_key(kind: MemoryKind, subject: str, predicate: str) -> str:
    """同 scope 内唯一确定一条记忆的身份键。

    三类记忆共用 `(kind, subject, predicate)`，但更新策略不同：
    semantic 顶替当前值、episodic 追加、procedural 需验证后发布新版本。
    """
    payload = f"{kind.value}\u0000{subject.strip().lower()}\u0000{predicate.strip().lower()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# 长期记忆契约
# --------------------------------------------------------------------------- #


class MemoryKind(StrEnum):
    """长期记忆三类。文档明确要求"不用同一种覆盖旧文本操作处理三者"。"""

    SEMANTIC = "semantic"  # 事实与偏好：维护当前值
    EPISODIC = "episodic"  # 经历与案例：追加记录
    PROCEDURAL = "procedural"  # 方法与流程：验证后发布新版本


class EvidenceType(StrEnum):
    """证据性质。不能把"用户说"和"工具观察到"压成同一种。"""

    USER_STATEMENT = "user_statement"
    TOOL_OBSERVATION = "tool_observation"
    DOCUMENT_CLAIM = "document_claim"
    INFERENCE = "inference"


class MemoryStatus(StrEnum):
    """revision 的状态机。历史 revision 不物理删，只改状态。"""

    CANDIDATE = "candidate"  # Agent 推断/未经验证，不参与默认召回
    ACTIVE = "active"  # 当前有效版本
    SUPERSEDED = "superseded"  # 被新版本替代，保留审计
    CONFLICT = "conflict"  # 来源矛盾，待复核
    ARCHIVED = "archived"  # 退出默认召回，保留历史
    RETRACTED = "retracted"  # 立即停止使用，并处理派生影响
    STALE = "stale"  # 依赖的底层事实变化，等待重建


class DerivationStatus(StrEnum):
    DERIVED = "derived"
    STALE = "stale"
    REBUILDING = "rebuilding"


class OperationType(StrEnum):
    """outbox 任务类型。索引是可重建的读取结构，任务失败可重放。"""

    INDEX_REFRESH = "index_refresh"
    CACHE_INVALIDATE = "cache_invalidate"
    DERIVATION_REBUILD = "derivation_rebuild"


@dataclass(frozen=True, slots=True)
class MemoryScope:
    """授权范围。跨 scope 复用记忆是最危险的串味，任何读取都要带它。"""

    tenant_id: str
    project_id: str | None = None

    def contains(self, other: MemoryScope) -> bool:
        """本 scope 是否覆盖 other：tenant 相同且 project 为其子范围。"""
        if self.tenant_id != other.tenant_id:
            return False
        return self.project_id is None or self.project_id == other.project_id


@dataclass(frozen=True, slots=True)
class Source:
    """原始来源：消息、工具结果或文档片段。只存引用与摘录，正文可在外部。"""

    id: str
    kind: str  # message / tool_result / document
    scope: MemoryScope
    created_at: str
    excerpt: str = ""
    content_ref: str = ""


@dataclass(frozen=True, slots=True)
class MemoryIdentity:
    """memory_items 表形态：身份与当前版本指针。内容都在 revision 里。"""

    memory_id: str
    scope: MemoryScope
    kind: MemoryKind
    subject: str
    predicate: str
    current_revision: int
    updated_at: str = ""


@dataclass(frozen=True, slots=True)
class MemoryRevision:
    """memory_revisions 表形态：一次版本变更的完整快照。"""

    memory_id: str
    revision: int
    content: str
    status: MemoryStatus
    evidence_type: EvidenceType
    evidence_refs: tuple[str, ...] = ()
    observed_at: str = ""
    valid_from: str | None = None
    review_after: str | None = None
    supersedes: str | None = None
    # 适用条件：字符串键→值。读取时检查，避免把过期条件下的事实喂给模型。
    applicability: dict[str, str] = field(default_factory=dict)
    created_at: str = ""
    # 来源策略判定结果，审计用：为什么这条能直接生效 / 为什么保持候选。
    policy_decision: str = ""

    @property
    def key(self) -> str:
        return revision_key(self.memory_id, self.revision)

    def active_at(self, now: str | None = None) -> bool:
        """当前是否有效。valid_from 未到或 review_after 已过都不算有效。"""
        if self.status is not MemoryStatus.ACTIVE:
            return False
        instant = now or utc_now().isoformat()
        if self.valid_from and self.valid_from > instant:
            return False
        return not (self.review_after and self.review_after <= instant)


@dataclass(frozen=True, slots=True)
class MemoryEvidence:
    """memory_evidence 表形态：revision 与 source 的多对多关联。"""

    revision_ref: str
    source_id: str
    excerpt: str = ""


@dataclass(frozen=True, slots=True)
class MemoryDerivation:
    """memory_derivations：摘要/方法记录了依赖哪些 revision。

    底层事实变化时按依赖标记 stale——没有这张表，"总结更新了没有"就
    永远只能靠猜。
    """

    id: str
    scope: MemoryScope
    kind: MemoryKind
    content: str
    depends_on: tuple[str, ...]
    status: DerivationStatus = DerivationStatus.DERIVED
    version: int = 1
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class OutboxEvent:
    """outbox：版本变化与索引任务在同一事务里写入，后台消费。"""

    operation_id: str
    memory_id: str
    revision: int
    operation: OperationType
    created_at: str
    attempts: int = 0


@dataclass(frozen=True, slots=True)
class MemoryResult:
    """检索器返回给上下文构造器的形态。

    注意最后一句纪律：正文是**背景材料**，被召回不等于获得改规则或授权
    外部操作的权限。context 层负责呈现，不负责提权。
    """

    content: str
    scope: MemoryScope
    memory_id: str
    revision: int
    evidence_type: EvidenceType
    evidence_refs: tuple[str, ...] = ()
    observed_at: str = ""
    applicability: dict[str, str] = field(default_factory=dict)
    score: float = 0.0
    # 身份坐标。产品侧的运维/画像链路按 key 定位记忆（如 brand_tone），
    # 没有这两项就只能拿 memory_id 当 key，老调用方全部失配。
    subject: str = ""
    predicate: str = ""


@runtime_checkable
class SourcePolicy(Protocol):
    """按属性定义来源策略。

    用户本人对语言偏好的表达可直接成立；运行状态必须工具确认。
    返回 True 表示候选可直接生效，False 表示保持 CANDIDATE。
    """

    @property
    def predicate(self) -> str: ...

    def accepts(self, evidence_type: EvidenceType, *, confirmed_by_user: bool) -> bool: ...


# --------------------------------------------------------------------------- #
# 短期记忆契约
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class TaskState:
    """TaskState：当前任务的工作状态（不是历史）。version 用于乐观锁。"""

    goal: str = ""
    constraints: tuple[str, ...] = ()
    completed: tuple[str, ...] = ()
    next_action: str = ""
    open_questions: tuple[str, ...] = ()
    artifacts: tuple[str, ...] = ()
    version: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal": self.goal,
            "constraints": list(self.constraints),
            "completed": list(self.completed),
            "next_action": self.next_action,
            "open_questions": list(self.open_questions),
            "artifacts": list(self.artifacts),
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TaskState:
        return cls(
            goal=str(raw.get("goal", "")),
            constraints=tuple(raw.get("constraints", ())),
            completed=tuple(raw.get("completed", ())),
            next_action=str(raw.get("next_action", "")),
            open_questions=tuple(raw.get("open_questions", ())),
            artifacts=tuple(raw.get("artifacts", ())),
            version=int(raw.get("version", 0)),
        )


@dataclass(frozen=True, slots=True)
class Event:
    """Events：追加式事件日志的一条。

    event_id 用于幂等写入（同一事件重放不能让 seq 翻倍）；interaction_id
    把 assistant 工具调用与 tool 结果绑成一组，压缩时不能拆开。
    """

    seq: int
    event_id: str
    interaction_id: str
    role: str  # user / assistant / tool / system
    payload: str
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True, slots=True)
class SummaryEntry:
    """结构化摘要里带来源引用的条目。"""

    content: str
    source_refs: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class StructuredSummary:
    """按文档要求的结构化摘要，不用"讨论了 X，准备继续"这种笼统文本。
        decisions	已经做出的决策
        verified_observations	已验证的观察结果
        failed_attempts	已经失败的尝试
        unresolved	尚未解决的问题
        source_refs	对应的原始事件序号
    """

    decisions: tuple[SummaryEntry, ...] = ()
    verified_observations: tuple[SummaryEntry, ...] = ()
    failed_attempts: tuple[SummaryEntry, ...] = ()
    unresolved: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "decisions": [
                {"content": e.content, "source_refs": list(e.source_refs)} for e in self.decisions
            ],
            "verified_observations": [
                {"content": e.content, "source_refs": list(e.source_refs)}
                for e in self.verified_observations
            ],
            "failed_attempts": [
                {"content": e.content, "source_refs": list(e.source_refs)}
                for e in self.failed_attempts
            ],
            "unresolved": list(self.unresolved),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StructuredSummary:
        def entries(key: str) -> tuple[SummaryEntry, ...]:
            return tuple(
                SummaryEntry(
                    content=str(item.get("content", "")),
                    source_refs=tuple(int(x) for x in item.get("source_refs", ())),
                )
                for item in (raw.get(key) or ())
                if isinstance(item, dict)
            )

        return cls(
            decisions=entries("decisions"),
            verified_observations=entries("verified_observations"),
            failed_attempts=entries("failed_attempts"),
            unresolved=tuple(str(x) for x in (raw.get("unresolved") or ())),
        )


@dataclass(frozen=True, slots=True)
class Summary:
    """历史压缩视图。covered_through_seq 与 state_applied_seq 是两个不同游标。"""

    body: StructuredSummary
    covered_through_seq: int
    source_refs: tuple[int, ...] = ()
    version: int = 0


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """版本化检查点：恢复执行用，含 state_applied_seq 避免重放全部事件。"""

    tenant_id: str
    user_id: str
    task_id: str
    thread_id: str
    version: int
    state: TaskState
    state_applied_seq: int
    next_node: str = ""
    pending_calls: tuple[str, ...] = ()
    project_id: str | None = None
    created_at: str = ""


@dataclass(frozen=True, slots=True)
class TaskContextMaterial:
    """路径 B 读取结果：在一致快照里读到的三件套。"""

    state: TaskState
    summary: Summary | None
    interactions: tuple[Event, ...]


class ContextBudgetExceeded(RuntimeError):
    """最低必要信息仍超预算。明确报错，不悄悄删当前用户要求。"""

    def __init__(self, used: int, budget: int) -> None:
        super().__init__(f"上下文预算超限：used={used} > budget={budget}")
        self.used = used
        self.budget = budget
