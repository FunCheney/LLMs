"""记忆层（W7）：工作记忆（会话内）+ 长期记忆（跨会话）。

- `working.py`     WorkingMemory：滚动摘要 + tool result 截断（20+ 轮不爆）
- `long_term.py`   LongTermMemory 四阶段 + 写入管线（幂等/冲突/污染校验/原子提交）
- `extract.py`     MemoryExtractor：会话结束时的结构化提取（cheap 档）

W12 D1 把它从本包移到了 `packages/agent_framework/examples/memory_policy_demo.py`：
它是个 sqlite 教学实现，自己的 docstring 就写着"独立于框架，勿在生产引用"，
但放在 `src/` 下会被打进 wheel、被当成框架的一部分。审计脚本对它的判定是
"任何使用域都没有引用"——留着它就是在公共 API 面上摆一个谁都不用的文件。

与知识库（knowledge/）的边界：记忆是"会话中产生、随用户演化的偏好"，
知识库是"外部导入、相对静态的事实"。两者共用 pgvector 底座但**必须**
不同表（namespace 隔离）——判据表见 docs/w7/memory-vs-knowledge-02.md。

本包零 ML 依赖：embedding 与 LLM 提取器都以协议/回调注入，
实现由 apps 层装配（与 knowledge/ 的同一纪律）。
"""

from .compaction import (
    ContextBudgetExceeded,
    before_model_call,
    build_messages_from_material,
    estimate_request_tokens,
)
from .extract import (
    DEFAULT_EXTRACT_SPEC,
    EXTRACT_MAX_ITEMS,
    ExtractionSpec,
    MemoryExtractor,
    is_explicit_instruction,
    parse_extraction,
)
from .long_term import (
    DEFAULT_TTL_S,
    MIN_CONFIDENCE,
    LongTermMemory,
    MemoryItem,
    MemoryRecord,
    MemoryStore,
    WriteAction,
    WriteOutcome,
    dedupe_hash_of,
    normalize_value,
)
from .migrations import (
    LATEST_VERSION,
    MIGRATIONS,
    current_version,
    migrate,
    render_sql,
)

# W7 目标态（docs/w7/design/memory_long-09.md / memory_short-10.md）。旧的精简版公共 API
# 全部保留；新能力走独立类型，避免"升级框架 = 所有调用方一起改"。
from .schema import (
    Checkpoint,
    DerivationStatus,
    Event,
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
    StructuredSummary,
    Summary,
    SummaryEntry,
    TaskState,
    utc_now,
)
from .short_term import (
    InMemoryShortTermStores,
    ShortTermMemory,
    StateConflictError,
)
from .target_runtime import TargetMemoryRuntime, build_in_memory_target_runtime
from .versioned import (
    Candidate,
    InMemoryMemoryStoreV2,
    RetentionPolicy,
    VersionConflictError,
    VersionedMemory,
    evidence_priority,
)
from .working import (
    SUMMARY_MAX_TOKENS,
    CompressAction,
    CompressResult,
    SummarizerUsage,
    WorkingMemory,
    make_gateway_summarizer,
)

__all__ = [
    "DEFAULT_EXTRACT_SPEC",
    "DEFAULT_TTL_S",
    "EXTRACT_MAX_ITEMS",
    "LATEST_VERSION",
    "MIN_CONFIDENCE",
    "MIGRATIONS",
    "SUMMARY_MAX_TOKENS",
    "Candidate",
    "Checkpoint",
    "CompressAction",
    "CompressResult",
    "ContextBudgetExceeded",
    "DerivationStatus",
    "Event",
    "EvidenceType",
    "ExtractionSpec",
    "InMemoryMemoryStoreV2",
    "InMemoryShortTermStores",
    "LongTermMemory",
    "MemoryDerivation",
    "MemoryEvidence",
    "MemoryExtractor",
    "MemoryIdentity",
    "MemoryItem",
    "MemoryKind",
    "MemoryRecord",
    "MemoryResult",
    "MemoryRevision",
    "MemoryScope",
    "MemoryStatus",
    "MemoryStore",
    "OperationType",
    "OutboxEvent",
    "RetentionPolicy",
    "ShortTermMemory",
    "StateConflictError",
    "Source",
    "StructuredSummary",
    "SummarizerUsage",
    "Summary",
    "SummaryEntry",
    "TargetMemoryRuntime",
    "TaskState",
    "VersionConflictError",
    "VersionedMemory",
    "WorkingMemory",
    "WriteAction",
    "WriteOutcome",
    "before_model_call",
    "build_in_memory_target_runtime",
    "build_messages_from_material",
    "current_version",
    "dedupe_hash_of",
    "estimate_request_tokens",
    "evidence_priority",
    "is_explicit_instruction",
    "make_gateway_summarizer",
    "migrate",
    "normalize_value",
    "parse_extraction",
    "render_sql",
    "utc_now",
]
