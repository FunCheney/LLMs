"""Agent 可观测系统。

六个能力，各有各的产物：

| 能力 | 职责 | 核心产物 |
|---|---|---|
| Tracing | 执行链路追踪 | Span Tree |
| Metrics | 系统运行度量 | 指标序列 |
| Logging | 离散事件与异常诊断 | 结构化日志 |
| Trajectory | Agent 行为轨迹 | Decision & Action |
| Evaluation | 任务质量评估 | Score & Feedback |
| Replay | 状态重建与实验 | Checkpoint & Replay |

后三个是 Agent 框架最值得投入的部分。

模块地图：

```text
observability/
├── context.py       身份与关联 ID 的 ContextVar 传播
├── semantics.py     Span 语义口径的唯一表
├── tracing.py       Span 生命周期与 exporter 协议
├── metrics.py       五层指标与基数控制
├── logging.py       结构化日志与成本口径
├── events.py        不可变观测事件
├── trajectory.py    Node / Action / ModelCall / ModelAttempt
├── snapshots.py     上下文与状态快照
├── contracts.py     Execution 与 Recorder 协议
├── scope.py         执行作用域传播
├── recorder.py      统一采集
├── projections.py   读模型与查询 DTO
├── store.py         存储接口与内存实现
├── sqlite_store.py  SQLite 单写者实现
│
├── instrumentation/ 七个埋点模块
├── processors/      脱敏 / 采样 / 批处理 / 聚合
├── exporters/       后端实现（协议与厂商解耦）
└── detectors/       异常行为检测
```

**唯一入口**：观测能力只从 `agent_framework.observability` 及其子模块导入。
`tracing` / `semantics` / `telemetry` / `exporters` 四个旧路径已删除。
"""

from __future__ import annotations

from .context import (
    bind_checkpoint,
    checkpoint_id_var,
    current_checkpoint_id,
    current_prompt_versions,
    current_request_id,
    current_session_id,
    current_span_id,
    current_tenant_id,
    current_trace_id,
    current_user_id,
    new_request_id,
    new_trace_id,
    register_prompt_versions,
    request_id_var,
    request_scope,
    run_scope,
    session_id_var,
    span_id_var,
    tenant_id_var,
    trace_id_var,
    trace_scope,
    user_id_var,
)
from .contracts import Execution, ExecutionUsage, Recorder
from .events import Observation
from .logging import (
    CostSummary,
    RequestLog,
    compute_cost,
    configure_logging,
    emit,
    emit_candidate_failure,
    get_request_logger,
    mask_secret,
    router_log,
)
from .projections import execution_summary, snapshot_dto, trajectory_dto
from .scope import Scope, current_scope
from .semantics import SpanKind, tool_name
from .snapshots import ContextSnapshot, ManifestPart, SnapshotManifest
from .sqlite_store import SqliteRecorder
from .store import InMemoryRecorder, NoopRecorder
from .tracing import (
    InMemoryExporter,
    NoopExporter,
    Span,
    SpanEvent,
    TraceExporter,
    add_event,
    configure_exporter,
    current_exporter,
    current_span,
    new_span_id,
    span,
)
from .trajectory import Action, ModelAttempt, ModelCall, Node, Trajectory

__all__ = [
    "Action",
    "ContextSnapshot",
    "CostSummary",
    "Execution",
    "ExecutionUsage",
    "InMemoryExporter",
    "InMemoryRecorder",
    "ManifestPart",
    "ModelAttempt",
    "ModelCall",
    "Node",
    "NoopExporter",
    "NoopRecorder",
    "Observation",
    "Recorder",
    "RequestLog",
    "Scope",
    "SnapshotManifest",
    "Span",
    "SpanEvent",
    "SpanKind",
    "SqliteRecorder",
    "TraceExporter",
    "Trajectory",
    "add_event",
    "bind_checkpoint",
    "checkpoint_id_var",
    "compute_cost",
    "configure_exporter",
    "configure_logging",
    "current_checkpoint_id",
    "current_exporter",
    "current_prompt_versions",
    "current_request_id",
    "current_scope",
    "current_session_id",
    "current_span",
    "current_span_id",
    "current_tenant_id",
    "current_trace_id",
    "current_user_id",
    "emit",
    "emit_candidate_failure",
    "execution_summary",
    "get_request_logger",
    "mask_secret",
    "new_request_id",
    "new_span_id",
    "new_trace_id",
    "register_prompt_versions",
    "request_id_var",
    "request_scope",
    "router_log",
    "run_scope",
    "session_id_var",
    "snapshot_dto",
    "span",
    "span_id_var",
    "tenant_id_var",
    "tool_name",
    "trace_id_var",
    "trace_scope",
    "trajectory_dto",
    "user_id_var",
]
