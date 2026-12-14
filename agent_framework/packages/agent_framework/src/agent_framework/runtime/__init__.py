"""统一执行模型（W11 D3）。

四个对象 + 一张九态状态机 + 时间线 + 断点续跑。设计动机见 `model.py` 的模块文档，
这里只说明**边界**：

- 本包**不执行**任何东西。执行归 `planner/`（单轮）与 `workflow/`（长任务）。
- 本包**不自己实现持久化驱动**。`resume.JsonRunStore` 与 `checkpoint.InMemoryCheckpointStore`
  是给演练与测试的可读落点；生产存储只要实现 `CheckpointStore` 协议即可接入。
- 本包**不新造错误码**。`Attempt.error_code` 用 `agent_framework.error_codes` 那份。
- W17 起多了一条**事件出口**：执行内核发 `AgentEvent`，Checkpoint 投影器落盘、
  SSE 推前端，两者消费的是同一条流（见 `checkpoint.py` 模块文档）。
"""

from .assets import (
    register_prompt_modules,
    registered_prompt_modules,
)
from .checkpoint import (
    AgentEvent,
    AgentEventSink,
    AgentEventType,
    CheckpointStore,
    FanoutSink,
    InMemoryCheckpointStore,
    RunCancelled,
    RunProjector,
    as_event_payload,
    build_checkpoint_store,
    event_of,
    replay_keys,
    step_key,
)
from .hooks import (
    HOOK_POINTS,
    Hook,
    HookContext,
    HookPoint,
    HookRegistry,
    HookReport,
)
from .model import (
    LEGACY_MAPPINGS,
    Attempt,
    Event,
    IllegalTransition,
    Run,
    RunState,
    Step,
    allowed_from_run,
    allowed_from_step,
    is_terminal,
    state_breakdown,
    state_from_legacy,
    stuck_runs,
)
from .resume import (
    JsonRunStore,
    ResumableRunner,
    ResumeReport,
    StepExecutor,
    StepOutcome,
    step_idempotency_key,
)
from .timeline import Line, RunTimeline

__all__ = [
    "LEGACY_MAPPINGS",
    "AgentEvent",
    "AgentEventSink",
    "AgentEventType",
    "Attempt",
    "CheckpointStore",
    "build_checkpoint_store",
    "as_event_payload",
    "Event",
    "FanoutSink",
    "HOOK_POINTS",
    "Hook",
    "HookContext",
    "HookPoint",
    "HookRegistry",
    "HookReport",
    "event_of",
    "IllegalTransition",
    "InMemoryCheckpointStore",
    "JsonRunStore",
    "Line",
    "ResumableRunner",
    "ResumeReport",
    "Run",
    "RunCancelled",
    "RunProjector",
    "RunState",
    "RunTimeline",
    "Step",
    "StepExecutor",
    "StepOutcome",
    "allowed_from_run",
    "allowed_from_step",
    "is_terminal",
    "register_prompt_modules",
    "registered_prompt_modules",
    "replay_keys",
    "state_breakdown",
    "state_from_legacy",
    "stuck_runs",
    "step_idempotency_key",
    "step_key",
]
