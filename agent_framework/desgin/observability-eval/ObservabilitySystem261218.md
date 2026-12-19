结合当前 agent_framework 的 Runtime、Planner、Checkpoint、LLM Gateway、Trace 和评测代码，完成了一份详细设计，并配套了可执行的数据模型。

设计产物

| 文件                                         | 内容 |
|--------------------------------------------|---|
| [统一数据模型与接入设计](./run-observability/统一数据模型与接入设计.md)        | 完整架构、数据模型、生命周期、代码接入点、存储与验收方案 |
| [schema.sql](./run-observability/schema.sql) | 8 张核心数据表、2 个查询视图、主外键与唯一性约束 |
| [verify.py](./run-observability/verify.py) | 可独立运行的数据模型验证程序 |


下面讲一下核心设计，以及为什么针对你目前的框架做这些选择。


### 一、重新定义现有框架中的几个核心对象
当前的框架已经有了三套不同视角的执行记录。

| 现有对象 | 所在位置 | 实际职责 |
|---|---|---|
| `Run` | `runtime/model.py` | 状态机、断点恢复、执行控制 |
| `RunTrace` | `planner/base.py` | Planner 执行记录、预算、轨迹评测 |
| `Span` | `tracing.py` | 链路追踪、性能分析、外部导出 |
| `AgentEvent` | `runtime/checkpoint.py` | SSE、执行事件、状态投影 |
| `AllocatedContext` | `context/schema.py` | 上下文预算分配结果 |
| `AssetSnapshot` | `runtime/assets.py` | 代码、模型、Prompt 等资产版本 |

这些对象都有继续保留的价值。 但是要让它们通过统一的身份体系关联起来，并引入一套独立的观测数据模型。

```mermaid
flowchart TB
    A[AgentRuntime.run]

    A --> B[Runtime 控制模型]
    A --> C[Observability 观测模型]
    A --> D[Tracing 链路模型]

    B --> B1[Run]
    B1 --> B2[Step]
    B2 --> B3[Attempt]
    B1 --> B4[Event]
    B4 --> B5[Checkpoint]

    C --> C1[Execution]
    C1 --> C2[Trajectory]
    C2 --> C3[Decision Node]
    C3 --> C4[Action]
    C3 --> C5[ModelCall]
    C5 --> C6[ContextSnapshot]
    C5 --> C7[ModelAttempt]

    D --> D1[Trace]
    D1 --> D2[Span]
    D2 --> D3[SpanEvent]

    B1 -. run_id .-> C1
    C1 -. trace_id .-> D1
    C3 -. node_id .-> D2
    C7 -. span_id .-> D2
```

三套模型分别解决不同的问题。
- Runtime 模型决定任务接下来能做什么。
- Observability 模型记录任务实际上经历了什么。
- Trace 模型描述这些操作之间的调用关系和耗时。
它们共享身份和事实来源，各自维护自己的数据生命周期。

### 二、Run 数据模型设计 

#### 2.1 复用现有 Run，引入 Execution

你当前的 Run 已经具备比较完整的状态机。

```python
@dataclass
class Run:
    run_id: str
    state: RunState
    steps: list[Step]
    events: list[Event]
    created_at: datetime
    goal: str
```

这个模型应该保留。

但我会在它下面增加一层 Execution（执行实例）。

原因是框架已经支持：
- Checkpoint
- Resume
- SSE
- 人工审批
- 取消
- 工具执行跳过
- 后台执行
一次逻辑任务可能对应多次实际运行。

```text
Run: run_001
│
├── Execution: exec_001
│   ├── Request: req_001
│   ├── Trace: trace_001
│   ├── Step 1  ✓
│   ├── Step 2  ✓
│   └── Step 3  等待审批
│
│       ……等待人工审批……
│
└── Execution: exec_002
    ├── Request: req_002
    ├── Trace: trace_002
    ├── Step 1  replayed
    ├── Step 2  replayed
    ├── Step 3  ✓
    └── Step 4  ✓
```

如果只使用 run_id，就很难准确区分第一次执行和恢复执行分别产生了哪些成本、模型请求和工具调用。

#### 2.2 统一身份体系

| ID | 表达的实体 | 生命周期 |
|---|---|---|
| `session_id` | 用户会话 | 多轮交互 |
| `run_id` | 逻辑任务 | 跨续跑 |
| `execution_id` | 一次实际执行 | 一次 Runtime 调用 |
| `trace_id` | 分布式链路 | 一段关联调用 |
| `node_id` | 一次决策 | 一次规划或决策 |
| `action_id` | 一次动作 | 一次工具选择与处理 |
| `call_id` | 一次逻辑模型请求 | 包含重试与降级 |
| `snapshot_id` | 一份输入快照 | 一次逻辑模型请求对应的输入 |
| `span_id` | 一次具体操作 | 一段有耗时的操作 |

这里还增加了内部 run_key，用于处理不同租户或用户提交相同 run_id 的情况。

#### 2.3 Execution 模型

核心字段可以表达成下面的形式。

```python
@dataclass
class Execution:
    execution_id: str
    run_key: str
    ordinal: int

    mode: str  # new / resume

    request_id: str
    trace_id: str
    span_id: str

    planner: str
    asset_digest: str | None

    started_at: datetime
    ended_at: datetime | None

    disposition: str
    result_status: str | None
    stop_reason: str | None

    checkpoint_state: str | None
    checkpoint_seq: int | None

    error_code: str | None

    coverage: str
```
保留了多个独立状态字段。

例如：

```json
{
  "execution_id": "exec_002",
  "disposition": "returned",
  "result_status": "partial",
  "stop_reason": "max_tokens",
  "coverage": "complete"
}
```
它表达的是：
- Runtime 正常返回。
- 用户任务部分完成。
- Agent 因 Token 预算耗尽终止。
- 本次观测数据采集完整。
这四件事情完全可以同时成立。

### 三、Trajectory 数据模型设计

#### 3.1 为什么不直接扩展现有 StepRecord

目前的 [StepRecord (line 253)](/agent_framework/planner/base.py#L253) 主要描述一次工具执行。

```python
class StepRecord:
    index: int
    step_id: str
    tool: str
    args_digest: str
    status: str
    code: str
    tokens: int
    replayed: bool
    observation: str
```

它适合做工具轨迹评测，但无法完整表达以下行为：
- 生成初始计划。
- 重规划。
- 模型直接给出最终答案。
- 没有调用工具的决策。
- 一次决策产生多次模型请求。
- 一次模型请求发生多次重试。
- 多个工具并行执行。
- 等待审批但尚未执行的动作。
因此，完整的 Trajectory 需要比 StepRecord 高一个抽象层级。

### 3.2 使用 Node、Action、ModelCall 三层结构

```mermaid
flowchart TD
    A[Execution]

    A --> B[Node 1: Propose Plan]
    A --> C[Node 2: Next Action]
    A --> D[Node 3: Replan]
    A --> E[Node 4: Compose]

    B --> B1[ModelCall]
    C --> C1[ModelCall]
    C --> C2[Action]
    D --> D1[ModelCall]
    E --> E1[ModelCall]

    C1 --> F[ContextSnapshot]
    C1 --> G[ModelAttempt 1: Timeout]
    C1 --> H[ModelAttempt 2: Success]

    C2 --> I[Tool Execution]
```
##### Node：决策节点
```python
@dataclass
class TrajectoryNode:
    execution_id: str
    node_id: str
    position: int

    phase: str

    plan_revision: int | None
    plan_step_id: str | None

    turn: int | None
    batch_id: str | None

    decision: str | None
    plan_digest: str | None

    span_id: str | None
    error_code: str | None

    started_at: datetime
    ended_at: datetime | None
```
这里有一个和当前项目高度契合的设计。 PlannerBase 已经有四个统一方法。

| 现有方法 | 对应 Node.phase |
|---|---|
| `_propose()` | `propose_plan` |
| `_ask_next()` | `next_action` |
| `_replan()` | `replan` |
| `_compose()` | `compose` |

直接利用这四个边界，就可以覆盖主要的 Planner 决策过程。

##### Action：动作节点

```python
@dataclass
class Action:
    execution_id: str
    action_id: str
    node_id: str

    tool: str
    args_tag: str

    status: str
    code: str | None

    checkpoint_step_id: str | None
    checkpoint_attempt: int | None

    observation_tag: str | None

    span_id: str | None
```

Action 需要表达完整的动作生命周期。
```mermaid
stateDiagram-v2
    [*] --> Selected

    Selected --> Replayed
    Selected --> WaitingApproval
    Selected --> Running
    Selected --> Skipped

    Running --> OK
    Running --> Error
    Running --> Denied
    Running --> Interrupted

    Replayed --> [*]
    WaitingApproval --> [*]
    Skipped --> [*]
    OK --> [*]
    Error --> [*]
    Denied --> [*]
    Interrupted --> [*]
```
这一层可以准确地区分：
- 模型选择了一个工具。
- 工具需要审批。
- 工具被续跑机制跳过。
- 工具真正进入了执行器。
- 工具执行失败。
- 工具执行结果未知。
这些状态对统计工具选择准确率、实际调用量和自主恢复能力都很重要。

### 四、ContextSnapshot 数据模型设计
这一部分会直接决定 Agent 的调试能力。

#### 4.1 快照应该在哪里采集

在 [LLMReasoner._ask() (line 397)](agent_framework/planner/reasoners.py#L397)。 当前默认执行路径大致是：

```text
AgentRuntime
    ↓
加载 Session History
    ↓
拼接 effective_task
    ↓
Planner 构建 AgentState
    ↓
LLMReasoner 拼接 System + User Message
    ↓
ChatCall
    ↓
LLMGateway
    ↓
Provider Adapter
```

虽然已经有独立的 ContextBuilder 和 AllocatedContext，但当前默认 Planner 的模型调用路径直接拼接了消息。

因此，只在 ContextBuilder 埋点会遗漏默认 Agent 的实际输入。

采用两处采集、一次合并的方案。

```mermaid
flowchart LR
    A[Session History] --> D[Context Sources]
    B[Tool Observations] --> D
    C[Prompt / Memory] --> D

    D --> E[LLMReasoner]
    E --> F[ChatCall]

    D -. 来源清单 .-> H[Snapshot Builder]
    F -. 最终消息 .-> H

    H --> I[ContextSnapshot]

    F --> G[LLMGateway]
```

- 在上下文构建阶段记录信息来源。
- 在 Gateway 入口记录最终提交的逻辑请求。
- 使用两者生成不可变快照。

#### 4.2 ContextSnapshot 模型

```python
@dataclass(frozen=True)
class ContextSnapshot:
    execution_id: str
    snapshot_id: str
    call_id: str

    captured_at: datetime

    input_tag: str
    key_version: str

    provenance: str

    prompt_ref: str | None
    tools_tag: str | None

    estimated_tokens: int | None

    manifest: ContextManifest

    artifact_ref: str | None
```
其中最重要的是 manifest。

它描述上下文由哪些东西组成。

```json
{
  "version": 1,
  "boundary": "gateway_input",
  "parts": [
    {
      "role": "system",
      "kind": "system",
      "tag": "prompt_v3"
    },
    {
      "role": "user",
      "kind": "history",
      "tag": "history_01"
    },
    {
      "role": "user",
      "kind": "task",
      "tag": "task_01"
    },
    {
      "role": "user",
      "kind": "observation",
      "action_id": "action_03",
      "representation": "summary"
    }
  ],
  "exclusions": [],
  "truncated": false,
  "compressed": false
}
```

#### 4.3 三种上下文采集精度

考虑到现在不同执行路径的成熟程度，设计了三个采集等级。

| 等级 | 采集能力 | 适用范围 |
|---|---|---|
| `messages` | 最终消息、角色、长度、指纹 | 所有 Gateway 调用 |
| `segments` | 历史、任务、工具观察、工具说明等组成部分 | 当前 LLMReasoner |
| `allocated` | 候选信息、预算、选中内容、排除原因 | 使用 ContextBuilder 的调用 |

这样可以逐渐提升采集精度，也能避免错误地推断某些信息是否进入了上下文。

#### 4.4 当前框架中一个很典型的调试案例
当前 StepRunner 命中续跑跳过逻辑时，会返回类似下面的记录。

```python
StepRecord(
    ...,
    replayed=True,
    observation="[checkpoint] 已完成步，续跑跳过",
)
```
假设第一次已经搜索到了正确资料，第二次恢复执行时跳过搜索工具。

模型在第二次执行中可能只看到：

```text
[checkpoint] 已完成步，续跑跳过
```
它未必能看到第一次搜索的具体结果。

有了 ContextSnapshot，就可以清晰地区分：

| 信息 | 第一次执行 | 恢复执行 |
|---|---|---|
| 搜索工具 | 执行成功 | 跳过 |
| 工具结果 | 实际搜索摘要 | 占位符 |
| 模型输入 | 包含证据 | 需要检查是否恢复证据 |
| 工具成本 | 实际产生 | 无重复执行成本 |

这就是 ContextSnapshot 的实际价值。它能帮助你定位断点恢复过程中发生的信息丢失。

### 五、如何接入现有 Runtime

增加一个独立的 telemetry 包，保留目前的 observability.py 和 tracing.py，减少导入路径调整。

```text
agent_framework/
│
├── runtime/
│   ├── model.py
│   ├── checkpoint.py
│   ├── resume.py
│   └── timeline.py
│
├── telemetry/                 # 新增
│   ├── contracts.py           # 数据模型与协议
│   ├── scope.py               # 执行上下文传播
│   ├── recorder.py            # 统一采集
│   ├── projections.py         # 事件投影
│   └── store.py               # 存储接口
│
├── observability.py           # 保留
├── tracing.py                 # 保留并扩展
├── semantics.py               # 扩展语义
│
└── exporters/
    ├── pipeline.py
    └── langfuse.py
```
#### 5.1 使用统一的 Recorder

```python
class Recorder(Protocol):

    def emit(
        self,
        scope: Scope,
        kind: str,
        fields: SafeFields,
    ) -> None:
        ...

    def snapshot(
        self,
        scope: Scope,
        manifest: SnapshotManifest,
    ) -> None:
        ...

    def close(
        self,
        scope: Scope,
        outcome: ExecutionEnd,
    ) -> None:
        ...
```

通过现有的 build_runtime_stack() 统一装配。

每次 Runtime 执行创建独立的 Recorder 和 Scope。

```python
@dataclass(frozen=True)
class Scope:
    run_key: str
    execution_id: str

    node_id: str | None = None
    action_id: str | None = None
    call_id: str | None = None
```

沿用当前已有的 ContextVar 传播方式。

#### 5.2 具体埋点位置

整个接入工作最直接的实施清单。

| 文件 | 接入位置 | 产生的数据 |
|---|---|---|
| `server/composition.py` | `build_runtime_stack` | Recorder 装配 |
| `server/agent_runtime.py` | `AgentRuntime.run` | Execution |
| `runtime/checkpoint.py` | `RunProjector` | Checkpoint 关联 |
| `planner/base.py` | `_propose` | 计划节点 |
| `planner/base.py` | `_ask_next` | 决策节点 |
| `planner/base.py` | `_replan` | 重规划节点 |
| `planner/base.py` | `_compose` | 汇总节点 |
| `planner/base.py` | `run_structured` | Action |
| `planner/reasoners.py` | `_ask` | Context 来源 |
| `llm/client.py` | `chat` | ModelCall、Snapshot |
| `llm/client.py` | `_chat_impl` | ModelAttempt |
| `llm/client.py` | `stream` | 流式调用、首 Token、尝试 |
| `tracing.py` | `span` | 自动关联身份 |
| `exporters/pipeline.py` | `_keep`、`_aggregate` | 采样与聚合 |

### 六、如何接入现有 Trace 系统

保留现在的 Span 语义体系，并在 semantics.py 中新增这些属性。

```python
A_RUN_KEY = "agent.run_key"

A_EXECUTION_ID = "agent.execution_id"

A_NODE_ID = "agent.node_id"

A_ACTION_ID = "agent.action_id"

A_DECISION_SPAN_ID = "agent.decision_span_id"

A_CALL_ID = "gen_ai.call_id"

A_SNAPSHOT_ID = "context.snapshot_id"

A_RESULT_STATUS = "agent.result_status"

A_STOP_REASON = "agent.stop_reason"
```
最终可以形成这样的 Trace。

```text
agent.run
│ execution_id = exec_001
│ run_key = rk_001
│
├── planner.plan
│   │ node_id = n1
│   └── gen_ai.chat
│       ├── call_id = c1
│       └── snapshot_id = s1
│
├── agent.step.1
│   │ node_id = n2
│   ├── gen_ai.chat            Timeout
│   │   ├── call_id = c2
│   │   └── snapshot_id = s2
│   └── gen_ai.chat            Success
│       ├── call_id = c2
│       └── snapshot_id = s2
│
├── agent.action
│   │ node_id = n2
│   │ action_id = a1
│   └── tool.execute.search
│
└── planner.compose
    │ node_id = n3
    └── gen_ai.chat
        ├── call_id = c3
        └── snapshot_id = s3
```
注意这里两次 gen_ai.chat 共享一个 call_id 和 snapshot_id。

这是因为 Gateway 已经将 Span 粒度放到了每一次实际模型尝试。

这样的设计可以同时得到：
- 逻辑模型调用次数。
- 真实模型请求次数。
- 模型重试次数。
- 模型降级次数。
- 实际消耗成本。
- 每次决策对应的上下文。

### 七、当前 Trace 系统中建议优先处理的四个问题

7.1 PlanExecute 的 Span 提前结束
在 [plan_execute.py (line 112)](/agent_framework/planner/plan_execute.py#L112) 中，目前的执行逻辑可以简化为：

```python
async with span(...) as step_span:
    decision = await self._ask_next(...)
    decided.append((step, decision, step_span))

# 此时 Span 已经结束

records = await self._run_batch(jobs)

step_span.attributes["tool.status"] = record.status
```

而 tracing.span() 在退出上下文时已经调用了 exporter。

因此，部分 exporter 可能无法接收到后续写入的工具状态。

建议将决策和动作分成两个 Span，通过 node_id 关联，避免修改已经结束的 Span。

#### 7.2 HTTP 状态可能覆盖 Agent 状态

当前 AgentRuntime.run() 和 RequestIDMiddleware 都会写入根 Span 的 finish_reason。

```text
AgentRuntime
    finish_reason = max_steps

Middleware
    HTTP 200
    finish_reason = completed
```

明确字段的所有权。

| 字段 | 唯一负责组件 |
|---|---|
| `http.response.status_code` | Middleware |
| `agent.result_status` | AgentRuntime |
| `agent.stop_reason` | Planner / AgentRuntime |
| `span.status` | Tracing |
| `task.outcome` | Evaluator |

#### 7.3 并行工具不能依赖共享的当前 Step

现在已经支持并行工具执行。
```python
await asyncio.gather(*jobs)
```
这意味着多个工具同时运行时，需要分别绑定自己的：
- node_id
- action_id
- checkpoint_id
- decision_span_id
应当在实际执行的子协程内部绑定和复位上下文，提前确定逻辑序号。

这样即使 B 工具先于 A 工具完成，仍然可以正确还原原始决策顺序。

#### 7.4 成本存在多个统计口径

目前 RunTrace、RequestLog、Span、TracePipeline 都涉及 Token 或成本统计。

| 数据 | 用途 |
|---|---|
| `RunTrace.tokens` | Planner 预算控制 |
| `RequestLog` | 请求日志与兼容统计 |
| `ModelAttempt` | 实际模型使用量分析 |
| `Span` | 调用链路展示 |
| `ExecutionUsage` | 去重后的执行汇总 |

如果在多张表中重复累加，会造成成本重复计算。

另外，超时请求没有拿到 usage 时，应当显式记录未知成本。


### 八、数据库设计

配套的 [schema.sql](./run-observability/schema.sql) 已经实现下面的关系模型。

```mermaid
erDiagram
    RUN_INDEX ||--o{ EXECUTION : contains
    EXECUTION ||--o{ OBSERVATION : emits
    EXECUTION ||--o{ NODE : contains
    NODE ||--o{ ACTION : selects
    EXECUTION ||--o{ MODEL_CALL : initiates
    NODE o|--o{ MODEL_CALL : triggers
    MODEL_CALL ||--o| CONTEXT_SNAPSHOT : captures
    MODEL_CALL ||--o{ MODEL_ATTEMPT : attempts
```

| 表 | 职责 |
|---|---|
| `run_index` | 逻辑任务与授权归属 |
| `execution` | 每次实际运行 |
| `observation` | 不可变观测事件 |
| `node` | 规划与决策 |
| `action` | 工具动作 |
| `model_call` | 逻辑模型请求 |
| `model_attempt` | 实际模型尝试 |
| `context_snapshot` | 输入快照 |

另外提供两个视图。
- trajectory 用于按逻辑顺序还原轨迹。
- execution_usage 用于计算模型尝试次数、Token 和已知成本。
这里选择 SQLite 作为可执行参考模型，方便你在当前项目里直接验证。生产存储可以继续通过 Store 协议接入 PostgreSQL 等后端。



