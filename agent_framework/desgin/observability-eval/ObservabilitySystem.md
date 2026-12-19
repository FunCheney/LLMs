# Agent 可观测系统设计

本文是 `agent_framework` 可观测系统的落地设计。前置设计文档
`ObservabilitySystem261215.md`（终态蓝图）与 `ObservabilitySystem261218.md`（接入方案）
保留原文不动；本文描述实际落地的结构，并在末章逐条说明与两份前置文档的差异及原因。

---

## 一、要回答的问题

一个合格的 Agent 可观测系统，必须能回答下面这些问题。

| 维度 | 问题 | 由谁回答 |
|---|---|---|
| 执行链路 | 经过了哪些步骤 | Span Tree |
| 决策过程 | 为什么选了这个工具、为什么重规划 | Trajectory |
| 上下文 | 当时模型看到了哪些信息 | ContextSnapshot |
| 模型调用 | 哪个模型、哪版 Prompt、是否降级 | ModelCall / ModelAttempt |
| 工具调用 | 哪些工具、参数是否正确、返回什么 | Action |
| 记忆系统 | 读写了什么记忆 | memory.read / memory.write |
| 知识检索 | 检索到什么、哪些进了上下文 | retrieval.* |
| 性能 | 耗时在哪一环 | Span latency + 指标 |
| 成本 | 哪个步骤最贵 | ExecutionUsage |
| 质量 | 任务真的完成了吗 | **独立评测**，不由执行日志推断 |
| 安全 | 是否触发权限、审批、敏感信息策略 | guardrail.check / human.approval |
| 回放 | 能否重建当时环境验证修复 | P2，尚未实现 |

---

## 二、六个能力与五个核心对象

六个能力各有产物：

| 能力 | 职责 | 产物 |
|---|---|---|
| Tracing | 执行链路追踪 | Span Tree |
| Metrics | 系统运行度量 | 指标序列 |
| Logging | 离散事件与异常诊断 | 结构化日志 |
| Trajectory | Agent 行为轨迹 | Decision & Action |
| Evaluation | 任务质量评估 | Score & Feedback |
| Replay | 状态重建与实验 | Checkpoint & Replay |

五个核心对象：

```text
Run          一次任务经历了什么
Span         每个操作是如何执行的
Trajectory   Agent 做出了哪些决策和行动
Snapshot     做出决策时拥有怎样的上下文和状态
Evaluation   最终的决策与结果是否正确
```

Trace 是执行视角，Trajectory 是行为视角，Snapshot 是状态视角，
Evaluation 是质量视角，Run 将它们关联起来。

**三套模型各管各的**：

- Runtime 模型（`runtime/model.py`）决定任务接下来能做什么；
- Observability 模型（`observability/`）记录任务实际经历了什么；
- Trace 模型（`observability/tracing.py`）描述操作之间的调用关系与耗时。

它们共享身份与事实来源，各自维护数据生命周期。

---

## 三、目录结构

```text
agent_framework/
│
├── runtime/
├── planner/
├── llm/
├── skills/
├── memory/
├── retrieval/
├── workflow/
├── multi_agent/
│
├── observability/
│   ├── __init__.py         # 统一出口
│   ├── context.py          # 身份与关联 ID 的 ContextVar 传播
│   ├── semantics.py        # Span 语义口径的唯一表
│   ├── tracing.py          # Span 生命周期与 exporter 协议
│   ├── metrics.py          # 五层指标与基数控制
│   ├── logging.py          # 结构化日志与成本口径
│   ├── events.py           # 不可变观测事件
│   ├── trajectory.py       # Node / Action / ModelCall / ModelAttempt
│   ├── snapshots.py        # 上下文与状态快照
│   ├── contracts.py        # Execution 与 Recorder 协议
│   ├── scope.py            # 执行作用域传播
│   ├── recorder.py         # 统一采集
│   ├── projections.py      # 读模型与查询 DTO
│   ├── store.py            # 存储接口与内存实现
│   ├── sqlite_store.py     # SQLite 单写者实现
│   │
│   ├── instrumentation/    # 自动埋点
│   │   ├── agent.py        # agent.run / agent.step.N / agent.action
│   │   ├── llm.py          # gen_ai.chat、attempt、TTFT
│   │   ├── tool.py         # tool.execute.{name}
│   │   ├── memory.py       # memory.read / memory.write
│   │   ├── retrieval.py    # retrieval.rewrite / search / rerank
│   │   ├── context.py      # context.build / context.compress
│   │   └── workflow.py     # workflow.node / guardrail / approval / checkpoint
│   │
│   ├── processors/         # 遥测处理链
│   │   ├── redaction.py    # L0–L3 数据分级脱敏
│   │   ├── sampling.py     # 分级尾部采样
│   │   ├── batching.py     # 有界队列与异步 drain
│   │   └── aggregation.py  # 根节点聚合
│   │
│   ├── exporters/          # 后端实现
│   │   ├── base.py         # 协议与 ExporterHealth
│   │   ├── otlp.py         # OpenTelemetry Collector
│   │   ├── langfuse.py     # LLM 观测主线
│   │   ├── console.py      # 本地排查
│   │   ├── memory.py       # 测试与进程内断言
│   │   └── pipeline.py     # 非阻塞批量 + 尾部采样
│   │
│   └── detectors/          # 异常行为检测
│       ├── base.py         # Finding 与 Detector 协议
│       ├── loop.py         # 连续重复同一工具与参数
│       ├── progress.py     # 无进展
│       ├── retry.py        # 同一错误反复出现
│       ├── context_growth.py
│       ├── tool_misuse.py
│       ├── budget.py
│       ├── goal_drift.py
│       └── redundant_call.py
│
└── (无其他观测模块)
```

### 3.1 唯一入口

观测能力只从 `agent_framework.observability` 及其子模块导入。
重构期间出现过的四个旧路径已全部删除，不留转发层：

| 已删除的旧路径 | 现在的导入 |
|---|---|
| `agent_framework.observability`（原单文件模块） | `agent_framework.observability`（现为包） |
| `agent_framework.tracing` | `agent_framework.observability.tracing` |
| `agent_framework.semantics` | `agent_framework.observability.semantics` |
| `agent_framework.telemetry` | `agent_framework.observability` 及对应子模块 |
| `agent_framework.exporters` | `agent_framework.observability.exporters` |

**为什么不给转发层**：转发层只在"外部消费者存在"时才有价值。
项目未上线，旧路径的引用方只有包内代码与包内测试，全部可就地改写。
留着转发层的实际代价是：`contracts.py` 按职责拆成 `events` / `trajectory` /
`snapshots` / `contracts` 四个模块后，还得再写一个合并重导出层把它们拼回去，
`api_audit` 也因此连续两次误报空壳模块。

**`telemetry.contracts` 的符号去了哪**：拆分后按职责分散在四个模块，
导入时按符号指路，不再有单一入口。

| 符号 | 归属模块 |
|---|---|
| `Execution` / `Recorder` / `ExecutionUsage` | `observability.contracts` |
| `Observation` | `observability.events` |
| `ContextSnapshot` / `ManifestPart` / `SnapshotManifest` | `observability.snapshots` |
| `Action` / `Node` / `Trajectory` / `ModelCall` / `ModelAttempt` | `observability.trajectory` |

---

## 四、架构与数据流

读代码前先建立全景。本章三张图覆盖采集、处理、出口三层，以及一次完整运行的时序。

### 4.1 整体架构：采集、处理、出口三条线

```mermaid
flowchart TB
    subgraph MAIN["主链路（埋点方）"]
        AR["server/agent_runtime.py<br/>execution_scope"]
        PL["planner/base.py<br/>decision_span / action_span"]
        LC["llm/client.py<br/>ModelCallScope / attempt"]
        CK["runtime/checkpoint.py<br/>checkpoint_saved"]
    end

    subgraph COLLECT["采集层 observability/"]
        RC["recorder.py<br/>Recording：事件 → 结构化对象"]
        TR["tracing.py<br/>Span 树 + ContextVar"]
        SC["scope.py<br/>run_key / execution_id / node_id"]
        MT["metrics.py<br/>五层指标"]
        DT["detectors/<br/>只发现不阻断"]
    end

    subgraph PROC["处理层 processors/"]
        RD["redaction.py<br/>L0–L3 脱敏"]
        SP["sampling.py<br/>整棵 trace 尾部采样"]
        AG["aggregation.py<br/>只写根属性"]
        BT["batching.py<br/>有界队列"]
    end

    subgraph OUT["出口层"]
        PP["exporters/pipeline.py<br/>编排 processors"]
        EX["exporters/<br/>langfuse / otlp / console / memory"]
        SS["sqlite_store.py<br/>单写者单事务"]
        PJ["projections.py<br/>trajectory / summary / snapshot"]
        API["server/routes_agent.py<br/>读接口（默认关闭）"]
    end

    AR --> RC
    PL --> RC
    LC --> RC
    CK --> RC
    RC --> TR
    RC --> SC
    RC --> MT
    RC --> DT
    TR -->|"Span"| PP
    RC -->|"Execution 树"| SS
    PP --> RD
    RD --> SP
    SP --> AG
    AG --> BT
    BT --> EX
    SS --> PJ
    PJ --> API
```

**埋点只调 `recorder`，不直接碰存储与导出**。主链路四个模块（`agent_runtime` /
`planner` / `llm.client` / `checkpoint`）全部通过 `recorder` 的 API 采集，从不访问
`sqlite_store` 或 `exporters`。这是"观测挂了不影响业务"的结构保证：
`Recording.close` 里 `sink.record()` 失败只写 `A_RECORDING_FAILED`，不抛给主链路。

`instrumentation/` 七个埋点模块**不在图中**——它们零调用，`memory/` 与 `retrieval/`
主链路的 span 埋点目前是空的。

### 4.2 数据流向：Span 与 Execution 两条路

两条路互不交叉：Span 是进程内的实时信号，走管线；Execution 是结构化事实，走存储。

```mermaid
flowchart TB
    START(["一次 Agent 运行"])

    subgraph SPAN["路 A：Span（进程内，实时）"]
        direction TB
        S1["tracing.span()<br/>建立父子关系，写 ContextVar"]
        S2["recorder 把语义属性<br/>写进当前 Span.attributes"]
        S3["span 结束 → tracing._safe_export()<br/>异常只记日志，不抛给主链路"]
        S4["pipeline.export()<br/>只入队，立即返回，绝不 await 网络"]
        S5["redact_in_place()<br/>脱敏在入队之前"]
        S6["按 group_key 缓冲<br/>等 root span 到达"]
        S7{"TailSampler.decide()<br/>整棵 trace 裁决"}
        S8["aggregate_spans()<br/>只写根属性"]
        S9["_enqueue()<br/>有界队列，满了丢最旧"]
        S10["后台 drain 任务<br/>批量交给 exporter"]
        S11["langfuse / otlp / console / memory"]
        S12["标 sampled=False<br/>不进队列"]
        S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7
        S7 -->|"keep"| S8 --> S9 --> S10 --> S11
        S7 -.->|"drop"| S12
    end

    subgraph EXEC["路 B：Execution（持久化，结构化）"]
        direction TB
        E1["Recording.close() 入口"]
        E2["_diagnose()<br/>detectors 产出 Finding 写进根 Span"]
        E3["补齐未结束的动作<br/>interrupted / skipped"]
        E4["汇总根属性<br/>calls / attempts / 成本多口径"]
        E5["sink.record(execution)<br/>失败只写 A_RECORDING_FAILED"]
        E6["sqlite_store<br/>单写者 + 单事务写整棵树"]
        E7["projections.py<br/>trajectory / summary / snapshot DTO"]
        E8["读接口<br/>授权后返回，未授权 404"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7 --> E8
    end

    START --> S1
    START --> E1
```

两处顺序是硬约束，不能调换：

- **脱敏在入队之前**。脱敏放在导出时只保护了最终写出去的那一份，而内存队列和所有
  exporter 都能拿到正文。
- **采样按整棵 trace 裁决**。按单 span 采样会导出一半节点，Langfuse 里全是孤儿。
  所以必须缓冲到 root span 到达；没有 root 的后台任务靠 `_expire_pending()` 的 TTL 兜底。

### 4.3 一次运行的完整时序

```mermaid
sequenceDiagram
    autonumber
    participant C as HTTP Client
    participant MW as server/middleware.py
    participant AR as server/agent_runtime.py
    participant RC as observability/recorder.py
    participant PL as planner/base.py
    participant LC as llm/client.py
    participant TL as Tool 执行器
    participant PP as exporters/pipeline.py
    participant SS as sqlite_store.py

    C->>MW: POST /agent/run
    MW->>MW: 生成 request_id，写 ContextVar
    MW->>AR: 转发请求
    AR->>RC: execution_scope(run_key, execution_id)
    RC->>RC: 建立 Execution，开根 Span
    AR->>PL: 进入规划循环

    loop 每一轮决策
        PL->>PL: decision_span() 决策
        PL->>RC: event(decision.ended, node)
        PL->>PL: reasoners 声明 segments（ContextVar）
        PL->>LC: 请求模型
        LC->>RC: start_call() — 在熔断器之前
        loop 每次真实上游请求
            LC->>RC: record_attempt(状态 / 成本 / token)
            RC->>RC: 写 metrics，未知成本单独计数
        end
        LC-->>RC: call 结束
        PL->>TL: dispatch（并行时各自绑定 scope）
        TL->>RC: action_span(tool)
        TL-->>RC: action.ended(status)
        PL->>RC: event(checkpoint_saved)
    end

    Note over PL,PP: 每个 span 结束即触发 tracing._safe_export
    PL-->>PP: export(spans) 只入队，立即返回
    PP->>PP: 脱敏 → 按 group_key 缓冲
    PP->>PP: root 到达 → 整棵采样裁决
    PP->>PP: 聚合写根属性 → 有界队列入队
    PP->>PP: 后台 drain 批量交给 exporter

    AR->>RC: close(root, disposition)
    RC->>RC: _diagnose() 跑 detectors
    RC->>RC: 补齐未结束动作 + 汇总根属性
    RC->>SS: sink.record(execution)
    SS->>SS: 单写者 + 单事务写整棵树
```

### 4.4 读代码的三个关键设计点

**1. 逻辑调用与真实尝试必须分开。** `llm/client.py` 的 `ModelCallScope` 在**熔断器
之前**建立 call，每次真实上游请求记一个 attempt，编号跨 fallback 连续。

这样才能数出"调用 1 次、尝试 0 次"（熔断打开）这种状态——合成一个数就看不到重试降级。
成本只汇总去重后的 attempt，未知成本记 `null` 绝不归零。

**2. 决策与动作是两个 Span。** `decision_span` 在模型返回时结束，`action_span` 在工具
执行时开始。合并成一个 span 会让 PlanExecute 的决策耗时被工具耗时掩盖。

**3. 并行工具各自绑定上下文。** `execute_one` 内部 `with dispatch(scope, checkpoint)`，
每个并行工具各自拿到 node_id / action_id，共享同一个 Step。

### 4.5 对照代码的三处易错点

| 时序步骤 | 代码位置 | 容易踩的坑 |
|---|---|---|
| start_call 建在熔断器前 | `llm/client.py` 的 `ModelCallScope` | 挪到 `_chat_impl` 里就丢了熔断场景 |
| segments 经 ContextVar 声明 | `planner/reasoners.py` | 不改 `ChatCall`、不改发往模型的字节 |
| close 先跑检测器 | `observability/recorder.py` 的 `close` | `_diagnose` 必须在补齐未结束动作之前 |

---
## 五、身份体系

不只用一个 `trace_id` 表达所有关系。

| ID | 实体 | 生命周期 |
|---|---|---|
| `tenant_id` | 租户 | 数据隔离 |
| `user_id` | 用户 | 用户归属 |
| `session_id` | 会话 | 多轮交互 |
| `run_id` | 逻辑任务 | 跨续跑 |
| `execution_id` | 一次实际执行 | 一次 Runtime 调用 |
| `trace_id` | 分布式链路 | 一段关联调用 |
| `node_id` | 一次决策 | 一次规划或决策 |
| `action_id` | 一次动作 | 一次工具选择与处理 |
| `call_id` | 一次逻辑模型请求 | 含重试与降级 |
| `snapshot_id` | 一份输入快照 | 一次逻辑请求的输入 |
| `span_id` | 一次具体操作 | 一段有耗时的操作 |
| `checkpoint_id` | 状态版本 | 可恢复的状态 |

另有内部 `run_key`，处理不同租户提交相同 `run_id` 的情况。

### 5.1 Run 与 Execution

```text
Run: run_001
│
├── Execution: exec_001
│   ├── Trace: trace_001
│   ├── Step 1  ✓
│   ├── Step 2  ✓
│   └── Step 3  等待审批
│
│       ……等待人工审批……
│
└── Execution: exec_002
    ├── Trace: trace_002
    ├── Step 1  replayed
    ├── Step 2  replayed
    ├── Step 3  ✓
    └── Step 4  ✓
```

**为什么不能只用 run_id**：只按 run_id 记，就分不清第一次执行和恢复执行
分别产生了哪些成本、模型请求和工具调用。

`execution_id` 每次进入有效执行生成一次。续跑复用 `run_id`，
重新分配 `execution_id`、`ordinal` 与 `trace`。
HTTP 请求、SSE 帧、轮询、审批通知都**不**单独创建 Execution。
内部模型重试也**不**创建 Execution。

---

## 六、Execution：四个状态字段并存

```python
@dataclass(frozen=True, slots=True)
class Execution:
    run_id: str
    run_key: str
    execution_id: str
    ordinal: int
    mode: str                    # new / resume
    disposition: str             # Runtime 外层怎么结束的
    result_status: str | None    # 程序有没有正常执行完
    stop_reason: str | None      # Agent 为什么停止
    coverage: str                # 观测数据采集是否完整
    trajectory: Trajectory
    # ... 其余字段见 contracts.py
```

四个字段回答四个不同问题，**可以同时成立**：

```json
{
  "disposition": "returned",
  "result_status": "partial",
  "stop_reason": "max_tokens",
  "coverage": "complete"
}
```

这表达四件事同时成立：Runtime 正常返回、用户任务部分完成、
Agent 因 Token 预算耗尽终止、本次观测采集完整。

`task_outcome`（任务是否真的完成）**不在 Execution 里**——
它由独立评测产出，缺少验证结论时为 `unknown`，不能由完成状态推断。

### 6.1 字段所有权

| 字段 | 唯一负责组件 |
|---|---|
| `http.response.status_code` | Middleware |
| `agent.result_status` | AgentRuntime |
| `agent.stop_reason` | Planner / AgentRuntime |
| `span.status` | Tracing |
| `task.outcome` | Evaluator |

Middleware 只写 HTTP 状态，**不覆盖**已写入的业务值。
SSE 的 HTTP 200 可能早于业务结果，默认值最后才补。

---

## 七、Trajectory：三层结构

### 7.1 为什么不直接扩展 StepRecord

`StepRecord` 描述一次工具执行，无法表达：

- 生成初始计划；
- 重规划；
- 模型直接给出最终答案；
- 没有调用工具的决策；
- 一次决策产生多次模型请求；
- 一次模型请求发生多次重试；
- 多个工具并行执行；
- 等待审批但尚未执行的动作。

完整的 Trajectory 需要比 `StepRecord` 高一个抽象层级。

### 7.2 Node / Action / ModelCall

```text
Execution
├── Node 1: propose_plan ── ModelCall
├── Node 2: next_action  ── ModelCall ── Action
├── Node 3: replan       ── ModelCall
└── Node 4: compose      ── ModelCall
```

`Node.phase` 直接对应 `PlannerBase` 的四个统一方法：

| 现有方法 | Node.phase |
|---|---|
| `_propose()` | `propose_plan` |
| `_ask_next()` | `next_action` |
| `_replan()` | `replan` |
| `_compose()` | `compose` |

自定义 Planner 若绕过这四个方法，应显式调用同一接口；
未接入则声明缺少决策覆盖，**不能凭工具记录虚构决策**。

### 7.3 Action 的生命周期

```text
         ┌── Replayed
         ├── WaitingApproval
Selected─┼── Running ──┬── OK
         │            ├── Error
         │            ├── Denied
         │            └── Interrupted
         └── Skipped
```

这一层能准确区分：模型选择了一个工具、工具需要审批、工具被续跑跳过、
工具真正进入执行器、工具执行失败、工具执行结果未知。

`executor_called` 与 `replayed` **必须分开**：前者回答"是否真的进了执行器"，
后者回答"是否命中续跑跳过"。合成一个字段就分不清"没调用"和
"调了但用了历史结果"。

### 7.4 ModelCall 与 ModelAttempt

| 层级 | 主键 | 何时产生 |
|---|---|---|
| `ModelCall` | `call_id` | 一次逻辑 chat 或首次迭代 stream |
| `ModelAttempt` | `call_id` + `attempt_no` | 一次 adapter 实际调用 |

**一次逻辑调用 ≠ 一次真实尝试**。重试 3 次、降级换 2 个候选，
会让一次逻辑调用产生多次上游请求。把两者合成一个数，就数不出重试与降级。

- `ModelCall` 在**熔断器之前**建立。熔断打开、缓存命中、路由失败都允许零尝试。
- `ModelAttempt` 每次真实上游调用后记一条，`attempt_no` 在**整条候选链上连续编号**，
  换 alias 也不归零——否则降级链上会出现两个 `attempt_no=1`。
- 两者通过 `call_id` 关联，多个 attempt 共享同一个 `snapshot_id`。

**统计约定**：一个 `next_action` 请求首选模型超时、降级成功、随后执行工具，
产生 1 个 Node、1 份快照、1 个 Call、2 次 Attempt 和 1 个 Action。

### 7.5 顺序约定

计划 A、B 依次决策，工具 B 先完成。轨迹仍按 A、B 排，
完成时间由事件序号表达。

调度前生成 `node_id`、`position`、`batch_id` 和 `action_id`。
**不得**用结束时间、共用的 `StepRunner._seq`、模型返回的 `plan_step_id`
或参数摘要作为轨迹主键。相同工具、相同参数的两次调用必须能分开。

---

## 八、ContextSnapshot

### 8.1 快照声明什么

快照声明的是 **Gateway 接收到的规范化输入**，
不声称复原厂商内部模板——那是我们看不到的东西。

一次逻辑请求至多一份不可变快照，**即使内容相同也保留不同 `snapshot_id`**。
缓存命中依旧存在快照，实际模型尝试为零。
重试与换模型复用快照——它们的输入本来就是同一份。

### 8.2 三级 provenance

`provenance` 是**证据能力**，不是采集精度：

| 级别 | 证据 | 来源 |
|---|---|---|
| `messages` | 角色、顺序、长度、指纹 | 所有 Gateway 调用 |
| `segments` | 历史 / 任务 / 观察 / 工具说明等来源片段 | reasoner 显式声明 |
| `allocated` | 候选、预算、选中与排除原因 | 只有真实使用 ContextBuilder 时 |

**证据不足时降级而不是猜测**。不能从一段拼好的 user 文本反推
"记忆占了多少"——那是编数据。

### 8.3 representation 的价值

`ManifestPart.representation` 区分"模型看到的是真实结果"还是
"续跑跳过的占位符"。这是排查断点恢复信息丢失唯一能落地的证据。

典型案例：第一次执行搜索成功，第二次恢复执行跳过搜索工具，
模型只看到 `[checkpoint] 已完成步，续跑跳过`。
有了快照就能区分：

| 信息 | 第一次执行 | 恢复执行 |
|---|---|---|
| 搜索工具 | 执行成功 | 跳过 |
| 工具结果 | 实际搜索摘要 | 占位符 |
| 模型输入 | 包含证据 | 需检查是否恢复证据 |
| 工具成本 | 实际产生 | 无重复执行成本 |

### 8.4 可空布尔

`truncated` / `compressed` / `exclusions` 用 `None` 表示"没采集到"，
用 `False` / `()` 表示"实测为否"。把两者混成都写 `False`，
会让"没查"看起来像"查了且没有"。

---

## 九、Span 语义

### 9.1 Span 类型

| Span Name | 观测内容 |
|---|---|
| `agent.run` | 整个任务 |
| `agent.step.{index}` | 单轮决策与行动 |
| `agent.action` | 一次工具动作 |
| `agent.delegate` | 子 Agent 委派 |
| `gen_ai.chat` | 模型调用 |
| `tool.execute.{name}` | 工具执行 |
| `context.build` | 上下文构建 |
| `context.compress` | 上下文压缩 |
| `retrieval.rewrite` | 查询改写 |
| `retrieval.search` | 知识检索 |
| `retrieval.rerank` | 重排序 |
| `memory.read` | 记忆读取 |
| `memory.write` | 记忆写入 |
| `guardrail.check` | 安全检查 |
| `human.approval` | 人工审批处理 |
| `workflow.node` | 工作流节点 |
| `checkpoint.save` | 状态持久化 |

Span 描述一段有持续时间的操作，Event 描述某个时间点发生的事情。
模型调用是 Span；首个 Token 到达、触发降级、预算告警是 Event。

### 9.2 语义表唯一

属性名只在 `observability/semantics.py` 定义一次。
`llm/client.py`、`planner/`、`skills/executor.py`、`exporters/langfuse.py`
都从这里取。**新增字段先补这张表，再改埋点。**

四级命名里只有 `{index}` / `{name}` 是动态的：前者是有界序号，
后者是工具名（有限集合）。禁止把订单号、用户 id 这类高基数动态值写进 Span Name。

### 9.3 决策与动作必须分成两个 Span

PlanExecute 把已退出的决策 Span 存起来，等工具返回再写 `tool.status`。
而 `tracing.span()` 退出时已经调用 exporter，
即时序列化的后端看不到后续写入的属性。

拆成两个 Span，通过 `node_id` 与 `decision_span_id` 关联，
**避免修改已经结束的 Span**。动作 Span 在 PlanExecute 下是决策的同级节点，
`decision_span_id` 是关联属性，不伪造 parent。

### 9.4 并行工具各自绑定上下文

多个工具同时运行时，每个子协程内部 set/reset 自己的
`node_id` / `action_id` / `checkpoint_id`，并提前确定逻辑序号。

即使 B 先于 A 完成，仍能还原原始决策顺序。
**不能用共用的当前 Step**，否则顺序会随完成时间漂移。

---

## 十、指标：五层体系

只做调用量、延迟、Token 的 Dashboard 只能回答"系统活着吗"，
回答不了"Agent 做得好不好"。

### 10.1 系统层

```text
agent_runs_total              总任务数
agent_runs_active             当前运行中的任务数
agent_run_duration_seconds    任务耗时分布
agent_queue_wait_seconds      队列等待时间
agent_run_errors_total        任务异常数
agent_run_timeouts_total      超时任务数
```

### 10.2 模型层

```text
llm_requests_total                  逻辑调用数
llm_input_tokens_total              输入 Token
llm_output_tokens_total             输出 Token
llm_ttft_seconds                    首 Token 延迟
llm_request_duration_seconds        调用耗时
llm_retries_total                   重试次数
llm_fallbacks_total                 降级次数
llm_cost_usd_total                  已知成本
llm_unknown_cost_attempts_total     未知成本的尝试
```

### 10.3 行为层

```text
agent_steps_per_run                 每个任务的执行步数
agent_tool_calls_per_run            每个任务的工具调用次数
agent_replans_total                 重规划次数
agent_loops_total                   循环行为次数
agent_context_tokens                上下文规模
agent_context_compressions_total    压缩次数
agent_budget_exhaustions_total      预算耗尽次数
agent_handoffs_total                Agent 委派次数
agent_human_interventions_total     人工介入次数
```

### 10.4 质量层

```text
eval_task_success_rate          任务实际成功率
eval_tool_selection_accuracy    工具选择正确率
eval_tool_argument_accuracy     工具参数正确率
eval_groundedness               回答是否有事实依据
eval_citation_accuracy          引用准确率
eval_retrieval_recall           检索召回率
eval_constraint_satisfaction    用户约束满足率
eval_user_satisfaction          用户满意度
eval_recovery_rate              出错后的自主恢复率
eval_coverage_rate              评测覆盖率
```

**质量层不能由执行日志推断**。`execution_status=completed` 只说明程序跑完了，
不代表用户的问题被回答了。这些指标必须结合业务验证器、标注数据、
用户反馈或评审模型计算。

**评测覆盖率必须单独展示**，避免将未评测任务直接计为成功——
分母不清的成功率是假的。

### 10.5 成本效率层

```text
agent_cost_per_successful_task = 所有任务产生的总成本 / 实际成功的任务数量
```

单次运行成本更高的 Agent，可能每个成功任务成本更低。
计算时需要统一任务类型、观察窗口和成功判定口径。

### 10.6 基数控制是硬约束

`validate_labels` 用**白名单**在写入前拦截：

- 允许：`model` / `provider` / `agent_name` / `status` / `stop_reason` /
  `tool` / `phase` / `kind` / `outcome` / `error_code` / `detector` / `source`
- 禁止：`user_id` / `run_id` / `run_key` / `trace_id` / `span_id` /
  `execution_id` / `request_id` / `session_id` / `checkpoint_id` /
  `node_id` / `action_id` / `call_id` / `snapshot_id`

白名单而不是黑名单：新增维度要经过评审，
而不是"忘了加进黑名单"就悄悄把基数打爆。

违规时**丢弃该标签并记一次警告，不抛异常**——
观测动作不能把业务请求打成 500。

---

## 十一、数据安全：L0–L3 分级

| 级别 | 数据 | 默认策略 |
|---|---|---|
| L0 | 延迟、Token、状态码 | 允许记录 |
| L1 | 模型版本、工具名、Prompt 版本 | 允许记录 |
| L2 | 用户输入、模型输出、工具结果、记忆 | 受控采集、加密、限期保存 |
| L3 | API Key、密码、访问令牌 | **禁止记录** |

### 11.1 脱敏必须最早

脱敏发生在**进入导出队列之前**，不是导出时。
正文一旦进了内存队列，所有 exporter、所有内存 recorder、
所有日志 handler 都能拿到它——在导出层过滤只保护了"最终写出去的那一份"。

### 11.2 判定顺序

```text
凭据 → token 计量 → 计量后缀 → 正文 → 默认 L1
```

三条容易出错的边界：

1. **只匹配最后一个路径段**。语义属性是点分命名，
   对整串匹配会让 `input` 命中 `gen_ai.usage.input_tokens`，
   把纯数值指标当正文脱敏掉——成本与 token 统计凭空归零。
2. **token 必须拆成两条规则**。`_tokens`（复数）与 `token_count` 是计量，
   `access_token` 是凭据。合并成一条正则会让成本看板整片归零，
   而归零的看板看起来一切正常——比泄露更隐蔽。
3. **L3 不留任何痕迹**。返回 `[redacted:l3]` 而不是"已脱敏"，
   "这里原本有东西"这个信号本身也是信息。

### 11.3 嵌套与体积

异常消息、工具返回与嵌套对象都要处理——只看顶层会漏掉
`{"error": {"detail": {"api_key": "..."}}}`。

嵌套深度、元素数量、字符串长度全部封顶。
工具返回一个 10MB 的列表时，观测系统不能跟着 OOM。

不可序列化的对象（异常、自定义类）用**类型名**代替，
绝不 `str()` 它——`str(exc)` 可能带正文与凭据。

### 11.4 指纹

内容标签用 HMAC 而不是裸 SHA-256：裸哈希对短文本（"是"、"1"）可枚举，
攻击者能反推原文。有 key 就不行。

**指纹只能支持比较，不能复原输入**。跨密钥版本不能直接判内容变化。

---

## 十二、采样：分级策略

| 数据 | 策略 |
|---|---|
| 基础 Metrics、Run 摘要、成本记录 | 全量 |
| 正常 Trace | 初始 5%～10% |
| 错误 Trace、超慢 Trace、循环与预算耗尽 | 尽量全量保留 |
| 用户负反馈 | 支持关联留存 |
| 完整 Prompt | 默认关闭，按策略授权 |
| 安全审计 | 独立持久化，**不参与普通采样** |

### 12.1 三个必须记住的坑

1. **绝不按单 span 采样**。按 span 采样会导出一半节点，Langfuse 里全是孤儿。
   采样按 trace 分组，在根 span 结束时一次性裁决。

2. **成本核算与成功率不能依赖经过尾部采样的 Trace**。
   错误 trace 被优先保留，会引入统计偏差——成功率会被系统性低估。

3. **用户负反馈晚于任务结束**。已经采样丢弃的数据无法恢复，
   需要短期原始轨迹缓冲或独立的受控留存机制。

### 12.2 语义失败

`force_keep` 是**语义失败**标记，不是 HTTP 失败：

```python
attributes.get("agent.result_status") in ("aborted", "failed", "partial")
attributes.get("agent.disposition") in ("exception", "interrupted")
attributes.get("agent.loop_detected")
attributes.get("agent.budget_exhausted")
```

HTTP 200 + 预算耗尽必须保留——这正是最需要查的那类。

### 12.3 确定性抽样

按 `sha256(trace_id)` 抽样，同一 trace 重跑结论一致，
不会因随机数导致"这次有、下次没有"。可复现是排障的前提。

---

## 十三、检测器：只发现不阻断

八个检测器：

| 检测器 | 逻辑 |
|---|---|
| Loop | 连续多次执行相同工具和相同参数 |
| No Progress | 多轮执行后任务状态没有有效变化 |
| Retry | 同一错误反复出现 |
| Context Growth | 上下文增长速度异常 |
| Tool Misuse | 参数校验失败、工具选择不合理 |
| Budget | Token 或成本预算即将耗尽 |
| Goal Drift | 执行行为逐渐偏离原始任务 |
| Redundant Call | 重复获取已经存在的信息 |

### 13.1 两个层次必须分开

- **观测层**（`detectors/`）：发现异常、产生事件、记录证据。**不阻断任何东西**。
- **运行时策略层**（`planner/controls.py`、`multi_agent/handoff.py`）：
  决定是否重规划、终止、降级或请求人工介入。

两者独立演进。检测器变准不该改变执行语义；
策略变严不该影响证据采集。把"发现"和"处置"塞进同一个函数，
最后一定分不清"是它拦的"还是"它只是看见了"。

`Finding.action` 是**建议**。写 `trigger_replan` 不代表真的重规划了；
真重规划了由 Planner 自己记录。

### 13.2 检测器边界

每条边界都有具体理由：

- **Loop 只认连续**：A→B→A→B 是交替，可能是合理的对比查询。
  真正的循环是同一个动作原地打转。把交替也算进去会淹没真正的故障。
- **No Progress 排除占位符**：续跑跳过返回"[checkpoint] 已完成步，续跑跳过"，
  它不是新信息。算成进展会让断点恢复后的空转看起来一切正常。
- **Retry 看错误码不看参数**：参数每次都变但错误码一直是 `INVALID_ARGUMENT`，
  是重试不是循环。它说明模型没理解错误信息，或者错误信息根本没进下一轮上下文。
- **Redundant 只报跨步骤**：紧邻的重复由 Loop 负责，避免同一故障报两次。
- **Budget 把未知成本算作风险敞口**：把未知当 0 会让预算检测在故障期间
  "看起来很宽裕"。预算未知时静默，不用默认值瞎猜。
- **Goal Drift 永远只给 `info`**：判定目标漂移需要业务语义或评审模型。
  没有这些时任何判定都是猜测。误报的目标漂移会让 Agent 被错误终止，
  而那通常是任务本身的正常探索。

### 13.3 证据不放正文

`Finding.evidence` 只放受控标识（`node_id` / `action_id` / 序号）。
诊断会进日志、进指标、进 Langfuse，不能成为新的泄露通道。

---

## 十四、观测系统自身的可靠性

观测系统也需要被观测。

```text
telemetry_queue_size                 队列深度
telemetry_dropped_spans_total        丢弃计数
telemetry_export_errors_total        导出失败
telemetry_export_duration_seconds    导出耗时
telemetry_buffer_bytes               缓冲占用
telemetry_redaction_errors_total     脱敏失败
```

**丢数据必须可见**。没有计数，表现为"trace 变少了"，
而"变少"和"没发生"在看板上是同一件事。

### 14.1 两种可靠性

| 类型 | 策略 |
|---|---|
| 普通遥测 | 有界队列、异步导出、批处理、故障降级，允许丢弃 |
| Checkpoint、计费账本、强制审计 | 独立可靠写入，**不能与允许丢弃的 Trace 共用策略** |

队列满时**丢最旧**：最新的 span 属于正在进行或刚结束的任务，
排查价值最高；最旧的往往已经过了关注窗口。

### 14.2 故障隔离

- `export()` 只入队、**立即返回**；网络 IO 在后台 drain 任务里做；
- 队列有界，写满丢最旧并计数，绝不 OOM、绝不阻塞；
- 导出异常只记日志，不抛回主链路。

**采集失败绝不能触发模型或工具重试**——观测是只读投影，不是执行依赖。

---

## 十五、成本口径

四处都有成本数字，**不能相加**：

| 数据 | 用途 |
|---|---|
| `RunTrace.cost` | Planner 预算控制 |
| `RequestLog` | 请求日志与兼容统计 |
| `ModelAttempt` | 实际模型使用量分析 |
| `Span` | 调用链路展示 |
| `ExecutionUsage` | 去重后的执行汇总 |

规则：

- 执行成本只由**去重后的 `model_attempt`** 汇总；
- 未知成本单独计数，**绝不当作 0 混进已知总额**；
- 计费以独立账本为准，观测聚合只供分析。

**把未知当 0 的后果**：总成本在故障期间看起来反而下降——
正好在最需要成本数据的时候给出误导性数字。
HTTP 层同样返回 `null` 而非 `0`。

**`action` 与 `model_attempt` 是一对多分支，必须分别聚合**，
不能 JOIN 求和——JOIN 会放大成本。

---

## 十六、持久化与读取

### 16.1 SQLite 单写者

八张表加一个视图：

| 表 | 职责 |
|---|---|
| `run_index` | 逻辑任务与授权归属 |
| `execution` | 每次实际运行 |
| `observation` | 不可变观测事件 |
| `node` | 规划与决策 |
| `action` | 工具动作 |
| `model_call` | 逻辑模型请求 |
| `context_snapshot` | 输入快照 |
| `model_attempt` | 实际模型尝试 |

视图 `execution_usage` 计算尝试次数、Token 和已知成本。

**一个事务写整棵执行树**：要么全有要么全无。
避免出现"有节点没有动作"的半截轨迹——那比没有轨迹更难查。

`ordinal` 启动时从库里恢复水位，避免重启后序号回退撞唯一约束。

**单写者假设**：多进程并发写需要存储层做原子认领与带版本写入，
不能用无锁 `MAX+1` 假装并发安全。

`trajectory` 读模型用 Python 投影（`projections.py`）而不是 SQL 视图——
它需要按 `position` 分页并为每个节点附 actions 与 calls 摘要，
用 SQL 写会让分页与子查询耦合过紧。

### 16.2 轨迹不进 Checkpoint

Checkpoint 是**控制路径**（决定下一步能做什么），
观测是只读投影。混在一起会让"能否恢复"依赖"观测是否写成功"，
也会让观测的保留策略被断点生命周期绑架。

### 16.3 读接口

四个端点，默认关闭：

| 端点 | 返回 |
|---|---|
| `/executions` | 每次执行的 ordinal、时段、状态、trace 关联、已知费用、coverage |
| `/executions/{eid}/trajectory` | 按 position 分页的节点，附 actions 与 calls 摘要 |
| `/executions/{eid}/events?after_seq=N` | 按 seq 查询完成顺序、异常、缺口 |
| `/executions/{eid}/snapshots/{sid}` | 删除敏感字段的清单、来源、估计 Token |

授权规则：

- `telemetry_read_api_enabled` 默认 `false`；
- 授权依据是认证层写入的 `request.state.principal`，
  **不是**请求头、请求体或用户提交的 `run_id`——那些都可以伪造；
- 未获授权一律 404 而非 403，避免泄露"这个 run 存在"；
- 跨 run 引用 `execution_id` 必须失败，不能靠猜。

### 16.4 覆盖与缺口

`coverage` 取值 `open` / `complete` / `partial` / `unknown`，
描述观测完整性。全量不采样**不等于**可靠送达——
进程崩溃且开头也未入库时只能由 Checkpoint 对账或报告未知。

---

## 十七、接入位置

| 文件 | 接入位置 | 产生的数据 |
|---|---|---|
| `server/composition.py` | `build_runtime_stack` | Recorder 装配 |
| `server/agent_runtime.py` | `AgentRuntime.run` | Execution |
| `runtime/checkpoint.py` | `RunProjector` | Checkpoint 关联 |
| `planner/base.py` | `_propose` / `_ask_next` / `_replan` / `_compose` | 决策节点 |
| `planner/base.py` | `run_structured` | Action |
| `planner/reasoners.py` | `_ask` | Context 来源片段 |
| `llm/client.py` | `chat` | ModelCall、Snapshot |
| `llm/client.py` | `_chat_impl` | ModelAttempt |
| `llm/client.py` | `stream` | 流式调用、首 Token、尝试 |
| `observability/tracing.py` | `span` | 自动关联身份 |
| `observability/recorder.py` | `Recording.close` | 指标汇总、检测器诊断 |
| `observability/exporters/pipeline.py` | `export` | 脱敏、采样、批量、聚合 |

### 17.1 四个决策边界

`PlannerBase` 的 `_propose` / `_ask_next` / `_replan` / `_compose`
统一安装节点观察。`next_action` 的 ID 在进入现有 `agent.step.N` Span
**之前**预分配，封装成共享 decision scope，包装器复用已有 ID。

每个 Node 覆盖决策阶段，动作独立计时。模型抛错也要关闭节点。
纯 finish 只有 Node。

### 17.2 流式调用

异步生成器在 `yield` 期间会把 ContextVar 暴露给消费方。
实现上用委托结构，并在**本生成器的 Context 内显式 `aclose()` 内层**。

交给事件循环的 finalizer 回收，会在另一个 Context 里 reset ContextVar token，
直接抛 `Token was created in a different Context`，失败流就从 trace 里消失。
这是实现中被测试抓到的真实故障，不是预防性设计。

一次流式调用是一次逻辑请求，**delta 不是请求**——
按 delta 记会让模型请求数虚高几十倍。

---

## 十八、当前实现状态

| 能力 | 状态 |
|---|---|
| Tracing | ✅ Span 生命周期、四级语义、exporter 协议 |
| Metrics | ✅ 五层指标、基数控制、自身可靠性指标 |
| Logging | ✅ 结构化请求日志、成本计算、密钥打码 |
| Trajectory | ✅ Node / Action / ModelCall / ModelAttempt |
| Snapshot | ✅ 三级 provenance、segments 清单 |
| Detectors | ✅ 八个检测器，观测层只发现不阻断 |
| Processors | ✅ 脱敏、采样、批处理、聚合 |
| Exporters | ✅ Langfuse、OTLP、Console、Memory、Pipeline |
| 持久化 | ✅ SQLite 单写者、四读端点、授权 |
| Instrumentation | ✅ 七个埋点模块 |
| **Evaluation** | ⬜ 未实现（P1） |
| **Replay** | ⬜ 未实现（P2） |

验证：`1742 passed / 30 skipped`，`ruff` 与 `mypy` 全绿。

---

## 十九、与前置设计的差异

### 19.1 与 ObservabilitySystem261215.md

261215 第十章的目录是**终态蓝图**，原文表述为"基于当前的项目，逐渐演进到
下面的目录结构"。落地时做了这些调整：

| 261215 | 落地 | 原因 |
|---|---|---|
| `observability/semantics.py` | 同 | — |
| `observability/context.py` | 同 | — |
| `observability/tracing.py` | 同 | — |
| `observability/metrics.py` | 同 | — |
| `observability/logging.py` | 同 | — |
| `observability/events.py` | 同 | — |
| `observability/trajectory.py` | 同 | — |
| `observability/snapshots.py` | 同 | — |
| `instrumentation/` 六模块 | **七模块**，多 `context.py` | 261215 §3.2 把 `context.build` / `context.compress` 列为独立 Span，但没给对应埋点模块。补上，否则 Span 有语义没实现 |
| `detectors/` 三模块 | **九文件**，含 `base.py` 与八个检测器 | 261215 §4.2 列了八个检测器，目录只写了三个文件名。按检测器清单展开，共享 `Finding` 放 `base.py` |
| `processors/` 四模块 | 同 | — |
| `exporters/` 五模块 | 同，另加 `pipeline.py` | `pipeline` 不是后端而是管线，实现 `TraceExporter` 协议。261215 未列，但它是"观测系统不拖垮主链路"的关键 |
| `evaluation/` | **未实现** | 261215 第十三章列为阶段三（P1） |
| `replay/` | **未实现** | 261215 第十三章列为阶段四（P2），依赖真实 Checkpoint 与 Snapshot |
| — | 新增 `contracts.py` | `Execution` / `Recorder` 协议需要独立模块，与 trajectory / snapshots 解耦 |
| — | 新增 `scope.py` | 执行作用域传播。261218 §5.1 明确要求"不得导入 server、planner、runtime 或 tracing" |
| — | 新增 `recorder.py` | 统一采集入口 |
| — | 新增 `projections.py` | 读模型与查询 DTO |
| — | 新增 `store.py` / `sqlite_store.py` | 存储接口与 SQLite 实现 |
| `observability.py`（顶层单文件） | 拆入 `context.py` + `logging.py` | 单文件混了身份传播与日志落盘两件事。拆开后 `context.py` 零外部依赖，`logging.py` 才依赖 `config` 与 `llm.types` |

**未落地的 261215 章节**：

| 章节 | 内容 | 状态 |
|---|---|---|
| §5.1 上下文组成占比 | `tokens_by_source` 精确占比 | 部分。只有 `allocated` 级才有真实证据；默认链路只给 `segments` 级。**不反推** |
| §5.2 Context Diff | 相邻快照的增删改对比 | 未实现 |
| §6.4 质量指标 | 十项质量指标 | 指标名已定义，**产出方（Evaluator）未实现** |
| §8 Evaluation | Evaluator 协议、Score、Feedback | 未实现 |
| §9 Replay | 三种回放模式 | 未实现 |
| §11 生产选型 | OTel Collector / Tempo / Prometheus / Loki / Grafana / PostgreSQL / S3 | 只实现 OTLP 出口协议转换，**不引 OTel SDK**。其余为部署侧选型 |
| §12.1 分级采样 | 全部条目 | ✅ 已实现 |
| §12.2 数据安全 | L0–L3 | ✅ 已实现 |
| §12.3 自身可靠性 | 六项指标 | ✅ 已实现 |

### 19.2 与 ObservabilitySystem261218.md

261218 是针对当前框架的接入方案，落地**完全按它执行**，只有两处偏差：

| 261218 要求 | 落地 | 原因 |
|---|---|---|
| §5 "增加独立的 telemetry 包，保留 observability.py 和 tracing.py" | telemetry 并入 observability，四个旧路径全部删除，不留转发层 | 顶层 `observability.py` 与新包 `observability/` 同名，Python 优先取包，单文件必须消失。项目未上线，旧路径只有包内引用方，全部就地改写 |
| §5 目录只列 `contracts/scope/recorder/projections/store` | 另加 `sqlite_store.py` 与 `events/trajectory/snapshots` | `contracts.py` 过大，按职责拆分；SQLite 实现独立成文件 |
| §5.2 埋点清单 9 处 | ✅ 8 处按原样接入；`exporters/pipeline.py` 的 `_keep`/`_aggregate` 改为委托 `processors/` | 采样与聚合逻辑收敛到 processors，pipeline 只做编排 |
| §7.1 PlanExecute Span 提前结束 | ✅ 决策与动作拆成两个 Span | — |
| §7.2 HTTP 状态覆盖 Agent 状态 | ✅ 字段所有权分离 | — |
| §7.3 并行工具共享 Step | ✅ `execute_one` 内部 `dispatch(scope, checkpoint)` | — |
| §7.4 成本多口径 | ✅ 只由 attempt 汇总，未知不归零 | — |
| §8 八张表 + 两个视图 | ✅ 八表齐全；`execution_usage` 是 SQL 视图，`trajectory` 用 Python 投影 | 见 §16.1 |
| §6 新增七个语义属性 | ✅ 全部在 `semantics.py` | — |

### 19.3 关键取舍记录

1. **不留转发层**。转发层只在有外部消费者时才有价值；本项目未上线，
   旧路径引用方只有包内代码与包内测试，全部就地改写。
   代价是 `contracts.py` 拆分后要按符号分别指路，但这比维护一层
   「静态检查看不穿、拆分时要跟着同步」的重导出更省事。

   顺带记一条教训：曾用 `sys.modules` 替换做转发，运行时能跑但 mypy 看不穿，
   把每个旧导入报成属性缺失（实测 72 个错）。要么显式重导出，要么直接删。

2. **不引 OTel SDK**。只做协议转换 + 一个 JSON POST。
   SDK 带来的 sampler / batch processor / 跨进程 context propagation
   那一整套，等真正出现跨服务链路再付这个复杂度。
   批处理与尾部采样已经在 `pipeline.py` 里。

3. **脱敏在入队之前，不在导出时**。这是唯一能保护所有出口的位置。

4. **检测器永远不阻断**。`Finding.action` 是建议不是动作。

5. **未知成本永不归零**。成本、预算、成功率三处都受影响。

6. **快照声明 Gateway 收到的输入，不反推来源**。
   `provenance` 是证据能力不是采集精度。证据不足时降级。

7. **轨迹不进 Checkpoint**。控制路径与只读投影必须分离。

8. **读接口默认关闭，未授权返回 404**。
   记录器不是鉴权系统，内容标签不可跨进程持久关联。
