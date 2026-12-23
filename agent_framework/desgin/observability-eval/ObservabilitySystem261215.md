### agent 可观测性要解决什么问题
一个合格的 Agent 可观测系统，应该能够回答以下问题。

| 维度   | 需要回答的问题                     |
|------|-----------------------------|
| 执行链路 | 这个任务经过了哪些步骤                 |
| 决策过程 | 为什么选择了这个工具？为什么进行了重规划？       |
| 上下文  | 当时模型看到了哪些信息                 |
| 模型调用 | 使用了那个模型，什么 Prompt 版本，是否发生降级 |
| 工具调用 | 使用了哪些工具？参数是否正确，返回什么内容       |
| 记忆系统 | 读取了什么记忆？写入了什么记忆？            |
| 知识检索 | 检索到哪些文档？哪些最终进入了上下文          |
| 性能   | 耗时如何，时间消耗在什么环节              |
| 成本   | token 消耗，	哪个步骤消耗了最多 Token？  |
| 质量   | 任务真的完成了吗？答案是否正确             |
| 安全   | 是否触发了权限、审批、敏感信息策略？          |
| 回放   | 能否重建当时的执行环境，验证修改是否有效？       |

这些能力共同构成了 Agent 的可观测系统。将其划分为六个方面。

| 能力      | 职责   | 核心产物       |
|---------|------|------------|
| Tracing | 执行链路追踪 | Span Tree |
| Metrics | 系统运行度量 | Dashboard  |
| Logging | 离散事件与异常诊断   | Structured Logs |
| Trajectory | Agent 行为轨迹   | Decision & Action         |
| Evaluation | 任务质量评估   | Score & Feedback         |
| Replay  | 状态重建与实验   | Checkpoint & Replay         |

其中后面三个，是 Agent 框架最值得投入的部分。

### 整体架构如何设计

```mermaid
flowchart TB
    subgraph Runtime["Agent Runtime"]
        A[Agent Loop] 
        B[Planner]
        C[LLM Gateway]
        D[Tool Executor]
        E[Memory]
        F[Retrieval]
        G[Guardrails]
        H[Multi-Agent]
    end

    subgraph SDK["Observability SDK"]
        I[Context Propagation]
        J[Tracer]
        K[Metrics]
        L[Event Recorder]
        M[State Recorder]
    end

    subgraph Pipeline["Telemetry Pipeline"]
        N[统一语义与数据校验]
        O[脱敏与访问控制]
        P[采样与过滤]
        Q[异步队列与批量导出]
    end

    subgraph Storage["存储与分析"]
        R[Trace Backend]
        S[Metrics Backend]
        T[Log Backend]
        U[Trajectory Store]
        V[Artifact Store]
    end

    subgraph Application["上层应用"]
        W[执行链路分析]
        X[成本与性能看板]
        Y[在线与离线评测]
        Z[回放与实验]
    end

    Runtime --> SDK
    SDK --> N --> O --> P --> Q
    Q --> R & S & T & U & V
    R --> W
    S --> X
    T --> W
    U --> Y & Z
    V --> Y & Z
```
这里有几个核心设计原则。
1. 框架自动埋点，业务开发者无需在每个函数里手动记录日志。
2. 观测协议与厂商解耦，可以接入 Langfuse，也可以接入其他后端。
3. 统一语义模型，所有组件使用相同的字段定义。
4. 观测系统故障隔离，遥测后端异常不能拖垮 Agent 执行。
5. 默认保护用户数据，Prompt、工具参数和记忆内容需要受控采集。

### 三、核心数据模型设计

#### 3.1 建立统一的身份体系
不只使用一个 trace_id 来表达所有关系。

```text
Tenant
 └── User
      └── Session
           ├── Run 001
           │    ├── Trace A
           │    │    ├── Step 1
           │    │    ├── Step 2
           │    │    └── Step 3
           │    └── Trace B（恢复执行）
           │         └── Step 4
           │
           └── Run 002
                └── Trace C
                     └── Step 1
```
|标识| 生命周期 | 含义     |
|--|------|--------|
|tenant_id| 租户级  | 数据隔离   |
|user_id| 用户级  | 用户归属   |
|session_id| 会话级  | 多轮对话   |
|run_id| 任务级  | 一次逻辑任务 |
|trace_id| 链路级  |    一段关联执行链路    |
|span_id|    操作级  |    一次具体操作    |
|step_id|   决策级   |   Agent 的一次迭代     |
|agent_id|  Agent 实例级    |   区分多个 Agent     |
|checkpoint_id|   状态级   |   可恢复的状态版本     |
|request_id|请求级|    一次 HTTP/RPC 请求    |

这里特别强调 run_id。
例如一个任务：
- 用户提交任务。
- Agent 执行到第三步需要人工审批。
- 任务暂停了 24 小时。
- 用户审批通过。
- 另一个 Worker 恢复执行。
- 最终完成任务。
这个过程可以产生多个 Request、多个 Trace，但应该始终属于同一个 Run。

#### 3.2 设计 Agent 专属的 Span Tree

一次完整的 Agent 执行，在我的设计里应该可以展示成这样的树。

```text
agent.run                               12.83s   $0.032
│
├── guardrail.input                      0.12s
│
├── memory.read                          0.08s
│
├── agent.step.1                         3.21s
│   ├── context.build                    0.15s
│   ├── gen_ai.chat                      1.82s
│   │   └── event: first_token
│   └── tool.execute.search              1.24s
│       ├── retrieval.rewrite
│       ├── retrieval.search
│       └── retrieval.rerank
│
├── agent.step.2                         4.51s
│   ├── context.build
│   ├── gen_ai.chat
│   ├── tool.execute.get_order     ──┐
│   └── tool.execute.get_payment   ──┘ 并行
│
├── agent.step.3                         4.62s
│   ├── context.compress
│   ├── gen_ai.chat
│   └── event: agent.finish
│
├── guardrail.output                     0.13s
└── memory.write                         0.16s
```
定义以下 Span 类型。

```text
Span Name	        观测内容

agent.run	        整个任务
agent.step	        单轮决策与行动
agent.delegate	    子 Agent 委派
planner.plan	    生成计划
planner.replan	    修改计划
gen_ai.chat	        模型调用
tool.execute	    工具执行
context.build	    上下文构建
context.compress	上下文压缩
retrieval.search	知识检索
retrieval.rerank	重排序
memory.read	        记忆读取
memory.write	    记忆写入
guardrail.check	    安全检查
human.approval	    人工审批处理
workflow.node	    工作流节点
checkpoint.save	    状态持久化
```


Span 描述一段有持续时间的操作，Event 描述某个时间点发生的事情。

例如模型调用是 Span，而首个 Token 到达、触发降级、预算告警则适合用 Event。


### 四、Agent 最重要的观测能力——执行轨迹
一个 Trace 可以告诉我们：
```text
LLM → Tool A → LLM → Tool A → LLM → Tool A
```
我们还希望知道：
- 为什么一直重复调用 Tool A？
- 上一次工具失败的信息有没有进入下一轮上下文？
- 模型是否知道还有其他工具可以选择？
- Agent 是否已经偏离了用户目标？
所以我会独立设计一个 Trajectory（执行轨迹）数据模型。

#### 4.1 记录每一步的决策
```python
@dataclass
class AgentStep:
    run_id: str
    step_id: str
    step_index: int
    agent_id: str

    # 决策前状态
    state_before_ref: str
    context_ref: str
    available_tools: list[str]

    # 可观察的决策结果
    action_type: str
    selected_tool: str | None
    arguments_ref: str | None
    decision_summary: str | None

    # 执行结果
    observation_ref: str | None
    status: str
    error_code: str | None

    # 决策后状态
    state_after_ref: str

    # 资源消耗
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: float
```

decision_summary 记录模型显式输出的决策摘要、结构化计划或框架的路由依据。无需采集模型内部的私有思维链。

这样可以把一次 Agent 运行还原成一个状态转移过程。

```mermaid
flowchart LR
    A[State 0] --> B[Decision]
    B --> C[Action]
    C --> D[Observation]
    D --> E[State 1]
    E --> F[Decision]
    F --> G[Action]
    G --> H[Observation]
    H --> I[State 2]
```
有了这个模型，我们就可以对 Agent 的行为进行程序化分析。

#### 4.2 自动发现异常行为

内置以下检测器。

|检测器|检测逻辑|
|--|--|
|Loop Detector|连续多次执行相同工具和相同参数|
|No Progress Detector|多轮执行后任务状态没有有效变化|
|Retry Detector|同一错误反复出现|
|Context Growth Detector|上下文增长速度异常|
|Tool Misuse Detector|参数校验失败、工具选择不合理|
|Budget Detector|Token 或成本预算即将耗尽|
|Goal Drift Detector|执行行为逐渐偏离原始任务|
|Redundant Call Detector|重复获取已经存在的信息|

```json
{
  "event": "agent.loop_detected",
  "run_id": "run_123",
  "step_index": 6,
  "tool_name": "search_orders",
  "repeat_count": 4,
  "error_code": "INVALID_ARGUMENT",
  "action": "trigger_replan"
}
```

检测器可以分成两个层次：
- 观测层负责发现异常、产生事件、记录证据。
- 运行时策略层决定是否重规划、终止、降级或请求人工介入。

这样两者可以独立演进。

目前的 [react.py (line 100)](../../packages/agent_framework/src/agent_framework/planner/react.py#L100) 里就有一个非常适合做
这类观测的场景，同一个工具失败后持续重试直到预算耗尽。

### 五、Context 可观测性是排查 Agent 问题的关键

如果只能在普通 Trace 上额外增加一种能力，我会优先选择 Context Observability。

很多 Agent 回答错误，根因可能是：

- 关键记忆没有被读取。
- 检索到了正确文档，但没有放入 Prompt。
- 历史对话占用了过多窗口。
- 上下文压缩丢失了用户约束。
- 工具返回内容过长，挤掉了关键信息。
- System Prompt 版本发生变化。

所以每次 LLM 调用前，我都会生成一份 ContextSnapshot。

#### 5.1 上下文组成

例如某次模型调用的上下文如下。
		
|来源|Token| 占比   |
|--|--|------|
|System Prompt|1,500| 7.5% |
|Tool Schema|3,000| 15%  |
|Chat History|6,000| 30%  |
|Long-term Memory|1,000| 5%   |
|Retrieved Documents|4,000| 20%  |
|Tool Results|4,000| 20%  |
|User Input|500| 2.5% |
|总计|20,000| 100% |

在观测平台中，我希望能直接看到每一步的变化。

```text
Step 1    ████████                  8K
Step 2    █████████████            13K
Step 3    ████████████████████     20K
Step 4    ███████████████████████  23K
Step 5    ██████████               10K  ← 压缩
Step 6    █████████████            13K
```
#### 5.2 ContextSnapshot 数据结构

```python
@dataclass
class ContextSnapshot:
    snapshot_id: str
    run_id: str
    step_id: str

    model: str
    context_window: int

    system_prompt_version: str
    tool_schema_version: str

    total_tokens: int
    tokens_by_source: dict[str, int]

    included_document_ids: list[str]
    excluded_document_ids: list[str]
    memory_ids: list[str]

    truncated: bool
    compressed: bool

    content_hash: str
    content_ref: str | None
```
还可以进一步提供 Context Diff。

```diff
Step 3 → Step 4

+ tool_result: search_orders
+ document: refund_policy_v3

- memory: user_language_preference
- message: original_user_constraint

~ history_compressed: 6000 → 1800 tokens
```
这能够直接帮助定位信息是在哪一步丢失的。

生产环境默认只记录元数据、版本、摘要和受控引用，原始内容按租户策略单独授权采集。

### 六、Metrics 应该如何设计
我会把指标分成五个层次，避免整个 Dashboard 只有调用量、延迟和 Token。

#### 6.1 系统指标
```text
Metric	                含义
agent_runs_total	    总任务数
agent_runs_active	    当前运行中的任务数
agent_run_duration_seconds	任务耗时分布
agent_queue_wait_seconds	队列等待时间
agent_run_errors_total	    任务异常数
agent_run_timeouts_total	超时任务数
```
#### 6.2 模型指标
```text
Metric	                含义
llm_requests_total	    模型请求次数
llm_input_tokens_total	输入 Token
llm_output_tokens_total	输出 Token
llm_ttft_seconds	    首 Token 延迟
llm_request_duration_seconds	模型调用耗时
llm_retries_total	    重试次数
llm_fallbacks_total	    降级次数
llm_cost_usd_total	    模型费用
```

#### 6.3 Agent 行为指标
这部分是重点

```text
Metric	                            含义
agent_steps_per_run	                每个任务的执行步数
agent_tool_calls_per_run	        每个任务的工具调用次数
agent_replans_total	                重规划次数
agent_loops_total	                循环行为次数
agent_context_tokens	            上下文规模
agent_context_compressions_total	压缩次数
agent_budget_exhaustions_total	    预算耗尽次数
agent_handoffs_total	            Agent 委派次数
agent_human_interventions_total	    人工介入次数
```
#### 6.4 质量指标

```text
Metric	                            含义
Task Success Rate	                任务实际成功率
Tool Selection Accuracy	            工具选择正确率
Tool Argument Accuracy	            工具参数正确率
Groundedness	                    回答是否有事实依据
Citation Accuracy	                引用准确率
Retrieval Recall	                检索召回率
Constraint Satisfaction	            用户约束满足率
User Satisfaction	                用户满意度
Recovery Rate	                    出错后的自主恢复率
```
这些指标需要结合业务验证器、标注数据、用户反馈或评审模型计算，不能单凭执行日志推断。

#### 6.5 成本效率指标
Cost per Successful Task（每个成功任务的成本）

\[ \text{Cost per Successful Task}= \frac{\text{所有任务产生的总成本}} {\text{实际成功的任务数量}} \]

举一个假设的模型对比。

```text
指标	            Agent A	        Agent B
平均任务成本	    $0.10	        $0.15
任务成功率	    50%         	90%
平均执行步数	    12	             5
每个成功任务成本	$0.20	        $0.167
```

虽然 Agent B 的单次运行成本更高，但完成一个有效任务的成本更低。

实际计算时需要统一任务类型、观察窗口和成功判定口径。

另外，Metrics 的标签必须控制基数。model、agent_name、status 可以作为标签，user_id、run_id、trace_id 应当保留在 Trace 或日志里。


### 七、必须区分执行成功和任务成功
这是 Agent 可观测系统中非常容易犯的错误。

假设一次任务：
```text
HTTP Status        200
LLM Status         200
Tool Status        OK
Agent Status       Completed
```
但 Agent 给出了错误答案。

在传统监控中，这次执行可能完全正常。

所以我会设计三套独立的状态。

```python
class ExecutionStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING = "waiting"


class StopReason(StrEnum):
    FINAL_ANSWER = "final_answer"
    MAX_STEPS = "max_steps"
    TOKEN_LIMIT = "token_limit"
    COST_LIMIT = "cost_limit"
    TIMEOUT = "timeout"
    TOOL_ERROR = "tool_error"
    GUARDRAIL = "guardrail"


class TaskOutcome(StrEnum):
    SUCCESS = "success"
    PARTIAL = "partial"
    FAILURE = "failure"
    UNKNOWN = "unknown"
```

最终一次运行可能是：

```json
{
  "execution_status": "completed",
  "stop_reason": "final_answer",
  "task_outcome": "failure",
  "evaluation_score": 0.32,
  "failure_category": "missing_evidence"
}
```

这三个字段分别回答：
- 程序有没有正常执行完？
- Agent 为什么停止？
- 用户的任务有没有真正完成？
项目现在已经有 StopReason 和 TaskResult，这是很好的基础。
但当前 [middleware.py (line 85)](../../packages/agent_framework/src/agent_framework/server/middleware.py#L85) 中的根 Span 会
根据 HTTP 状态设置 finish_reason，这有可能把 HTTP 200 下的预算耗尽、部分完成等情况归类为 completed。

### 八、Evaluation 如何与可观测系统结合
让评测系统直接消费生产运行轨迹。
```mermaid
flowchart LR
    A[线上 Agent Run] --> B[Trace + Trajectory]
    B --> C[规则评测]
    B --> D[模型评审]
    B --> E[用户反馈]
    B --> F[人工标注]

    C & D & E & F --> G[Evaluation Results]
    G --> H[质量看板]
    G --> I[失败案例库]
    I --> J[Golden Dataset]
    J --> K[离线回归测试]
    K --> L[新版本发布]
    L --> A
```
提供统一的 Evaluator 接口。
```python
class Evaluator(Protocol):

    async def evaluate(
        self,
        run: AgentRun,
        trajectory: Trajectory,
    ) -> EvaluationResult:
        ...
```

评测结果独立存储，并关联原始 Run。

```python
@dataclass
class EvaluationResult:
    run_id: str

    evaluator_name: str
    evaluator_version: str

    score: float
    passed: bool | None

    failure_category: str | None
    explanation: str | None
    evidence_step_ids: list[str]

    source: str
```
评测可以分为四种。

| 类型 | 示例 | 执行方式 |
|---|---|---|
| 确定性规则 | JSON Schema、数据库最终状态 | 全量或按需 |
| 轨迹评测 | 是否重复调用、是否遗漏必要工具 | 全量或抽样 |
| LLM-as-Judge | 答案相关性、完整性、事实性 | 异步抽样 |
| 人工及用户反馈 | 点赞、纠错、人工验收 | 按实际反馈 |

优先使用可验证的业务结果作为成功依据，同时对模型评审进行人工校准。

尤其需要注意，评测覆盖率必须单独展示，避免将未评测任务直接计为成功。


### 九、Replay 和 Debugger 如何设计
可观测系统的高级能力，是从「知道哪里出错」走向「能够验证怎么修复」。

我会支持三种回放模式。

| 回放模式 | LLM | Tool | 使用场景 |
|---|---|---|---|
| Recorded Replay | 使用历史结果 | 使用历史结果 | 查看历史执行过程 |
| Simulation Replay | 重新调用 | 使用历史结果或 Mock | 验证 Prompt、Planner、模型变更 |
| Sandbox Replay | 重新调用 | 隔离环境执行 | 端到端验证 |

```python
run = await store.get_run("run_123")

result = await replay_engine.replay(
    run=run,
    from_step=3,
    overrides={
        "model": "new-model",
        "prompt_version": "v2.1",
        "planner": "plan_execute",
    },
    tool_mode="recorded",
)
```
然后进行对比。

| 指标 | 原始运行 | Replay |
|---|---:|---:|
| 执行步数 | 12 | 5 |
| 工具调用 | 9 | 3 |
| Token | 32,000 | 14,000 |
| 成本 | $0.32 | $0.14 |
| 是否完成任务 | 否 | 是 |

为了实现这个能力，需要保存以下信息。
- 模型名称、版本和调用参数。
- 实际使用的 Prompt 版本。
- Tool Schema 和实现版本。
- Agent 配置及代码版本。
- 上下文快照。
- 工具输入输出。
- 记忆和知识库版本。
- Checkpoint。
- 路由、降级和预算策略。
回放需要明确两个限制。一是重新调用模型存在不确定性，二是具有外部副作用的工具默认不得真实重放。例如发送邮件、提交订单等操作，应当使用 Mock 或隔离环境。历史工具结果与新参数不匹配时，也应明确报告无法复用

### 十、框架代码层面如何实现
基于当前的项目，逐渐演进到下面的目录结构。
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
│   ├── __init__.py
│   ├── context.py          # 上下文传播
│   ├── semantics.py        # 统一语义规范
│   ├── tracing.py          # Span 生命周期
│   ├── metrics.py          # 指标
│   ├── logging.py          # 结构化日志
│   ├── events.py           # 事件模型
│   ├── trajectory.py       # 执行轨迹
│   ├── snapshots.py        # 上下文与状态快照
│   │
│   ├── instrumentation/
│   │   ├── agent.py
│   │   ├── llm.py
│   │   ├── tool.py
│   │   ├── memory.py
│   │   ├── retrieval.py
│   │   └── workflow.py
│   │
│   ├── processors/
│   │   ├── redaction.py
│   │   ├── sampling.py
│   │   ├── batching.py
│   │   └── aggregation.py
│   │
│   ├── exporters/
│   │   ├── base.py
│   │   ├── otlp.py
│   │   ├── langfuse.py
│   │   ├── console.py
│   │   └── memory.py
│   │
│   └── detectors/
│       ├── loop.py
│       ├── budget.py
│       └── progress.py
│
├── evaluation/
│   ├── evaluator.py
│   ├── rules.py
│   ├── judge.py
│   └── feedback.py
│
└── replay/
    ├── engine.py
    ├── recorder.py
    ├── sandbox.py
    └── diff.py
```

#### 10.1 提供统一的观测接口
```python
class Observer(Protocol):

    def span(
        self,
        name: str,
        *,
        attributes: dict | None = None,
    ) -> AsyncContextManager[Span]:
        ...

    def event(
        self,
        name: str,
        **attributes,
    ) -> None:
        ...

    def record_step(
        self,
        step: AgentStep,
    ) -> None:
        ...

    def record_context(
        self,
        snapshot: ContextSnapshot,
    ) -> None:
        ...

    def record_metric(
        self,
        name: str,
        value: float,
        **labels,
    ) -> None:
        ...
```
框架内部依赖统一协议，后端通过依赖注入配置。

#### 10.2 在 Runtime 自动埋点
下面是简化后的伪代码。
```python
class AgentRuntime:

    async def run(self, task):

        async with self.observer.span(
            "agent.run",
            attributes={
                "agent.name": self.name,
                "agent.version": self.version,
            },
        ) as run:

            for index in range(self.max_steps):

                async with self.observer.span(
                    "agent.step",
                    attributes={"agent.step.index": index},
                ):

                    context = await self.context_builder.build(task)

                    self.observer.record_context(
                        context.snapshot()
                    )

                    decision = await self.llm.generate(context)

                    self.observer.event(
                        "agent.decision",
                        action=decision.action,
                        tool=decision.tool_name,
                    )

                    if decision.is_finish:
                        run.set_attribute(
                            "agent.stop_reason",
                            "final_answer",
                        )
                        return decision.answer

                    result = await self.tools.execute(decision)

                    self.observer.record_step(
                        self.build_step(index, decision, result)
                    )

                    await self.state.update(result)

            run.set_attribute(
                "agent.stop_reason",
                "max_steps",
            )
```

实际实现中还需要在统一的生命周期钩子里覆盖终止步骤、异常、取消、超时和状态更新失败，保证每一个步骤都有完整记录。

业务开发者只需要：
```python
agent = Agent(
    model=model,
    tools=tools,
    observability=ObservabilityConfig(
        enabled=True,
        exporters=["otlp", "langfuse"],
        trace_sample_ratio=0.1,
        capture_content=False,
        record_trajectory=True,
        record_context_metadata=True,
    ),
)

result = await agent.run("帮我分析这份报告")
```
所有底层观测自动完成。

### 十一、生产环境的技术选型

| 层级 | 技术选择 | 职责 |
|---|---|---|
| 埋点协议 | OpenTelemetry + Agent 语义扩展 | 统一遥测协议 |
| 数据收集 | OpenTelemetry Collector | 接收、处理、路由 |
| LLM 观测 | Langfuse | Prompt、模型调用、评测分析 |
| 分布式追踪 | Tempo / Jaeger | 跨服务链路 |
| 指标 | Prometheus | 时间序列指标 |
| 日志 | Loki | 结构化日志 |
| 可视化 | Grafana | 运维看板与告警 |
| 轨迹分析 | PostgreSQL，规模扩大后考虑 ClickHouse | Run、Step、Evaluation 查询 |
| 大对象 | S3 / MinIO | 上下文、文件、工具结果快照 |
| 状态恢复 | PostgreSQL 等持久化存储 | Checkpoint |

不过对于目前的基础框架，先保持轻量。
```text
Agent Framework
       │
       ├── Langfuse
       │     └── Trace / LLM / Prompt / Score
       │
       ├── Prometheus + Grafana
       │     └── Metrics / Alert
       │
       ├── PostgreSQL
       │     └── Run / Trajectory / Evaluation
       │
       └── Object Storage
             └── Snapshot / Replay Artifact
```
等到有跨服务链路、多个观测后端和更大规模的遥测数据时，再扩展 Collector 和独立的 Trace 存储。

### 十二、生产环境需要特别注意的几个问题
#### 12.1 采样策略
Agent 的数据量远大于普通 HTTP 日志，尤其是包含完整上下文时。
采用分级采样。

| 数据 | 建议策略 |
|---|---|
| 基础 Metrics | 全量 |
| Run 摘要 | 全量 |
| 成本记录 | 全量 |
| 正常 Trace | 初始可设 5%～10% |
| 错误 Trace | 尽量全量保留 |
| 超慢 Trace | 尽量全量保留 |
| 循环及预算耗尽 | 尽量全量保留 |
| 用户负反馈 | 支持关联留存 |
| 完整 Prompt | 默认关闭，按策略授权 |
| 安全审计 | 独立持久化，不参与普通采样 |

用户负反馈往往晚于任务结束，因此需要短期原始轨迹缓冲或独立的受控留存机制，否则已经被采样丢弃的数据无法恢复。

成本核算和成功率统计不能直接依赖经过尾部采样的 Trace。 因为错误 Trace 往往被优先保留，会引入统计偏差。

#### 12.2 数据安全
我会将观测数据划分成四级。

| 级别 | 数据 | 默认策略 |
|---|---|---|
| L0 | 延迟、Token、状态码 | 允许记录 |
| L1 | 模型版本、工具名、Prompt 版本 | 允许记录 |
| L2 | 用户输入、模型输出、工具结果、记忆 | 受控采集、加密、限期保存 |
| L3 | API Key、密码、访问令牌 | 禁止记录 |

脱敏需要发生在进入导出队列之前，同时对异常消息、工具返回和嵌套对象进行处理。

#### 12.3 观测系统自身的可靠性 
观测系统也需要被观测。

```text
telemetry_queue_size
telemetry_dropped_spans_total
telemetry_export_errors_total
telemetry_export_duration_seconds
telemetry_buffer_bytes
telemetry_redaction_errors_total
```

普通遥测适合使用有界队列、异步导出、批处理和故障降级。

而用于任务恢复的 Checkpoint、计费账本和强制审计记录，需要独立的可靠写入机制，不能与允许丢弃的 Trace 共用同样的可靠性策略

### 十三、改造路线

| 能力 | 当前情况 | 我的建议 |
|---|---|---|
| ContextVar 传播 | 已有 | 增加独立 `run_id` |
| Request / Trace 区分 | 已有 | 保留 |
| Span 父子关系 | 已有 | 扩展跨任务关联 |
| Span 语义规范 | 已有 | 扩展 Memory、Context、Retrieval |
| Langfuse Exporter | 已有 | 保持后端解耦 |
| 异步批量导出 | 已有 | 增加自身可靠性指标 |
| Trace 尾部采样 | 已有 | 纳入语义失败和异常行为 |
| Prompt 版本 | 已有 | 关联实际调用和输入快照 |
| Checkpoint ID | 部分实现 | 从逻辑 ID 演进到真实状态快照 |
| 轨迹评测 | 已有相关脚本 | 与生产 Run 关联 |


具体可以看到：
- [observability.py](../../packages/agent_framework/src/agent_framework/observability.py) 已经实现身份上下文、结构化请求日志和 Prompt 版本管理。
- [tracing.py](../../packages/agent_framework/src/agent_framework/tracing.py) 已经有 Span、Event、Exporter 抽象。
- [semantics.py](../../packages/agent_framework/src/agent_framework/semantics.py) 已经建立统一语义表。
- [pipeline.py](../../packages/agent_framework/src/agent_framework/exporters/pipeline.py) 已经有异步导出和尾部采样。
- [trajectory_eval.py](../../evals/scripts/w9/trajectory_eval.py) 已经有轨迹评测基础。
我不会推翻这些实现，而会分四个阶段推进。
第一阶段：完善执行观测
优先级 P0。
- 引入 run_id 和统一 Run 生命周期。
- 将 HTTP Span 与 Agent Run 的生命周期分开。
- 统一执行状态、停止原因和业务结果。
- 补齐基础 Metrics。
- 为队列、并发子任务和多 Agent 补齐上下文传播。
- 建立全量 Run 摘要和成本统计。
第二阶段：完善 Agent 行为观测
优先级 P0。
- 引入 AgentStep 与 Trajectory。
- 记录每轮决策、工具执行和状态变化。
- 实现 ContextSnapshot。
- 补齐 Memory、Retrieval、Context 埋点。
- 实现循环、无进展和预算异常检测。
第三阶段：建立质量闭环
优先级 P1。
- 生产轨迹接入 Evaluator。
- 建立统一的 Score 和 Feedback 模型。
- 建立失败分类体系。
- 自动筛选回归测试候选案例。
- 按模型、Prompt、Agent 版本对比质量与成本。
第四阶段：实现调试与回放
优先级 P2。
- 真实 Checkpoint。
- Recorded Replay。
- Simulation Replay。
- Context Diff。
- 多版本执行轨迹对比。
- 从指定步骤恢复和分支实验。

### 十四、最终这个系统长什么样
如果打开一次 Agent Run 的详情页，到的是这样的信息。

```text
┌─────────────────────────────────────────────────────────┐
│ Run: run_01JXYZ                  Outcome: FAILED        │
│ Agent: ResearchAgent v1.4       Model: model-v3         │
│ Duration: 18.2s     Tokens: 32,410      Cost: $0.182    │
│ Steps: 8/8          Stop Reason: MAX_STEPS              │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ ⚠ Diagnosis                                             │
│   第 4～7 步重复调用相同搜索工具                            │
│   工具连续返回 INVALID_ARGUMENT                           │
│   上一轮错误信息未进入下一轮模型上下文                        │
│                                                         │
├──────────────────────────┬──────────────────────────────┤
│ Execution Tree           │ Step 5 Details               │
│                          │                              │
│ ✓ Step 1                 │ Context: 12,420 tokens       │
│ ✓ Step 2                 │ Prompt: research@v3          │
│ ✓ Step 3                 │ Tool: search                 │
│ ✗ Step 4                 │ Error: INVALID_ARGUMENT      │
│ ✗ Step 5  ←              │ Repeated: 2 times            │
│ ✗ Step 6                 │                              │
│ ✗ Step 7                 │ [Input] [Output] [Diff]      │
│ ■ Step 8                 │ [State] [Memory] [Retrieval] │
│                          │                              │
├──────────────────────────┴──────────────────────────────┤
│ [Replay] [Fork from Step] [Add to Dataset] [Evaluate]   │
└─────────────────────────────────────────────────────────┘

```

### 总结

Agent 的可观测性系统应该具备还原执行过程、解释可观察决策、验证任务结果、定位失败原因、支持回放实验的能力。

从框架架构上，我最重视下面这五个核心对象。

```text
Run          一次任务经历了什么
Span         每个操作是如何执行的
Trajectory   Agent 做出了哪些决策和行动
Snapshot     做出决策时拥有怎样的上下文和状态
Evaluation   最终的决策与结果是否正确
```

其中，Trace 是执行视角，Trajectory 是行为视角，Snapshot 是状态视角，Evaluation 是质量视角，Run 将它们关联起来。

对于现在这个框架，下一步投入的是 Run + Trajectory + ContextSnapshot 的统一数据模型。已有的 Trace 和 Langfuse 基础可以继续复用，
这三个对象会直接决定后续能否实现高质量的 Agent 调试、评测以及回放系统。
