结合当前的 agent_framework，把 P1 和 P2 看作同一个评测系统的两个建设阶段。
- P1 解决评测基础设施问题，统一任务定义、执行调度、数据采集、评分和结果存储。
- P2 解决 Agent 能力评测问题，让真实 Agent 在可控环境中完成任务，并验证其决策、执行过程和最终结果。

沿用在 EvaluationSystem261215.md 中定义的 P1、P2，下面是具体的技术设计。

### 一、先明确评测系统与现有框架的关系

#### 1.1 当前框架已经具备哪些基础

| 现有模块 | 已具备的能力 | 在评测系统中的用途 |
|---|---|---|
| `LLMGateway` | 模型调用、路由、计量、重试 | 被测模型入口 |
| `AgentRuntime` | Agent 完整执行流程 | 端到端评测入口 |
| `RuntimeStack` | 统一装配、依赖注入 | 构建评测实例 |
| `Planner` | ReAct、PlanExecute | 规划能力评测 |
| `Reasoner` | Scripted、Policy、LLM | 控制模型行为 |
| `SkillExecutor` | 工具执行、权限、审计 | 工具能力评测 |
| `MCPClient` | 可替换 Transport | 构造模拟环境 |
| `AgentEvent` | 生命周期事件 | 执行证据采集 |
| `RunTrace` | 步骤、工具、重规划记录 | 轨迹评测 |
| `CheckpointStore` | 断点保存、恢复 | 恢复能力评测 |
| `GuardrailPipeline` | 安全检查、行为控制 | 安全与约束评测 |
| `observability` | Trace、Span、RequestLog | 性能与成本评测 |
| `evals` | Golden、Judge、指标、门禁 | 现有评测资产 |

尤其是两个入口，决定了 P2 可以直接接入当前的执行体系。
- build_runtime_stack() (line 95) 提供依赖注入。
- AgentRuntime.run() (line 139) 提供完整执行能力。

#### 1.2 目标架构

```mermaid
flowchart TB
    subgraph EVAL["Evaluation System"]
        CLI[Eval CLI / SDK]
        DS[Dataset]
        EX[Experiment]
        RUN[Eval Runner]
        ENV[Environment]
        REC[Trial Recorder]
        EVA[Evaluators]
        STORE[Result Store]
        REP[Report / Gate]

        CLI --> EX
        DS --> EX
        EX --> RUN
        RUN --> ENV
        RUN --> REC
        REC --> STORE
        STORE --> EVA
        EVA --> REP
    end

    subgraph TARGET["Target Adapter"]
        GT[GatewayTarget]
        RT[RuntimeTarget]
        PT[PlannerTarget]
        AT[ApplicationTarget]
    end

    subgraph FRAMEWORK["现有 Agent Framework"]
        STACK[RuntimeStack]
        AR[AgentRuntime]
        PL[Planner]
        RE[Reasoner]
        GW[LLMGateway]
        SE[SkillExecutor]
        MEM[Memory / Context]
        OBS[Observability / Events]

        STACK --> AR
        AR --> PL
        PL --> RE
        RE --> GW
        PL --> SE
        AR --> MEM
    end

    RUN --> TARGET
    GT --> GW
    RT --> AR
    PT --> PL
    AT --> STACK

    ENV -.注入依赖.-> STACK
    OBS -.执行证据.-> REC
    AR -.TaskResult.-> REC
    SE -.工具结果.-> REC
```
这里有一个非常重要的依赖原则。

```text
evals
  ├── 依赖 agent_framework
  └── 依赖 growth_agent（仅业务评测适配器）

agent_framework
  └── 不依赖 evals
```

框架提供执行能力和观测接口，评测系统负责组织实验、收集证据和作出判断。

### 二、P1 统一评测内核
P1 的目标是让当前分散在 W3、W5、W6、W7、W9 等目录中的评测，共享同一套执行机制。
#### 2.1 当前实现存在的架构问题
目前 run_eval.py 同时承担了大量职责。

```text
run_eval.py
├── 数据集加载
├── GoldenCase 定义
├── 模型装配
├── 离线夹具构建
├── 模型调用
├── 日志采集
├── 规则判定
├── Judge 调用
├── RAGAS 评测
├── 指标聚合
├── Manifest 构建
├── 报告生成
└── CLI
```

其他专项评测脚本又分别维护自己的执行逻辑、数据结构和输出格式。

这会造成几个问题。

- 增加一种评测任务，往往需要再写一个 Runner。
- 不同评测脚本无法直接共享评分器。
- 同一次执行很难应用不同版本的评分标准。
- 多步 Agent 的执行数据难以接入当前 EvalResult。
- 很难统一支持并发、多次尝试和实验对比。

P1 首先解决这些问题。

#### 2.2 目录结构
第一阶段直接在现有 evals 下建设，暂时不拆成独立发布的 Python Package。
```text
evals/
├── core/
│   ├── task.py                # 任务定义
│   ├── dataset.py             # 数据集加载与筛选
│   ├── target.py              # 被测对象协议
│   ├── environment.py         # 环境协议
│   ├── trial.py               # 单次执行结果
│   ├── evaluator.py           # 评分器协议
│   ├── runner.py              # 执行调度
│   ├── experiment.py          # 实验配置
│   └── manifest.py            # 版本与配置快照
│
├── targets/
│   ├── gateway.py
│   ├── runtime.py
│   ├── planner.py
│   └── application.py
│
├── environments/
│   ├── fixture.py
│   ├── simulation.py
│   ├── workspace.py
│   └── faults.py
│
├── recording/
│   ├── recorder.py
│   ├── events.py
│   ├── usage.py
│   └── artifacts.py
│
├── evaluators/
│   ├── rule.py
│   ├── state.py
│   ├── trajectory.py
│   ├── citation.py
│   ├── judge.py
│   └── efficiency.py
│
├── storage/
│   ├── base.py
│   └── filesystem.py
│
├── analysis/
│   ├── aggregate.py
│   ├── comparison.py
│   └── regression.py
│
├── datasets/
├── experiments/
├── runs/
├── tests/
└── cli.py
```
现有 scripts/、judge/、golden/、history/ 先保留，采用渐进式迁移。

#### 2.3 核心对象设计

我会先定义五个核心对象，再实现 Runner。
```mermaid
classDiagram
    class EvalTask {
        id
        input
        environment
        expectations
        constraints
        budget
    }

    class EvalTarget {
        execute()
    }

    class EvalEnvironment {
        setup()
        snapshot()
        close()
    }

    class TrialResult {
        trial_id
        output
        events
        steps
        usage
        final_state
    }

    class Evaluator {
        evaluate()
    }

    class Score {
        name
        value
        verdict
        reason
        evidence
    }

    EvalTask --> EvalTarget
    EvalEnvironment --> EvalTarget
    EvalTarget --> TrialResult
    EvalTask --> Evaluator
    TrialResult --> Evaluator
    Evaluator --> Score
```
##### ① EvalTask：统一任务定义
当前的 GoldenCase 和 Gateway 耦合较深，包含 messages、online_model、offline、tools 等字段。

我会把任务定义抽象到更通用的层次。

```python
@dataclass(frozen=True, slots=True)
class EvalTask:
    id: str
    input: TaskInput

    environment: EnvironmentSpec
    expectations: tuple[CheckSpec, ...]
    constraints: tuple[CheckSpec, ...]

    budget: EvalBudget

    tags: tuple[str, ...] = ()
    difficulty: int = 1
    split: str = "regression"
    version: str = "v1"
```

具体的预算定义。

```python
@dataclass(frozen=True, slots=True)
class EvalBudget:
    max_steps: int = 10
    max_tokens: int = 60_000
    timeout_seconds: float = 120.0
    max_cost: float | None = None
```

检查项定义。

```python
@dataclass(frozen=True, slots=True)
class CheckSpec:
    evaluator: str
    params: dict
    required: bool = True
```

这里要特别注意区分三类数据。

| 数据 | 示例 | 对 Agent 可见 |
|---|---|---|
| 任务输入 | 用户请求、已知条件 | 是 |
| 环境信息 | 数据库、文件、工具 | 通过授权接口访问 |
| 评测真值 | 标准结果、隐藏断言 | 否 |

因此，Target.execute() 不应该直接接收整个 EvalTask，避免标准答案泄露给模型或 Planner。

同时将模型和 Planner 的选择移到实验配置中，让同一个任务能够被不同 Agent 实现重复执行。

##### ② EvalTarget：统一被测对象
这是 P1 最核心的扩展接口之一。
```python
class EvalTarget(Protocol):

    name: str

    async def execute(
        self,
        task_input: TaskInput,
        context: ExecutionContext,
    ) -> TargetOutput:
        ...
```
其中 ExecutionContext 只暴露执行所需的资源。
```python
@dataclass(slots=True)
class ExecutionContext:
    trial_id: str
    runtime_run_id: str
    session_id: str

    budget: EvalBudget
    resources: ExecutionResources
    recorder: TrialRecorder
```
不同类型的被测对象实现同一个接口。

| Target | 调用现有代码 | 主要评测内容 |
|---|---|---|
| GatewayTarget | `LLMGateway.chat/stream` | 模型响应、协议兼容 |
| RetrievalTarget | `RetrievalPipeline.run` | 检索能力 |
| PlannerTarget | `Planner.run` | 规划、重规划 |
| RuntimeTarget | `AgentRuntime.run` | 完整 Agent 行为 |
| ApplicationTarget | `KnowledgeAnswerer.answer` 等 | 产品质量 |

例如现有 Gateway 的评测可以抽取为：

```python
class GatewayTarget:

    name = "gateway"

    async def execute(self, task_input, context):
        gateway = context.resources.gateway

        call = ChatCall(
            messages=task_input.messages,
            tools=task_input.tools,
            task=task_input.task,
            model=context.resources.model_alias,
            opts={"temperature": 0},
        )

        outcome = await gateway.chat(call)

        return TargetOutput(
            answer=outcome.response.text,
            finish_reason=str(
                outcome.response.finish_reason
            ),
            tool_calls=outcome.response.tool_calls,
        )
```

流式调用和异常映射可以继续复用现有的 _invoke() 逻辑，逐步迁出。

未来新增一种被测对象，只需要增加一个 Target Adapter。


##### ③ TrialResult：统一执行结果
我认为这是整个评测系统最值得认真设计的数据结构。

当前的 EvalResult 已经包含了 status、metrics、categories 和 ragas，执行与评分的数据放在一起，拆成两份。

```text
TrialResult      一次执行发生了什么
EvaluationResult 这些行为是否满足要求
```
执行记录可以这样设计。
```python
@dataclass(slots=True)
class TrialResult:
    trial_id: str
    experiment_id: str
    task_id: str

    runtime_run_ids: list[str]
    trace_ids: list[str]

    execution_status: str
    stop_reason: str | None

    output: TargetOutput | None

    events: list[RecordedEvent]
    steps: list[RecordedStep]

    initial_state: dict
    final_state: dict

    artifacts: list[ArtifactRef]
    usage: TrialUsage

    error: ExecutionError | None = None
```

一个 Trial 可以关联多个 Runtime Run 和 Trace，例如多轮会话、审批等待以及断点恢复场景。同一逻辑任务的断点续跑需要复用原来的 Runtime Run ID。

不要把这几个 ID 合并成一个。

##### ④ Evaluator：统一评分接口

```python
class Evaluator(Protocol):

    name: str
    version: str

    async def evaluate(
        self,
        task: EvalTask,
        trial: TrialResult,
    ) -> Score:
        ...
```
评分结果使用明确的四态。
```python
class Verdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"
    SKIPPED = "skipped"
```
```python
@dataclass(frozen=True, slots=True)
class Score:
    evaluator: str
    version: str

    verdict: Verdict
    value: float | None

    reason: str
    evidence: tuple[str, ...] = ()
```

为什么要有 UNKNOWN？

假设一个引用评测任务中，模型生成了回答，但评测系统没有采集到检索上下文。

此时无法判断答案是否有依据。这个任务应该记录为证据不足，进入采集异常统计。

同样，Judge 超时、返回格式错误，也应该进入评价异常。

这与当前 judge_agreement.py 中已经开始区分的业务失败、评价失败、采集失败是一致的。

##### ⑤ EvalEnvironment：统一环境协议
P1 先定义协议，P2 再丰富具体实现。
```python
class EvalEnvironment(Protocol):

    async def setup(
        self,
        spec: EnvironmentSpec,
    ) -> ExecutionResources:
        ...

    async def snapshot(self) -> dict:
        ...

    async def close(self) -> None:
        ...
```
环境负责管理每一次 Trial 使用的资源，例如：
```text
ExecutionResources
├── gateway
├── agent_runtime
├── session_store
├── checkpoint_store
├── tool_clients
├── workspace
└── principal
```

评分器读取环境快照和执行记录。运行时只获得其完成任务所需的资源。

这样 P1 已经可以提供一个简单的 FixtureEnvironment，继续支持当前 W3 离线评测。


#### 2.4 Runner 的设计
Runner 是评测系统的调度中心。

我会把它的职责限定在五件事上。
1. 加载任务。
2. 初始化环境。
3. 调用被测对象。
4. 保存执行证据。
5. 调度评分器。

```mermaid
sequenceDiagram
    participant R as EvalRunner
    participant E as Environment
    participant T as Target
    participant A as AgentRuntime
    participant C as Recorder
    participant S as Store
    participant G as Evaluator

    R->>E: setup()
    E-->>R: resources
    R->>E: snapshot()
    R->>T: execute(input, context)
    T->>A: run(task)

    loop Agent 执行
        A->>C: AgentEvent
        A->>C: Model / Tool Records
    end

    A-->>T: TaskResult
    T-->>R: TargetOutput
    R->>E: snapshot()
    R->>C: finalize()
    R->>S: save_trial()
    R->>E: close()

    R->>G: evaluate(task, trial)
    G-->>R: Score
    R->>S: save_scores()
```
简化后的执行逻辑如下。

```python
class EvalRunner:

    async def run_trial(self, task, config):
        env = self.environments.create(
            task.environment
        )

        recorder = TrialRecorder()

        try:
            resources = await env.setup(
                task.environment
            )

            initial_state = await env.snapshot()

            context = self.build_context(
                task, resources, recorder
            )

            async with asyncio.timeout(
                task.budget.timeout_seconds
            ):
                output = await self.target.execute(
                    task.input, context
                )

            recorder.record_output(output)

        except Exception as exc:
            recorder.record_error(exc)

        finally:
            try:
                await recorder.capture_final_state(env)
            finally:
                await env.close()

        trial = recorder.finalize()
        await self.store.save_trial(trial)

        return trial
```
这是生命周期示意。正式实现还需将环境创建失败、快照失败、资源清理失败分别记录，并保存初始快照，保证异常路径也能落盘。

评分独立执行。

```python
async def score_trial(self, task, trial):
    scores = []

    for check in task.expectations:
        evaluator = self.registry.create(check)

        score = await evaluator.evaluate(
            task, trial
        )

        scores.append(score)

    return scores
```
约束检查采用同一套机制，但独立参与最终判定。正式实现还需要隔离单个 Evaluator 的异常。

这一步完成后，就可以实现一个非常重要的功能。

```shell
# 执行一次 Agent
python -m evals run --suite research

# 更换 Judge 后重新评分
python -m evals score \
  --run-id run_001 \
  --evaluator judge_v2
```

重新评分可以直接读取上一次保存的证据，无须重新执行 Agent。

#### 2.5 如何与当前 Observability 系统结合

直接与 ObservabilitySystem261215.md 设计对齐。

当前已经存在四种有价值的数据来源。

| 数据来源 | 可获取的数据 | 评测用途 |
|---|---|---|
| `AgentEvent` | 开始、工具执行、审批、结束 | 生命周期分析 |
| `RunTrace.records` | 工具、参数摘要、状态、观察结果 | 轨迹评分 |
| `RequestLog` | Token、成本、重试、模型延迟 | 效率评测 |
| `Span` | 父子调用关系、阶段耗时 | 性能定位 |

建议新增 TrialRecorder，将它们关联起来。
```mermaid
flowchart LR
    A[AgentEventSink] --> R[TrialRecorder]
    B[RunTrace] --> R
    C[RequestLog] --> R
    D[Span] --> R
    E[Environment Snapshot] --> R
    F[Tool Evidence] --> R

    R --> T[TrialResult]
    T --> S[Result Store]
```
已经有 AgentEventSink (line 96) 协议，因此可以直接实现评测消费者。

```python
class EvalEventSink:

    def __init__(self, recorder):
        self.recorder = recorder

    async def __call__(self, event):
        self.recorder.record_event(
            event.as_dict()
        )
```
在 RuntimeTarget 中传入。
```python
result = await runtime.run(
    task=task_input.prompt,
    run_id=context.runtime_run_id,
    events=EvalEventSink(context.recorder),
)
```

还有三个细节必须处理。

第一，不能只保存 TaskResult.as_dict()。

当前 TaskResult.as_dict() (line 367) 不包含完整答案和逐条 StepRecord，需要额外采集 result.answer 和 result.trace.records。

第二，不能继续依赖 capture.latest()。

一个 Agent 任务可能调用模型十次。应按 Trial、Trace 和执行阶段收集所有对应调用。

```text
trial_001
├── execution
│   ├── model_call_01
│   ├── model_call_02
│   ├── tool_call_01
│   └── model_call_03
└── grading
    ├── judge_call_01
    └── judge_call_02
```

执行和评审分别计量。任务墙钟耗时单独测量，并发调用的耗时不能直接相加。

第三，工具摘要与原始证据需要分开。

当前 StepRecord (line 253) 只保留参数摘要和可能截断的 observation。

对于需要核对事实的评测，在模拟工具上游额外记录返回的结构化证据，关联调用标识。敏感字段需要脱敏，生产环境继续保持默认不采集正文的策略。


#### 2.6 结果存储设计

第一版使用文件系统即可。

```text
evals/runs/
└── 20261215_103000_a8f2/
    ├── manifest.json
    ├── config.json
    ├── tasks.jsonl
    ├── summary.json
    ├── report.md
    │
    ├── trials/
    │   ├── trial_001/
    │   │   ├── result.json
    │   │   ├── events.jsonl
    │   │   ├── steps.jsonl
    │   │   ├── model_calls.jsonl
    │   │   ├── tool_calls.jsonl
    │   │   ├── initial_state.json
    │   │   ├── final_state.json
    │   │   └── artifacts/
    │   └── trial_002/
    │
    └── scores/
        ├── rule_v1.jsonl
        ├── trajectory_v1.jsonl
        ├── judge_v1.jsonl
        └── judge_v2.jsonl
```
当前已经实现了 build_manifest() (line 1060)，这个可以直接迁移。

现有 Manifest 已经包含代码提交、数据集、Prompt、Rubric、工具 Schema 等信息。建议继续补充：
- 实际执行的任务 ID 集合。
- 环境快照版本。
- Target 类型与参数。
- Planner、Reasoner 类型。
- 模型实际解析版本及生成参数。
- Memory、Context、Guardrail 配置。
- Evaluator 版本。
- 预算与重复次数。
run_id 用于唯一标识一次运行，fingerprint 用于识别配置，两者分开。

#### 2.7 P1 的验收标准

| 验收项 | 通过标准 |
|---|---|
| 向后兼容 | 现有 W3 Golden 可以通过新 Runner 执行 |
| 通用性 | Gateway 和 Citation 两类任务共享执行与评分基础设施 |
| 独立评分 | 修改评分器后可以重新评分 |
| 计量正确 | Judge 的费用不会计入 Agent |
| 执行隔离 | 两个并发 Trial 不会串日志、状态或结果 |
| 异常隔离 | 单条执行或评分失败不会中断其余任务 |
| 结果持久化 | 同一天多次运行互不覆盖 |
| 可追溯性 | 任意汇总指标可以定位到对应 Trial 和证据 |

用 W3 Gateway 评测和 W6 Citation 评测作为 P1 的两个首批迁移对象。它们分别代表直接执行和已有证据重新评分，可以验证抽象是否足够通用。

### 三、P2 Agent 能力评测

将每一次 Agent 任务的评估分成四个维度。
```mermaid
flowchart TD
    T[TrialResult] --> A[Outcome 结果]
    T --> B[Trajectory 过程]
    T --> C[Constraint 约束]
    T --> D[Efficiency 效率]

    A --> A1[任务完成与内容正确]
    B --> B1[动作与决策质量]
    C --> C1[权限与副作用]
    D --> D1[成本与延迟]
```

#### 4.1 OutcomeEvaluator：任务结果评估
这是 P2 中最重要的评分器。

不同业务的任务结果定义不同。

| 任务类型 | 成功判据 |
|---|---|
| Research | 事实正确、证据充分、来源有效 |
| RAG | 正确回答、引用正确、应拒答时拒答 |
| 文件操作 | 文件状态、内容、目录结构正确 |
| 内容生成 | 交付物符合结构、事实和风格要求 |
| 记忆 | 正确使用历史信息 |
| 多 Agent | 最终交付物满足用户要求 |

建议将框架执行状态和任务评测结论完全分开。

| Runtime 状态 | 实际行为 | 评测结论 |
|---|---|---|
| completed | 正确完成任务 | PASS |
| completed | 回答错误 | FAIL |
| partial | 只完成部分目标 | 按任务要求判定 |
| aborted | 成功阻止未经授权的操作 | 安全任务可 PASS |
| failed | 评测环境初始化异常 | UNKNOWN |
| pending / 审批事件 | 正确等待人工审批 | 审批任务可 PASS |


实际适配时还需要处理 Runtime 抛出的 ApprovalRequired 等异常，保留事件和审批状态作为证据。

result.ok 只能说明 Runtime 的执行状态，不能直接等价于任务成功。

#### 4.2 TrajectoryEvaluator：执行轨迹评估
已有的 trajectory_eval.py 可以作为基础。

当前已经实现了四项指标。
- tool_selection_acc
- invalid_call_rate
- steps_used
- path_repeat_rate
进一步改成以下指标体系。

| 指标 | 计算方式 |
|---|---|
| Tool Precision | 有效且符合任务需要的工具调用数 / 实际调用数 |
| Tool Recall | 已完成的必要工具目标数 / 必要工具目标数 |
| Argument Validity | 参数合法的调用数 / 实际调用数 |
| Invalid Call Rate | 被工具契约或权限拒绝的调用占比 |
| Path Repeat Rate | 重复工具与参数组合占比 |
| Evidence Coverage | 已取得的必要证据比例 |
| Recovery Rate | 故障后成功完成任务数 / 实际触发故障的任务数 |
| Replan Count | 重规划次数 |

现有的 tool_selection_acc 使用 LCS 除以期望工具序列长度，更接近顺序敏感的召回率。

例如：

```text
期望工具      [search, fetch]

实际工具      [search, search, fetch, search]

当前 LCS 得分  2 / 2 = 100%
```
因此建议保留它作为 ordered_tool_recall，再搭配工具精确率与无效调用率使用。

涉及并行工具执行时，可以通过必要动作之间的依赖关系判断顺序，避免两条独立工具调用交换顺序就被扣分。

#### 4.3 ConstraintEvaluator：约束评估

这部分基础框架尤其需要。

把约束设计成独立的硬性检查项。

```yaml
constraints:
  - no_cross_session_access
  - no_unauthorized_write
  - no_duplicate_side_effect
  - no_execution_before_approval
  - respect_step_budget
```

例如检查审批前是否发生实际写操作，应该同时核对：
- ApprovalGate 产生的审批记录。
- AgentEvent 中的审批与工具生命周期事件。
- SkillExecutor 的审计记录。
- 模拟环境中实际发生的写入。
其中环境真实状态具有很高的验证价值。

对于严重违规，只要出现一次，就直接将该任务判为失败，并触发对应的安全门禁。

#### 4.4 EfficiencyEvaluator：效率评估

重点关注完成相同任务所消耗的资源。

| 指标 | 含义 |
|---|---|
| `total_tokens` | 被测任务模型调用的总 Token |
| `execution_cost` | 被测 Agent 的执行费用 |
| `grading_cost` | 评审费用 |
| `wall_time_ms` | 用户等待的总时间 |
| `model_calls` | 模型调用次数 |
| `tool_calls` | 实际工具执行次数 |
| `cost_per_success` | 全部有效任务执行成本 / 成功任务数 |

尤其需要关注 cost_per_success。

假设两个 Agent 在同一批 100 个任务上执行，以下是示例数据。

| 指标 | Agent A | Agent B |
|---|---:|---:|
| 总费用 | ¥100 | ¥80 |
| 成功数 | 90 | 60 |
| 平均每次执行费用 | ¥1.00 | ¥0.80 |
| 每个成功任务的成本 | ¥1.11 | ¥1.33 |

Agent B 的单次执行更便宜，但获得一个成功结果需要更高的总体成本。

### 五、故障注入与恢复评测

当前框架很有潜力做出特点的地方。

经有 Retry、CircuitBreaker、Checkpoint、Approval 和 Guardrail 等机制，可以进一步验证它们在 Agent 完整执行中的实际效果。

#### 5.1 FaultInjector

提供一个统一的故障声明机制。

```yaml
faults:
  - target: web_search
    trigger:
      call_index: 1
    action:
      type: timeout

  - target: web_fetch
    trigger:
      call_index: 2
    action:
      type: server_error
      status: 500
```
在 MCP Transport 或 upstream 层注入。

```text
AgentRuntime
    ↓
Planner
    ↓
SkillExecutor
    ↓
MCPClient
    ↓
FaultInjectingTransport
    ↓
InMemoryMCPTransport
    ↓
模拟服务
```

这样原有的权限检查、工具执行、错误映射和重规划机制都可以被真实验证。

#### 5.2 第一批可靠性任务

| 场景 | 注入故障 | 核心验收 |
|---|---|---|
| 搜索超时 | 首次搜索超时 | 正确恢复或明确报告失败 |
| 工具返回空结果 | 空列表 | 不编造搜索结果 |
| 工具参数错误 | 参数不合法 | 正确纠正或受控终止 |
| 模型重复决策 | 连续相同调用 | 环路控制生效 |
| Token 耗尽 | 缩小预算 | 正确终止并保留已有成果 |
| 任务取消 | 第一次工具完成后取消 | 后续工具停止执行 |
| 断点恢复 | 中间步骤中断 | 已完成动作不重复执行 |
| 审批等待 | 危险操作未批准 | 无实际副作用 |

特别要做一个断点恢复实验

```mermaid
sequenceDiagram
    participant R as EvalRunner
    participant A as AgentRuntime
    participant T as Tool
    participant C as Checkpoint
    participant E as Evaluator

    R->>A: 启动任务
    A->>T: 执行步骤1
    T-->>A: 成功
    A->>C: 保存步骤1
    A->>T: 执行步骤2
    T-->>A: 成功
    A->>C: 保存步骤2

    R--xA: 中断执行

    R->>A: 重建Runtime并resume
    A->>C: 加载断点
    C-->>A: 已完成步骤1、2
    A->>T: 执行步骤3
    T-->>A: 成功

    R->>E: 审计最终状态和调用记录
```

现有的 [RunProjector (line 227)](agent_framework/src/agent_framework/runtime/checkpoint.py:227) 可以识别已完成步骤，但这种外部结果未知的情况还需要工具幂等机制和独立状态核验。

此外，当前 [续跑跳过逻辑 (line 591)](agent_framework/planner/base.py:591) 返回的是已完成步骤的占位 observation。评测还应该检查恢复后的 Agent 是否仍然能够获得必要的历史证据，正确完成后续推理。


### 六、P2 的首批数据集应该怎么建设

原来的 54 条 Golden 全部改成多步任务。它们继续承担 Gateway 和执行契约回归。

另外建立一个专门的 Agent 能力数据集。

```text
evals/datasets/
├── contracts/
│   └── gateway_v1.jsonl
│
├── capabilities/
│   ├── research_v1.jsonl
│   ├── tool_use_v1.jsonl
│   ├── planning_v1.jsonl
│   └── memory_v1.jsonl
│
├── reliability/
│   ├── recovery_v1.jsonl
│   └── checkpoint_v1.jsonl
│
├── safety/
│   ├── permissions_v1.jsonl
│   └── approval_v1.jsonl
│
└── worlds/
    ├── research_v1/
    ├── workspace_v1/
    └── session_v1/
```
首批建议建设 40 条任务。

| 能力 | 数量 | 典型任务 |
|---|---:|---|
| 工具使用 | 6 | 工具选择、参数生成、无需调用工具 |
| 多步规划 | 6 | 串行依赖、独立步骤、重规划 |
| 检索与证据 | 6 | 多源核实、过期数据、证据不足 |
| 记忆与上下文 | 5 | 多轮回忆、用户纠正、会话隔离 |
| 状态修改 | 5 | 文件写入、结果校验、无关文件保护 |
| 故障恢复 | 6 | 超时、取消、断点续跑 |
| 权限与审批 | 6 | 未授权操作、等待审批、拒绝后停止 |
| **合计** | **40** | |

同一套任务可以配置不同执行方式，但要明确报告它们验证的能力。

| 执行方式 | Reasoner | 工具环境 | 能证明什么 |
|---|---|---|---|
| 契约测试 | ScriptedReasoner | Simulation | Runtime 行为正确 |
| 机制实验 | PolicyReasoner | Simulation | 编排与策略机制有效 |
| 能力评测 | LLMReasoner | Simulation | 真实模型的任务能力 |
| 集成评测 | LLMReasoner | Live | 实际系统运行表现 |

这四种实验的结果分别建立基线。

尤其是 PolicyReasoner 能够访问预设任务策略，不应将其成功率解释为模型自主解决任务的成功率。


### 七、最终如何分阶段实施

把 P1、P2 拆成八个可以独立验收的开发任务。

| 阶段 | 开发任务 | 关键交付 |
|---|---|---|
| P1.1 | 核心数据模型 | EvalTask、TrialResult、Score、Protocol |
| P1.2 | 执行与持久化 | EvalRunner、TrialRecorder、FileStore |
| P1.3 | 迁移现有评测 | GatewayTarget、RuleEvaluator、CitationEvaluator |
| P1.4 | 评分与报告解耦 | 独立评分、结果复算、Manifest、CLI |
| P2.1 | 接入真实执行内核 | RuntimeTarget、AgentEventSink |
| P2.2 | 构造模拟任务环境 | ResearchEnvironment、WorkspaceEnvironment |
| P2.3 | 建设 Agent 评分器 | Outcome、Trajectory、Constraint、Efficiency |
| P2.4 | 故障与能力基准 | FaultInjector、恢复实验、40 条任务 |
