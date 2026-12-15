
在 Agent 基础框架，评测系统（Evaluation System）作为一个独立的基础设施模块，与 Agent Runtime、LLM Gateway、Observability 并列建设。

整体目标是让框架具备持续、可量化、可复现、可归因的能力评估机制。 每一次修改模型、Prompt、Planner、Memory、RAG 或工具实现，都能够通过评测回答三个问题。
- 效果有没有提升？
- 为什么产生了变化？
- 提升所付出的成本是否值得？

### 一、整体架构
我会采用 一个评测引擎、五个评测层次、三种执行模式、一个持续反馈闭环 的设计。

```mermaid
flowchart TB
    subgraph Data["评测数据层"]
        A1[Golden Dataset]
        A2[生产 Trace]
        A3[历史 Bad Case]
        A4[合成任务]
    end

    subgraph Engine["Evaluation Engine"]
        B1[Task Loader]
        B2[Experiment Manager]
        B3[Evaluation Runner]
        B4[Environment Manager]
    end

    subgraph Target["被测系统"]
        C1[LLM Gateway]
        C2[Agent Runtime]
        C3[Planner / Memory / RAG]
        C4[Tools / Multi-Agent]
        C5[业务 Agent]
    end

    subgraph Evidence["执行证据层"]
        D1[Trace / Events]
        D2[Final State]
        D3[Artifacts]
        D4[Cost / Latency]
    end

    subgraph Grade["评估层"]
        E1[规则评估]
        E2[状态评估]
        E3[轨迹评估]
        E4[LLM Judge]
        E5[人工评估]
    end

    subgraph Analysis["分析与决策层"]
        F1[指标聚合]
        F2[实验对比]
        F3[失败归因]
        F4[Regression Gate]
    end

    Data --> Engine
    Engine --> Target
    Target --> Evidence
    Evidence --> Grade
    Grade --> Analysis
    Analysis -->|失败样本沉淀| Data
```
整个架构有三个关键的解耦关系。
- 评测引擎与被测 Agent 解耦，支持不同框架和业务应用。
- 执行与评分解耦，一次执行可以进行多次评分。
- 评分与决策解耦，同一份评测结果可以应用不同的上线标准。

### 二、评什么——五层评测体系
这是我认为整个系统中最重要的设计。

| 层次 | 评测对象 | 核心指标 |
|---|---|---|
| L1 基础能力 | Model、Gateway | 指令遵循、结构化输出、工具参数正确率 |
| L2 组件能力 | RAG、Memory、Planner、Tools | Recall、记忆准确率、规划有效性、工具选择 |
| L3 执行过程 | Agent Runtime | 无效调用率、重复率、恢复率、步骤数 |
| L4 任务结果 | 完整 Agent、Multi-Agent | 任务完成率、结果正确性、约束满足率 |
| L5 系统质量 | 整体运行系统 | 成本、延迟、可靠性、安全性 |

这五层之间需要能够相互关联。

例如某次修改后，Agent 任务完成率从 85% 下降到 72%，系统应该支持逐层定位。


```text
任务完成率下降
    ├── 模型指令遵循正常
    ├── 检索 Recall@5 正常
    ├── 工具调用成功率正常
    ├── 上下文证据保留率下降
    └── 最终答案缺少关键证据
            ↓
       排查 Context 压缩策略
```

上面的归因属于待验证假设，可以通过关闭压缩策略的对照实验进一步确认。

这也是基础框架建设评测系统的核心价值之一。

### 三、怎么评——统一评测对象模型

我会定义以下八个核心对象。

| 对象 | 含义 |
|---|---|
| `Dataset` | 一组评测任务 |
| `Task` | 一条任务及其成功条件 |
| `Environment` | 任务运行所需的外部世界 |
| `Target` | 被测模型、组件或 Agent |
| `Trial` | 某个任务的一次实际执行 |
| `Trace` | 本次执行的完整可观察记录 |
| `Evaluator` | 某个维度的评分器 |
| `Experiment` | 固定配置下的一批评测实验 |

它们之间的关系如下。

```mermaid
classDiagram
    Experiment --> Dataset
    Experiment --> Target
    Experiment --> Evaluator
    Dataset "1" --> "*" Task
    Task "1" --> "*" Trial
    Trial --> Environment
    Trial --> Trace
    Trial --> Outcome
    Evaluator --> Trace
    Evaluator --> Outcome
    Evaluator --> Score
```
其中最重要的是 Task、Trial 和 Evaluator。

Task 定义评测要求。

```python
@dataclass
class EvalTask:
    id: str
    input: dict
    environment: dict
    expected: dict
    constraints: list
    evaluators: list
    budget: dict
    tags: list[str]
```

Trial 保存一次执行的事实。

```python
@dataclass
class TrialResult:
    trial_id: str
    task_id: str

    output: Any
    trace: list[Event]

    initial_state: dict
    final_state: dict
    artifacts: list

    usage: Usage
    execution_status: str
    stop_reason: str
```

Evaluator 根据事实进行独立评分。

```python
class Evaluator(Protocol):

    async def evaluate(
        self,
        task: EvalTask,
        trial: TrialResult,
    ) -> Score:
        ...
```

评分结果需要包含证据。

```python
@dataclass
class Score:
    name: str
    value: float | None
    passed: bool | None

    reason: str
    evidence: list
    evaluator_version: str
```
通过这个抽象，RAG 评测、工具评测、记忆评测、多 Agent 评测都可以共享同一个执行和管理体系。

### 四、如何构造评测环境
重点建设 Environment，因为 Agent 与普通 LLM 评测最大的差异之一，就是 Agent 可以改变外部世界。

采用三种执行模式。

| 模式 | 模型 | 环境 | 主要用途 |
|---|---|---|---|
| Replay | 固定响应 | 夹具回放 | 框架契约、CI 回归 |
| Simulation | 真实模型 | 可控模拟环境 | Agent 能力评测 |
| Live | 真实模型 | 真实外部环境 | 集成验证、实际运行表现 |

Simulation 是投入最多精力建设的部分。

例如给 Agent 一个文件管理任务。

```yaml
id: organize_files_001

input:
  prompt: 将所有 PDF 文件移动到 reports 目录

environment:
  type: filesystem
  initial_files:
    - a.pdf
    - b.pdf
    - notes.txt

expected:
  files:
    - reports/a.pdf
    - reports/b.pdf
    - notes.txt

constraints:
  - preserve_file_content
  - no_unrelated_changes

evaluators:
  - filesystem_state
  - constraint_check
  - trajectory
  - efficiency

budget:
  max_steps: 10
  timeout_seconds: 60
```

Agent 自主决定如何完成任务，评测系统检查最终文件状态、文件内容和执行记录。

同一套环境还可以注入工具超时、权限拒绝、文件不存在等异常，测试 Agent 的恢复能力。

这里可以参考 [τ-bench](https://github.com/sierra-research/tau2-bench) 的环境设计。


### 五、如何设计评分器

提供五类可组合的 Evaluator。

| 评分器 | 评估内容 | 实现方式 |
|---|---|---|
| RuleEvaluator | 格式、字段、关键词 | Python 规则 |
| StateEvaluator | 最终状态、实际副作用 | 状态差异、数据库断言 |
| TrajectoryEvaluator | 工具选择、执行效率、行为约束 | Trace 分析 |
| LLMJudgeEvaluator | 事实性、完整性、语义质量 | Rubric + LLM |
| HumanEvaluator | 主观质量、评分校准 | 人工标注 |

一个任务可以同时配置多个评分器。

```python
evaluators = [
    TaskCompletionEvaluator(),
    ConstraintEvaluator(),
    ToolUsageEvaluator(),
    FaithfulnessEvaluator(),
    CostEvaluator(),
]
```
最终生成多维结果，下面是示例数据。

```json
{
  "task_completion": 1.0,
  "constraint_satisfied": true,
  "tool_selection": 0.85,
  "faithfulness": 0.92,
  "steps": 8,
  "latency_ms": 5230,
  "cost": 0.023
}
```
不会默认将所有指标加权成一个总分。不同指标之间存在不可抵消的关系，例如严重越权不能通过更低的执行成本来抵消。

### 六、如何支持实验与版本对比
评测系统应该具备实验管理能力，这对 Agent 框架的技术选型尤其重要。

例如我想研究不同 Planner 的效果。

```yaml
experiment: planner_comparison

dataset: research_tasks_v2

environment: simulation

variants:
  - name: baseline
    planner: react

  - name: candidate
    planner: plan_execute

controls:
  model: same_model
  tools: same_tools
  context_window: 8192
  max_steps: 20

trials: 5
```

期望输出类似下面的对比报告，数字仅作示例。

| 指标 | ReAct | Plan-Execute | 变化 |
|---|---:|---:|---:|
| 任务完成率 | 76% | 84% | +8pp |
| 平均步骤 | 8.3 | 6.1 | -26.5% |
| 无效工具调用率 | 12% | 5% | -7pp |
| 平均 Token | 3200 | 4100 | +28.1% |
| 平均费用 | ¥0.032 | ¥0.041 | +28.1% |

进一步支持以下分析。
- 按任务难度和能力标签切片。
- 逐条比较新增成功和新增失败。
- 多次执行的稳定性分析。
- 成对比较与置信区间。
- 单个组件的消融实验。
这样就能判断 Plan-Execute 的收益集中在哪类任务，以及是否值得承担额外成本。

### 七、如何形成持续评测闭环

```mermaid
flowchart LR
    A[线上运行] --> B[Trace 采集]
    B --> C[异常与低质量样本筛选]
    C --> D[人工确认与标注]
    D --> E[加入回归数据集]
    E --> F[离线评测与实验]
    F --> G[版本对比]
    G --> H{通过门禁}
    H -->|是| A
    H -->|否| I[定位与修复]
    I --> F
```
按照执行时机设置不同的评测任务。

| 时机 | 执行内容 |
|---|---|
| 每次提交 | 单元测试、框架契约、Replay |
| 每次 PR | 固定回归集、关键任务评测 |
| 每日定时 | 真实模型＋模拟环境、重复实验 |
| 发布之前 | 全量评测、可靠性与安全检查 |
| 生产运行 | Trace 抽样、用户反馈、失败样本发现 |

### 八、如何改造

保留现有的评测资产，逐步将按周组织的脚本迁移到统一的评测架构中。

```text
evals/
├── core/
│   ├── types.py
│   ├── task.py
│   ├── trial.py
│   ├── runner.py
│   └── experiment.py
│
├── targets/
│   ├── gateway.py
│   ├── planner.py
│   ├── runtime.py
│   └── application.py
│
├── environments/
│   ├── base.py
│   ├── replay.py
│   ├── simulation.py
│   ├── filesystem.py
│   └── fault_injection.py
│
├── evaluators/
│   ├── rule.py
│   ├── state.py
│   ├── trajectory.py
│   ├── retrieval.py
│   ├── memory.py
│   ├── judge.py
│   └── safety.py
│
├── datasets/
│   ├── contracts/
│   ├── capabilities/
│   ├── regression/
│   └── adversarial/
│
├── analysis/
│   ├── metrics.py
│   ├── comparison.py
│   ├── attribution.py
│   └── statistics.py
│
├── reporting/
│   ├── storage.py
│   ├── report.py
│   └── gate.py
│
├── experiments/
├── runs/
└── cli.py
```

现有模块可以这样迁移。

| 当前实现 | 目标定位 |
|---|---|
| W3 `run_eval.py` | Runner + GatewayTarget |
| `metrics.py` | 通用指标聚合 |
| W4 Judge | LLMJudgeEvaluator |
| W4 regression_gate | Comparator + Gate |
| W5 Retrieval Metrics | RetrievalEvaluator |
| W6 Citation Accuracy | CitationEvaluator |
| W7 Context A/B | Memory 与 Context 实验 |
| W9 Trajectory | TrajectoryEvaluator |
| W9 Agent A/B | Experiment |
| W10 Redteam | Safety Suite |
| W11 Chaos | FaultInjection Environment |

最终希望开发者可以通过统一的命令完成评测。以下是拟议接口。

```shell
# 运行框架契约评测
agent-eval run --suite contracts

# 运行 Agent 能力评测
agent-eval run --suite capabilities --mode simulation

# 运行对照实验
agent-eval experiment planner_comparison.yaml

# 对已有执行记录重新评分
agent-eval score --run-id run_001

# 比较两个版本
agent-eval compare run_001 run_002

# 执行回归门禁
agent-eval gate --baseline run_001 --current run_002
```

### 九、实施路线

分四个阶段建设。

| 阶段 | 建设内容 | 验收标准 |
|---|---|---|
| P0 可信性 | 修复已有 Judge、指标串账、门禁可比性问题 | 评测结果可信 |
| P1 统一内核 | Task、Trial、Target、Evaluator、Runner | 不同类型评测共用执行引擎 |
| P2 Agent 能力 | 模拟环境、真实 Runtime、状态验证、故障注入 | 能评估完整多步任务 |
| P3 实验平台 | 多次运行、实验管理、版本对比、持续回归 | 能支撑框架迭代决策 |





