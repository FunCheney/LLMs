# 通用 Agent 底座可观测与评测体系设计（Observability & Eval）

> **定位**：本文是同目录 `design.md` §6「可观测性、评估与安全护栏」的展开，是「可观测 + 评测」这一域的**顶层设计与唯一约束源**。

> **效力**：域内所有专项设计、ADR、评测脚本、门禁与告警规则必须与本文一致；冲突时以本文为准，先修订下位文档，再改实现。

> **不重复**：目标态可观测架构见 `OpenTelemetry.md`，评测落地路线见 `eval-evolution-design.md`。本文只定义不变量、分层、判分口径与裁决规则，不写部署架构、配置面与阶段成果。

核心思路：**全链路树状埋点 + 过程与结果双轨评估 + 线上问题回流闭环**。

与传统微服务或单次大模型调用不同，Agent 具有非确定性、多轮循环和外部环境交互三个特点。因此可观测必须还原每一步的**决策因果**（为什么这么想、调了什么工具、卡在哪里、花了多少成本），评测必须同时覆盖**最终结果**与**中间轨迹**，且两者共用同一套 Trace 作为证据。

---

## 1. 目标与边界

### 1.1 必须回答的三组问题

| 主体 | 问题 | 由谁回答 |
|---|---|---|
| 可观测 | 一次请求内部发生了什么？每一步的输入、决策、耗时、成本、失败原因是什么？ | 树状 Trace + `RequestLog` |
| 评测 | 改了底座逻辑或 Prompt 后，效果变好还是变差？差在哪一层？ | 规则判据 + LLM-as-a-Judge + 回归门禁 |
| 闭环 | 线上发现的问题，能否变成一条可复现、可回归、能证明「不再复发」的样本？ | Data Flywheel |

### 1.2 边界（当前明确不做）

- **不为未出现的跨进程排障需求提前引入 OpenTelemetry**。语义对齐 OTel GenAI 规范，但实现路径不绑定；当前用轻量 `Span` + `TracePipeline` + `LangfuseExporter`，引入条件与检查单由 `OpenTelemetry.md` 承接。本文 §3.1 的运行时观测已按四级树落地，但 §10 检查单未触发，Collector / W3C 传播仍属目标态。
- **不重建评测框架**。`run_eval.py` / `regression_gate.py` / `llm_judge.py` 是唯一判分实现，新增能力以资产和包装脚本外置，不塞进框架内核。
- **不追求统计显著性、不造反馈信号**。样本量不足时只提示风险；没有真实用户反馈渠道前，相关数据一律标注为「自用 / 演练」，反馈信号显式记 `unavailable`。

---

## 2. 文档层级与效力

| 层级 | 载体 | 职责 | 不得写什么 |
|---|---|---|---|
| L0 | `design.md` | 框架六层总架构，§6 提出本域的原始要求 | 不展开判分口径 |
| **L1** | **本文** | **域内纲领：不变量、分层、判分口径、裁决顺序、合规检查** | 不写部署细节、配置面、阶段成果、实施日期 |
| L2 | `OpenTelemetry.md` | 目标态可观测架构（OTel + Langfuse）与引入条件 | 不改判分口径，不定义评测流程 |
| L2 | `eval-evolution-design.md` | 评测演进路线（P0–P3）、现状盘点与验收定义 | 不改写本文红线，只引用 |
| L3 | 实现层：`observability.py` / `tracing.py` / `exporters/` / `evals/` / `ops/` / `Makefile` / 每期评测报告 | 落地与留痕 | 不与 L1 冲突，不私自新增口径 |
| L3 | 文档层：`docs/notes/w3-w4-call-chains.md`（当前代码事实唯一入口）、`docs/notes/reading-guide.md`（阅读导航）、`docs/w3` / `docs/w4` / `docs/adr`（历史决策与设计动机） | 让 L1 / L2 与代码可对照 | 历史文档的行号与命令输出按当时版本保留，不冒充当前实现；冲突时以 L1 为准 |

**层级规则**

1. 下位设计不得改变 L1 的分层结构、判分口径与红线；需要改变时，先改本文，再同步全部 L2 / L3。
2. 新增能力先判归属：可观测架构 → `OpenTelemetry.md`；评测流程与资产 → `eval-evolution-design.md`；两者都够不上、又要动口径 → 回到本文。
3. L2 不复制 L1 红线，只写「见本文 §4」；避免多份文档各写一套相近但不一致的约束。
4. 裁决顺序：**本文 > 专项设计 > ADR > 实现 > 单期评测报告**。单次报告的数字不能反过来修改判据。

---

## 3. 总体模型（唯一结构）

### 3.0 域内总体架构

下图是**当前域的逻辑架构**，节点标注了对应代码入口，可沿箭头直接读实现。两个平面（线上可观测 / 离线评测）通过资产层连接；虚线是尚未启用的目标态旁路，由 `OpenTelemetry.md` 的检查单裁决。

```mermaid
flowchart TB
    subgraph ON["线上 · 可观测（§3.1）"]
        direction TB
        REQ["用户请求"] --> LOOP["Agent Loop / LLMClient<br/>routes_agent.py · llm/client.py"]
        LOOP --> SPAN["四级 span 树<br/>agent.run / agent.step / gen_ai.chat / tool.execute"]
        LOOP --> LOG["emit(RequestLog) 结构化日志<br/>observability.py"]
        SPAN --> EXP["_safe_export → TracePipeline → TraceExporter<br/>tracing.py / exporters/pipeline.py · langfuse.py"]
        LOG --> SLO["工程 SLO<br/>ops/slo.py"]
        EXP --> STORE["Trace / 日志存储<br/>缺 key → NoopExporter"]
    end

    subgraph AS["资产层 · 版本钉死（§5）"]
        direction TB
        GOLD["golden_v1.jsonl<br/>split / expect / 血缘"]
        PROMPT["prompts/ · LINEAGE.md<br/>PromptRegistry"]
        RUBRIC["rubric.py · calibration/<br/>锚点与权重"]
        MANI["run manifest<br/>六类版本 + commit"]
        HIST["evals/history/<br/>eval.json / md / manifest.json"]
        GOLD ~~~ PROMPT ~~~ RUBRIC ~~~ MANI ~~~ HIST
    end

    subgraph EV["离线 · 评测（§3.2–3.3 / §5）"]
        direction TB
        RUN["run_eval.py::_run()"] --> CHK["check() 规则判据<br/>+ LLMJudge 语义评分"]
        CHK --> REP["snapshot() / render_markdown()<br/>逐例结果 · 三类失败分列"]
        REP --> GATE["regression_gate.py<br/>对比 baseline → 四分判定"]
        GATE --> DEC["人工决定是否发布"]
    end

    subgraph FLY["回流 · Data Flywheel（§3.4）"]
        direction TB
        BAD["失败请求 / 异常 Trace"] --> CAND["候选样本导出（不带正文）"]
        CAND --> REVIEW["人工核验 + 失败类型标注"]
    end

    STORE -.->|失败 Trace| BAD
    SLO -.->|质量信号| BAD
    REVIEW -->|核验后入集| GOLD
    GOLD --> RUN
    PROMPT --> RUN
    RUBRIC --> CHK
    MANI --> RUN
    RUN --> MANI
    REP --> HIST
    HIST -.->|下一期 baseline| GATE

    TGT["目标态旁路：OTel Collector + Langfuse<br/>见 OpenTelemetry.md，检查单触发才启用"]
    EXP -.->|可选切换| TGT
    TGT -.->|不替换判分口径| RUN
```

### 3.1 树状追踪数据模型

一次用户请求建模为层级树，所有耗时与成本向根节点聚合。**Session 是分组维度，不单独成 Span**；语义层级对齐 OTel GenAI 的四级规范（`agent.run` / `agent.step.{index}` / `gen_ai.chat` / `tool.execute.{name}`，见 `OpenTelemetry.md` §3.1）。**四级命名已是当前实现**（ADR-W13-01）：`server/middleware.py` 开 root、`planner/` 每轮开 step、`llm/client.py` 开 generation（重试一次仍一个 Span）、`skills/executor.py` 开 tool。旧名 `llm.call` 只存在于历史文档与旧报告，兼容映射集中在 `semantics.LEGACY_NAMES`；**语义属性与 Span 名只有 `semantics.py` 一份表**（R3），新增字段先补表再改埋点。run 级聚合写进 root span 属性，不发第二条结构化日志，避免 `ops/slo.py` 重复计数。

| 层级 | 职责与核心字段 | 关键观测指标 |
|---|---|---|
| Session（容器维度） | 跨多轮对话的顶层分组：`session_id` / `user_id` / `tenant_id`，挂在 Root Span 属性上 | 多轮留存、会话总成本、满意度 |
| Run / Trace（单次执行） | 一次完整任务执行树：`trace_id`、任务状态、`finish_reason`（completed / max_steps / interrupted / error） | 端到端延迟、总步数、是否触发护栏 |
| Step / Turn（推理步） | Agent Loop 中每轮「思考—行动—观察」：`step_index`、状态快照 `checkpoint_id` | 单步耗时、状态版本、无效重试与死循环 |
| LLM Span（模型调用） | 每次模型请求快照：输入消息、System Prompt 版本、模型名、推理过程、输出、Tool Calls | 首字延迟（TTFT）、总耗时、输入/输出 Token、预估费用 |
| Tool / Retrieval Span | 每次工具执行或 RAG 检索：工具名、入参、出参、报错堆栈、命中文档分数 | 工具成功率、外部接口耗时、超时/重试次数 |

配套机制（均已在 `exporters/pipeline.py` 落地）：生命周期钩子零侵入埋点、`export()` 只入队立即返回的有界队列 + 后台批量导出、导出前脱敏、**按整条 trace 的尾部采样**（错误与慢请求 100% 保留，其余按 `trace_sample_ratio` 用 `sha256(trace_id)` 确定性抽样，绝不断树）、`trace_id` 与 `state.checkpoint_id` 绑定以支持从任意中间步骤离线回放（当前用 `trace_id:turn` 作逻辑回放点）。Collector 侧的脱敏 / 保留期 / spanmetrics 仍属 `OpenTelemetry.md` 目标态。

**单次请求的采集时序**（对着 `llm/client.py` → `tracing.py` → `observability.py` → `exporters/langfuse.py` 读）：

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户/API
    participant M as middleware.py
    participant C as llm/client.py
    participant V as observability.py contextvar
    participant T as tracing.py span
    participant P as exporters/pipeline.py
    participant E as exporters/langfuse.py
    participant S as 日志与 ops/slo.py

    U->>M: 请求进入（request_scope / trace_scope / run_scope 设 ID 与主体维度）
    M->>T: async with span("agent.run", kind=agent) 开 root
    T->>V: current_trace_id() / current_span_id()
    V-->>T: 生成 Span，set span_id_var（嵌套自动成四级树）
    M->>C: 路由 → agent loop / gateway.chat()
    C->>T: async with span("gen_ai.chat", kind=generation, ...)
    C->>C: 一次真实 HTTP / 流式调用（重试一次一个 span）
    C->>T: add_event("gen_ai.first_token")（流式首 token）
    C->>V: emit(RequestLog(...))
    V->>V: 统一补 trace_id / span_id / prompt_versions
    V-->>S: JSON 结构化日志（sort_keys）
    C-->>T: 退出 generation span（正常或异常）
    M-->>T: 退出 root span，写 agent.finish_reason
    T->>T: finally：算 latency_ms、reset contextvar、记 error 类型
    T->>P: _safe_export([span])（异常兜住，不影响主流程）
    P->>P: 按 trace_id 缓冲整树；root 到达时按 status/latency 决定保留
    P-->>E: 后台批量 export（缺 key → NoopExporter）
    E->>E: _sanitize(capture=False) → 只留 {len, sha256[:8]}
    M-->>U: 返回回答
    Note over S,P: RequestLog → 可用性 / 首 token p95 / 单任务成本；<br/>Span 树 → 单次排障下钻；采样只按整条 trace
```

要点：`emit()` 与 `span()` 是**并行的两条出口**，共用同一组 contextvar；`emit()` 统一补齐 `trace_id` / `span_id` / `prompt_versions`，调用方不各自读 contextvar——这是 R3「语义口径唯一」在代码里的落点，`semantics.py` 则是属性名的唯一表。`_safe_export()` 兜住所有导出异常、`TracePipeline.export()` 只入队不等待网络，是 R2「观测不侵入主链路」的两个落点；`add_event()` 无当前 span 时静默跳过，护栏链路不必为了打事件而依赖 span 对象。

### 3.2 评测三层维度

| 层 | 维度 | 判据 |
|---|---|---|
| 最终结果（Outcome） | 任务完成率、事实忠实度（Groundedness / Faithfulness）、合规与安全性 | 机械判据 + Rubric Judge |
| 执行轨迹（Trajectory） | 工具选择与参数准确率、路径效率（实际步数 / 最优步数）、自我纠错能力（Self-Correction） | 以确定性断言为主 |
| 工程性能（System） | P50 / P95 端到端延迟、单任务 Token 消耗与成本 | `ops/slo.py`，与质量信号分开统计 |

### 3.3 混合裁判引擎（按优先级）

1. **确定性规则断言**：JSON Schema、必须调用的工具序列、步数上限、状态码、正则。速度快、零成本、100% 稳定——**能判的一律先用它**。
2. **基于评分量规的 LLM 裁判**：只用于开放式回答与推理合理性等真正需要语义判断的维度；结构化 Rubric 定义各维度权重、1/3/5 分锚点与扣分边界，证据不足时输出「无法判断」而非硬打分。
3. **仿真环境与 Mock 工具**：离线批量评测用确定性 Mock 替代写操作接口（发邮件、扣款、改库），保证可重复且无副作用。

### 3.4 闭环工作流（Data Flywheel）

```mermaid
flowchart LR
    A["线上失败请求<br/>工具报错 / 超步数 / 人工拒绝"] --> B["候选样本导出<br/>只带 trace_id 与引用 id，不带正文"]
    B --> C{"人工核验"}
    C -->|不通过：丢弃| A
    C -->|通过：标注失败类型 + 绑定来源 Trace| D["版本化样本集<br/>regression / holdout 隔离"]
    D --> E["run_eval 批量评测<br/>规则判据 + Judge + run manifest"]
    E --> F["逐例报告<br/>业务 / 评价 / 采集三类分列"]
    F --> G["回归四分判定"]
    G -->|业务退化| H["发布阻塞 → 人工决定"]
    G -->|评分波动| I["给出均值与波动区间，不阻塞"]
    G -->|评价失败 / 采集缺失| J["修评测器 / 补采集"]
    H --> K["线上抽样评分 + 四信号<br/>反馈 / 评分 / 覆盖率 / 失败数"]
    I --> K
    J -.->|重跑评测| E
    K -.->|发现新的失败| A
```

三条硬边界：

- **导出链路只产出候选样本**，必须人工核验后才入集；线上输入默认不采正文（沿用 `exporters/langfuse.py` 的脱敏口径），需要正文必须显式授权。
- **评测链路复用 `run_eval.py`**，manifest 是报告的一等字段，不是另起一个脚本。
- **只有「业务退化」触发发布阻塞**；评分波动、评价失败、采集缺失属于评测系统自身问题，修评测器而不是改 Prompt。

---

## 4. 不变量（红线）

以下十条跨所有设计与实现有效，任何 L2 / L3 变更都不得绕过。

| # | 红线 | 违反的典型表现 |
|---|---|---|
| R1 | **内核极简、能力外置**：新增能力以资产和脚本形式接入 | 把评测逻辑写进 `agent_framework` 内核 |
| R2 | **观测不侵入主链路**：零侵入埋点、异步非阻塞、缺 key 降级为 Noop、正文默认不采集 | 导出超时拖慢请求；正文无授权落盘 |
| R3 | **语义口径唯一**：Span 属性映射表（`semantics.py`，设计口径在 `OpenTelemetry.md` §3.1）与判据定义只有一份，新增字段先补表再改埋点 | 多个服务各写一套 `langfuse.*` / 各自的评分锚 |
| R4 | **规则能判的不用模型**：参数、格式、状态码、单位、容差先走确定性检查 | 用 LLM 判断 JSON 是否合法 |
| R5 | **评价失败不是业务失败**：解析失败、采集缺 span、样本读不到单独分列 | 把 4 条解析失败读成「质量退化」 |
| R6 | **校准集与验收集不混用**：按 case 而非标注行切分、按难度与有无引用分层、冻结后只跑一次 | 看着验证集结果再改一版 Rubric |
| R7 | **小样本只提示风险**：写出重复运行的波动区间，不下「显著改善 / 退化」结论 | 用 24 条标注宣称 Judge 达标 |
| R8 | **版本必须钉死**：数据集、模型 alias、prompt、Judge Rubric、工具 schema 任一变化，旧基线即不可比 | 报告说「下降 4 分」却看不出换了模型还是换了集 |
| R9 | **自动检查只提供证据**：发布与否由人决定，门禁红色是「请解释」而非「自动回滚」 | 用调门槛的方式让变红的门禁变绿 |
| R10 | **离线自洽不等于线上质量**：离线档判据锚在 fixture，只证明管道能工作 | 把离线通过率当成线上满意度 |

补充：语义对齐 OTel GenAI，但**实现不绑定 OTel**；是否引入由 `OpenTelemetry.md` 的检查单裁决，且评测闭环就绪是前置条件。

---

## 5. 判分与发布口径（唯一真相源）

- **唯一实现**：`run_eval.py`（跑分）、`regression_gate.py`（判定）、`llm_judge.py` + `rubric.py`（语义评分）。目标态的 Collector / Langfuse 只负责采集、治理与派生指标，**判分口径不因引入 OTel 而改变**。
- **每次评测必须产出**：统一 `run manifest`（dataset@version + sha256、model alias、prompt_versions、judge alias + rubric digest、工具 schema 版本、commit、配置指纹，且不含时间戳以保证可复现）、逐例结果、三类失败分列、回归四分判定。旧报告缺字段时给默认值，读旧报告不得报错。
- **样本资产约定**：`expect` 只写可机械判定项，语义判断归 Judge；每条带 `split`（`regression` / `holdout`）、`source_trace_id`、`failure_type`、`verified`；日常回归与独立验收集物理隔离，holdout 默认不参与日常回归。
- **Prompt 发布**：内容寻址版本（`id@version#digest`）+ 发布闸门；A/B 对照中若 Judge 分辨不出差异，结论必须是 `inconclusive`（换仪器），不得当作 `pass`。
- **回归四分判定**：

| 判定 | 含义 | 处置 |
|---|---|---|
| 业务退化 | 排除噪声后指标确实变差 | 触发发布阻塞，人工决定是否上线 |
| 评分波动 | 同配置重复运行的正常噪声 | 给出均值与波动区间，不阻塞 |
| 评价失败 | Judge 解析失败、评测器报错 | 修评测器，不计入业务指标 |
| 采集缺失 | 缺 span、样本读不到、无引用证据 | 补采集，报告单列，不折算成低分 |

- **SLO 与质量信号分账**：工程 SLO（可用性 / 首 token p95 / 单任务成本）与线上质量四信号（反馈 / 评分 / 覆盖率 / 失败数）分别统计，不得混算；「评分升而覆盖率降」不得判定为质量改善。未接入的反馈信号显式标 `unavailable`。

---

## 6. 设计合规检查（Design Contract）

任何新增或修改 L2 / L3 设计，进入评审前必须逐条回答下表。**回答不了就先补设计，不要先写代码。**

| # | 检查项 | 必须回答的问题 |
|---|---|---|
| C1 | 归属 | 属于哪份 L2？是否越界改了 L1 的分层或口径？ |
| C2 | 变量控制 | 对照集是否固定？是否一次只变一个因素？ |
| C3 | 版本 | manifest 字段是否齐？旧基线是否仍可比？变化是否需要重建基线？ |
| C4 | 判据 | 能确定性判的是否已用规则？Judge 是否只用于语义维度？ |
| C5 | 失败分类 | 报告是否分列业务 / 评价 / 采集？评价失败会不会误触发发布阻塞？ |
| C6 | 样本 | 是否带血缘与失败类型？回归集与验收集是否隔离？样本量是否支撑结论措辞？ |
| C7 | 隐私 | 正文是否默认不采集？需要正文是否走显式授权？ |
| C8 | 降级 | 观测或评测链路故障时，主链路是否不受影响？降级路径是什么？ |
| C9 | 证据 | 输出是证据还是自动决策？发布责任人是谁？ |
| C10 | 冲突 | 与 §4 哪条红线冲突？若冲突，是否已先修订本文并同步全部下位文档？ |

**冲突处理**：发现实现与本文不一致时，先定位是「实现错了」还是「本文该改」。前者修实现；后者必须走「改本文 → 同步 L2 → 同步 L3 → 重跑受影响评测」的完整链路，禁止只改下位文档或只在报告里加注解。

---

## 7. 实施分工与阅读路径

### 7.1 稳定入口

| 本文章节 | 现有实现落点 |
|---|---|
| §3.1 树状追踪 | `semantics.py`（唯一口径表）、`observability.py`（`RequestLog` / contextvar / `run_scope`）、`tracing.py`（`Span` / `SpanEvent` / `TraceExporter` / `add_event`）、`exporters/pipeline.py`（采样与批量）、`exporters/langfuse.py`（语义映射）、`server/middleware.py`（root）、`server/agent_runtime.py` + `server/routes_agent.py`（loop 宿主）、`planner/`（step）、`llm/client.py`（generation）、`skills/executor.py`（tool）；契约证据 `packages/agent_framework/tests/w13/` |
| §3.2–3.3 评测与裁判 | `evals/golden/`、`evals/judge/rubric.py`、`llm_judge.py`、`evals/scripts/w3/run_eval.py` |
| §3.4 / §5 闭环与判定 | `evals/scripts/w4/regression_gate.py`、`judge_agreement.py`、`ops/slo.py`、`ops/alerts.yml` |
| §5 版本与发布 | `prompts/`（`PromptRegistry` / `LINEAGE.md`）、`evals/scripts/w12/prompt_promote.py`、`evals/history/` |

**注意：这是三条独立的 make 命令，不是一条调用栈**——`run_eval.py` 落盘报告后结束，`make gate` 与 `make judge-agreement` 各自再读报告。读代码时按下面的流程图分段进文件：

```mermaid
flowchart TD
    subgraph E1["① 评测：make run-eval / run-eval-judge WEEK=..."]
        direction TB
        A["run_eval.py::_run()"] --> B["load_cases(golden_v1.jsonl)"]
        B --> C["默认过滤 split=holdout<br/>50 条；--include-holdout 才 54 条"]
        C --> D["run_offline() 逐例执行"]
        D --> E["check(observation, expect)<br/>+ _check_log() 规则判据"]
        D -.->|--judge| F["evaluate() → llm_judge.py → rubric.py<br/>语义评分"]
        E --> G["metrics：judge_samples 只计解析成功条目"]
        F --> G
        G --> H["build_manifest()<br/>结果算完后钉版本，写进报告"]
        H --> I["snapshot() / render_markdown()"]
        I --> J["evals/history/<br/>eval.json · w3-eval.md · manifest.json"]
    end

    subgraph E2["② 门禁：make gate（独立命令）"]
        direction TB
        K["regression_gate.py::load_metrics()"] --> L["evaluate(current, baseline)"]
        L --> M{"四分判定"}
        M -->|业务退化| N["发布阻塞 → 人工决定"]
        M -->|评分波动| O["给均值与波动区间，不阻塞"]
        M -->|评价失败| P["修评测器，不计入业务指标"]
        M -->|采集缺失| Q["补采集，报告单列"]
    end

    subgraph E3["③ 一致性：make judge-agreement（独立命令）"]
        direction TB
        R["judge_agreement.py::evaluate_rows()"] --> S["qwk / 名义 kappa / spearman / MAE<br/>+ 业务 / 评价 / 采集三类分列"]
    end

    J -.->|当前一期 + baseline.json| K
    J -.->|标注对比| R
    J -.->|make baseline-snapshot 重建基线| K
```

对应红线：`check()` 先于 `LLMJudge` 是 R4；`judge_samples` 只计解析成功是 R5；`build_manifest()` 是 R8；门禁只提供证据是 R9。

### 7.2 两份专项设计的分工

- **落地路线**：`eval-evolution-design.md` 的 P0–P3 承接「版本可复现 → 样本闭环 → Judge 可信度 → 在线质量与自动回归」。顺序是硬约束：先钉版本，才有可归因的样本与评分；反过来做只会得到一堆无法解释的线上数字。
- **目标态架构**：`OpenTelemetry.md` 定义 OTel + Langfuse 的四级 Span 树、Collector 治理与接入面，并给出引入检查单。检查单未触发前不实施；触发后也不得替换 §5 的判分口径。**注意区分两件事**：四级 Span 命名与语义属性属于本文 §3.1，已在轻量 Span 上落地（ADR-W13-01）；OTel SDK / Collector / W3C 传播属于引入检查单裁决的目标态，本次没有做。

### 7.3 域内阅读顺序

1. 本文 §2（层级）→ §4（红线）→ §6（合规检查）：先知道什么不能做、什么必须回答。
2. 按图读代码：§3.0 架构图定位模块边界 → §3.1 采集时序图跟一次请求 → §7.1 评测流程图跟三条 make 命令 → §3.4 闭环图看回流。先确认哪些能力已经存在，避免重造。
3. 按任务选一份 L2：做评测流程读 `eval-evolution-design.md`，做可观测架构读 `OpenTelemetry.md`；读后者前先看 `tracing.py`、`exporters/pipeline.py` 与 `exporters/langfuse.py` 的模块头，否则会误以为项目欠一整套可观测系统。
   要动手改代码时先落到 L3 文档层：评测链路的当前脚本 / 函数 / 命令 / 产物看 `docs/notes/w3-w4-call-chains.md`，运行时观测的当前事实看 `docs/adr/adr-w13-runtime-observability-01.md` 与 `OpenTelemetry.md` §0 状态表；`docs/notes/reading-guide.md` 给编号链与常见误读，`docs/w3`、`docs/w4`、`docs/adr` 其余只回答「当时为什么这么定」。
4. 动手前用 §6 检查单过一遍；发现与红线冲突，回到本文。

> 本文描述的是**应然**，不记录实施进度、阶段成果与版本迭代；实现与专项设计变化时，只需检查是否触碰 §4 红线与 §5 口径。
