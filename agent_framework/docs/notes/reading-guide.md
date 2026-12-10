# 文档阅读总览（W3–W12）

> 面向：打开 `docs/w3/` 到 `docs/w12/` 有 76 份文档、不知道从哪读起的人。
> 每份文档末尾都有「阅读顺序 N/M」编号块与上下篇链接，本文是它们的全局索引与阅读路线。
> 编号规则：**W3–W12 统一为「每个 `wN` 目录独立从 01 编号」**；有子目录的（w4/cases、w7/design、w11/incidents）子目录编号续接父目录之后。
> 设计动机（为什么这样设计）集中在 `../w3/eval-design-rationale-05.md`；本文只负责"按什么顺序读、读的时候注意什么"。
> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`（域内纲领）→ 落地路线 `desgin/eval-evolution-design.md`（P0–P3）→ 目标态 `desgin/OpenTelemetry.md`；**当前代码事实唯一入口**是 `docs/notes/w3-w4-call-chains.md`。下文标注「按 W3/W4 当时版本」的行号与命令输出用于理解结构，不要直接套到当前代码上。

## 一、W3 / W4 阅读路线

W3/W4 几乎没改业务代码：`packages/agent_framework/` 只多了 `exporters/langfuse.py` 和几个 span，其余 2000+ 行全在 `evals/` 下。它们不是新的一层，而是 W1/W2 那套运行时数据的**消费方**。

> **历史任务书的定位**：`w3-tasks-01.md` / `w4-tasks-01.md`（以及各周的 `wN-tasks-01.md`）是当时的**执行清单与骨架代码**，用来交代「那周要做什么」，不是当前实现说明；`cases/` 三篇是当时的实测案例，`doc/` 两篇是深入解析。要照着改代码，先读 `docs/notes/w3-w4-call-chains.md`。

- 设计思路（六条，回答"为什么每个 `if` 这么写"）：`../w3/eval-design-rationale-05.md`
- 指标口径真相源：`../w3/metric-spec-02.md`、`../w4/metric-spec-ragas-03.md`
- 契约真相源：`../architecture.md`

### 1.1 编号清单（W3 5 篇 / W4 9 篇）

**W3**（01–05）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w3/w3-tasks-01.md` | 总纲：W3 执行清单 |
| 02 | `docs/w3/metric-spec-02.md` | 指标口径：分子 / 分母 / 数据来源 |
| 03 | `docs/adr/adr-w3-eval-scope-03.md` | ADR：评测分档与可复现性 |
| 04 | `docs/adr/adr-w3-trace-backend-04.md` | ADR：trace 后端与隐私边界 |
| 05 | `docs/w3/eval-design-rationale-05.md` | 六条设计思路（W3 收口，承上启下） |

**W4**（01–09）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w4/w4-tasks-01.md` | 总纲：W4 执行清单 |
| 02 | `docs/adr/adr-w4-judge-design-02.md` | ADR：Judge 设计 |
| 03 | `docs/w4/metric-spec-ragas-03.md` | RAGAS 三指标口径 |
| 04 | `docs/adr/adr-w4-gate-threshold-04.md` | ADR：回归门禁阈值 |
| 05 | `docs/w4/root-cause-playbook-05.md` | 四层归因手册（四层决策树） |
| 06 | `docs/w4/cases/case-1-06.md` | 案例 1：RAGAS 指标结构性为 0 |
| 07 | `docs/w4/cases/case-2-07.md` | 案例 2：一个 p95 混了四种调用形态 |
| 08 | `docs/w4/cases/case-3-08.md` | 案例 3：同一个错误码两处判定相反 |
| 09 | `docs/w4/w3-w4-eval-rationale-09.md` | 理论依据与文献溯源（收尾） |

### 1.2 阅读顺序（别从 `run_eval.py` 第 1 行开始）

`run_eval.py` 现有 **1446 行**（W3 当时是 1121 行），其中 `print_table` / `render_markdown` / 各种 `_fmt_*` 占了近一半——那是渲染，不是逻辑；P0 之后又多了 `build_manifest()` / `prompt_snapshot()` 两处版本绑定。

| 步 | 文件 : 行 | 看什么 | 为什么排在这 | 预计 |
|---|---|---|---|---|
| 1 | `evals/metrics.py:44` `:60` `:123` `:168` `:194` | `CaseStatus` / `CaseMetrics` / `RagasScores` / `EvalResult` / `TaskMetrics` | 后面所有脚本都在填这五样。先建立"字段 → 口径"的印象 | 20min |
| 2 | `docs/w3/metric-spec-02.md` | 每个指标的**分子、分母、数据来源** | 代码里每个 `if` 的依据都在这里；先文档后代码会快一个数量级 | 15min |
| 3 | `run_eval.py:327 evaluate` → `:253 check` → `:533 _result` | 一条 case 的完整生命周期：跑 → 判 → 装 | 这三个函数读完，1121 行就只剩壳子 | 25min |
| 4 | `run_eval.py:591 run_offline` → `:627 run_online` → `:898 snapshot` | 从 1 条扩到全量 54 条，以及落盘 | 先懂单条，再懂批次，最后懂持久化 | 15min |
| 5 | `judge/rubric.py:83` → `judge/llm_judge.py:70` `:94` `:182` `:288` → `judge/ragas_metrics.py:152` `:188` `:207` `:231` | 评分器与三指标：`Rubric` → `Judge` 协议 → `LLMJudge` / `HeuristicJudge` → 三指标 | W4 的核心。字段依赖第 1 步，读不懂就回去补 | 40min |
| 6 | `regression_gate.py:63` `:85` `:149` → `attribute_failure.py:50` `:124` | 相对阈值、四层归因 | 消费端。看不懂数据结构就看不懂策略 | 25min |
| 7 | `tracing.py:74` `:107` `:136` → `exporters/langfuse.py:49` | 协议与实现分离 | 独立模块，不影响主线，最后看 | 15min |
| 8 | `docs/w3/eval-design-rationale-05.md` | 六条设计思路的收束复盘 | 读完前 7 步再看设计动机，才不会停留在口号 | 20min |

> 上表行号按 W3/W4 **当时版本**保留，用来理解当时的结构分层；**当前符号位置以 `docs/notes/w3-w4-call-chains.md` §7 索引为准**（例：`check` 现为 `run_eval.py:308`、`snapshot` 为 `:1144`、`build_manifest` 为 `:1060`、`regression_gate.py::evaluate` 为 `:183`）。改代码前先用该索引对一次，别照着旧行号跳。

**如果只有半小时**：只做第 1、2 步，再跑一次 §1.3 的第一条命令。先有"字段 → 口径 → 落盘"的印象，再读 `run_eval.py` 就不会迷路。

### 1.3 跟一条数据走（三条命令，都已实测）

```bash
# ① 单条：看它怎么从 json 变成 EvalResult（实测 0.19s，1 passed）
uv run python evals/scripts/w3/run_eval.py --only gold-c01 --no-write

# ② 故意让这条 case 失败，验证"单条失败不中断整批"（实测跑全量 54 条，5.46s）
uv run python evals/scripts/w3/run_eval.py --break-case gold-c01 --no-write

# ③ 对最新快照做四层归因（无参数时自动取 evals/history 最新一期）
uv run python evals/scripts/w4/attribute_failure.py
```

第 ① 条的输出值得逐字读：`cost 0.000000`、`quality 块 null`、提示语写着"只说明执行管道通，不代表模型质量"。
**这句提示就是 W3 的立场**——离线档证明的是管线，不是能力。看到 `quality` 全 `null` 时不该怀疑代码错了，该去看是不是没配 key。

两处实测差异，提前知道能省一次自我怀疑：

- ② **会跑全批，不是只跑那一条**（`--break-case` 是"注入一条失败"，不是"只跑这条"）。P0 之后默认只跑 `split=regression` 的 **50 条**，实测输出 `50 条：passed 45 / failed 1 / interrupted 0 / skipped 4 → success_rate 97.8%`（加 `--include-holdout` 才是 54 条）——那个 `failed 1` 就是你注入的，断言的是"整批仍跑完"。旧文档里的 `54 条 / 98.0%` 是 P0 之前的数字。
- ③ 当前 `2026-W47` 快照本身 0 失败，输出是 **"本期没有失败，无需归因"**。这不是跑错了，是没东西可归因。想看真实归因，把 ② 的 `--no-write` 去掉再跑一次让它落盘，然后重跑 ③；或直接对着失败 case 调 `attribute_result()`（`attribute_failure.py:304`）。

### 1.4 三处容易读错的地方

1. **`evaluate()` 返回 `tuple[EvalResult, JudgeResult | None]`**，judge 结果**不进** `EvalResult`。
   因为它聚合方式不同（`mean_overall`，`llm_judge.py:310` 只对评成的样本求均值），且是另一个维度的观测。
   想找 judge 分数却去翻 `EvalResult` 的字段，会以为没实现。

2. **`_contexts()`（`run_eval.py:393`）对两种引用分叉处理，只有 `repo` 能产出 context。**

   | `kind` | 处理 | 结果 |
   |---|---|---|
   | `repo` | 读仓库内文件正文，**截前 6000 字符** | 有 context |
   | `url` | 直接返回 `None`，丢弃 | 无 context |

   丢弃 URL 的理由写在 docstring 里：`"https://modelcontextprotocol.io/specification"` 的实词是
   `https/modelcontextprotocol/io/specification`，任何答案都不会命中，faithfulness 会恒为 0，
   而读者会以为"模型在编造"。截 6000 字符的理由同样实在：整篇进词面判定会把 faithfulness 顶满，
   因为 context 越大越容易命中——6000 字符约等于一次检索返回的前几个 chunk。

   实际数据：`golden_v1.jsonl` 54 条里 **11 条**带 `references`，共 12 个条目（`url` 3 个、`repo` 9 个）。
   9 个 `repo` 全部指向存在文件，且几乎都是 `docs/architecture.md`——**本项目的架构文档**。

   **一处交叉验证**：11 条带引用的 case 里，`gold-c01` 和 `gold-a03` 只有 `url`（被丢弃）→ context 为空
   → `RagasScores` 全 `None` → 不进均值。11 − 2 = **9**，正好等于输出里的 `RAGAS（9 条）`。
   对得上，说明 `None` 语义不是纸面约定，而是在真实数据上生效的。

3. **离线档的 RAGAS 三个数字是夹具指纹，不是质量信号。**

   这条原来容易被误读成"模型在编造"，实际因果链是这样的：

   ```
   golden 的 model="fixture"
     → run_offline 取 offline.fixture.case = "text_basic"
     → 夹具固定答复："MCP 协议最新进展：新增了工具注解与异步任务支持。"
     → 无论问什么（gold-r05 问的是"主流 LLM 评测方法"），答案都是这一句
     → 拿去比 docs/architecture.md 的正文，必然不重合
     → faithfulness 0.0、relevancy 0.0543
   ```

   `relevancy` 不是 0 而是 0.0543，只是因为"MCP 协议"和问题里的少量字有偶然的 bigram 重合。
   **所以这三个数字现在一个都不能对外引用**——它们测的是夹具和 context 的巧合，与检索准不准、模型好不好都无关。
   等 W5 把 context 换成真实 chunk、并且在线档跑一次，才有讨论价值。

   顺带这也是 **Recall@K 目前算不出来**的原因：`references` 是"这个问题出自哪份文档"（`repo`/`url` 锚点），
   不是"这个问题该命中哪个 chunk"。没有 `query → chunk_id` 的标注，Recall / MRR / nDCG 都没有分母。

### 1.5 读完后应该能回答的五个问题

1. `success_rate` 的分母里为什么没有 `interrupted`？如果上游抖了 20 条，你该先看什么？
2. 为什么 `CaseMetrics` 从 json 读字段时给默认值而不是抛 `KeyError`？
3. `faithfulness = None` 和 `faithfulness = 0.0` 在报告里怎么区分？为什么这个区分很重要？
4. 门禁里 `judge_score` 为什么是 `required=False`？去掉会怎样？
5. 归因结果是 `UNKNOWN` 时，下一步动作是什么？（提示：不是"改提示词试试"）

答不上来就回到 `../w3/eval-design-rationale-05.md` §2 对应小节；五题都通，W3/W4 的代码你已经能改了。

### 1.6 W3/W4 相关文档

| 文档 | 内容 |
|---|---|
| `docs/w3/w3-tasks-01.md` | W1–W2 交付物与 W3 的接缝表 |
| `docs/w3/metric-spec-02.md` | 指标口径：分子 / 分母 / 数据来源 |
| `docs/w3/eval-design-rationale-05.md` | 六条设计思路（设计动机真相源） |
| `docs/adr/adr-w3-eval-scope-03.md` | 为什么评测只做这些，不做什么 |
| `docs/adr/adr-w3-trace-backend-04.md` | 为什么协议与实现分离、默认 Noop |
| `docs/w4/metric-spec-ragas-03.md` | RAGAS 三指标口径与 `None` 语义 |
| `docs/adr/adr-w4-judge-design-02.md` | Judge 为什么走 gateway、为什么钉 alias |
| `docs/adr/adr-w4-gate-threshold-04.md` | 相对阈值与 `min_absolute` 的取值依据 |
| `docs/w4/root-cause-playbook-05.md` | 四层归因的实操手册 |
| `docs/w4/cases/case-{1,2,3}.md` | 「现象 → 根因 → 量化改进」三篇案例 |
| `docs/notes/llm-gateway-chat.md` | 上游：`LLMGateway.chat()` 逐行注释（读评测前建议先看这个；W13 后 span 名已改为 `gen_ai.chat`，文首有现状注） |
| `docs/notes/w3-w4-call-chains.md` | **评测链路当前代码事实唯一入口**：W3 批量 → 单条 `evaluate` → W4 三条链路 → `make eval`；含 P0 之后的 manifest / split / 三类失败分列 |
| `docs/adr/adr-w13-runtime-observability-01.md` | **W13 运行时观测决策**：四级 Span 命名取代 `llm.call`、agent loop 接进 HTTP、C1–C10 合规结论 |
| `docs/adr/adr-w14-framework-boundary-01.md` | **W14 框架/产品边界决策**：业务语义归 `apps/*`，框架只给机制；`AgentRuntime` 可注入三件套、`/v1/agent/tasks` 长任务复用队列；C1–C10 合规结论 |
| `desgin/Observability & Eval.md` | **上位纲领**：域内红线、判分口径、裁决顺序、设计合规检查 |
| `desgin/eval-evolution-design.md` | 评测演进路线 P0–P3、现状盘点与验收（§9.4 记 W13 边界） |
| `desgin/OpenTelemetry.md` | 目标态架构与引入检查单；**四级 Span 语义 / Events / 采样 / 批量已在轻量 Span 上落地**，OTel SDK / Collector / W3C / spanmetrics 仍未引入 |
| `ops/RUNBOOK.md` §9 | 一分钟自检：改完代码先跑这个 |

## 二、W5–W12 编号清单

### W5 · 生产 RAG I（8 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w5/w5-tasks-01.md` | 总纲：五日骨架与 Gate 5 |
| 02 | `docs/w5/plan-review-course-outline-gap-02.md` | 范围评审：课程大纲 vs 12 周计划 |
| 03 | `docs/adr/adr-w5-retrieval-stack-03.md` | ADR：检索栈与「默认关」 |
| 04 | `docs/w5/rag-mvp-reuse-assessment-04.md` | 复用评估（两份 plan 的前置） |
| 05 | `docs/w5/rag-mvp-refactor-plan-05.md` | 采纳路线：改造+桥接 |
| 06 | `docs/w5/rag-mvp-copy-plan-06.md` | 未采纳路线：复制算法（对照） |
| 07 | `docs/w5/rag-ab-report-07.md` | 六档 A/B 数据 |
| 08 | `docs/w5/case-1-retrieval-punctuation-token-08.md` | 案例：标点 token 劫持问句 |

### W6 · 生产 RAG II（4 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w6/w6-tasks-01.md` | 总纲 |
| 02 | `docs/adr/adr-w6-knowledge-governance-02.md` | ADR：知识资产四决策 |
| 03 | `docs/w6/rag-tuning-checklist-03.md` | 实操：全链路排查手册 |
| 04 | `docs/w6/w6-acceptance-04.md` | Gate 6 验收 |

### W7 · 上下文与记忆（13 份，含 design 子目录）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w7/w7-tasks-01.md` | 总纲 |
| 02 | `docs/w7/memory-vs-knowledge-02.md` | 边界判据 |
| 03 | `docs/w7/context-budget-spec-03.md` | 规格：上下文预算 |
| 04 | `docs/w7/how-to-use-04.md` | 实操（注意：基于被取代的精简版口径） |
| 05 | `docs/w7/context-cost-ab-05.md` | A/B 报告（历史快照） |
| 06 | `docs/w7/w7-acceptance-06.md` | Gate 7 验收（历史快照） |
| 07 | `docs/w7/answer-memory-flow-07.md` | 两条链路与失败语义（部分历史） |
| 08 | `docs/w7/design/memory-08.md` | 设计总纲 |
| 09 | `docs/w7/design/memory_long-09.md` | 设计：长期六表 |
| 10 | `docs/w7/design/memory_short-10.md` | 设计：短期四结构 |
| 11 | `docs/w7/design/memory_apply-11.md` | 设计：7 个接入时机 |
| 12 | `docs/w7/design/memory_evl-12.md` | 设计：评估闭环 |
| 13 | `docs/w7/design/implementation-gap-analysis-13.md` | **最新状态唯一入口**（先读设计再读它） |

### W8 · Skills 与 MCP（7 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w8/w8-tasks-01.md` | 总纲 |
| 02 | `docs/w8/skill-spec-02.md` | 规格：Skill 六层契约 |
| 03 | `docs/adr/adr-w8-mcp-boundary-03.md` | ADR-001：MCP 传输边界 |
| 04 | `docs/adr/adr-w8-record-replay-04.md` | ADR-002：离线回放 |
| 05 | `docs/adr/adr-w8-action-runtime-05.md` | ADR-003：受控执行 |
| 06 | `docs/w8/tool_use-06.md` | 背景科普（孤儿文档） |
| 07 | `docs/w8/w8-acceptance-07.md` | Gate 8 验收 |

### W9 · 规划与多智能体（8 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w9/w9-tasks-01.md` | 总纲 |
| 02 | `docs/adr/adr-w9-planner-choice-02.md` | ADR-001：编排范式选型（兼口径） |
| 03 | `docs/adr/adr-w9-multi-agent-03.md` | ADR-002：何时拆多 Agent |
| 04 | `docs/adr/adr-w9-langgraph-dependency-04.md` | ADR-003：langgraph 做可选 extra |
| 05 | `docs/w9/langgraph-vs-inhouse-05.md` | 调研：自研 vs LangGraph |
| 06 | `docs/w9/w9-acceptance-06.md` | Gate 9 验收 |
| 07 | `docs/w9/single-vs-multi-ab-07.md` | A/B：差异归因到记忆机制 |
| 08 | `docs/w9/a2a-notes-08.md` | A2A 认知笔记 |

### W10 · 内容/安全/上线（3 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w10/w10-tasks-01.md` | 总纲 |
| 02 | `docs/w10/threat-model-02.md` | 规格：威胁模型 |
| 03 | `docs/w10/w10-acceptance-03.md` | Gate 10 验收 |

### W11 · 生产硬化（12 份，含 incidents 子目录）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w11/w11-tasks-01.md` | 总纲（Gate 11 即本周清单） |
| 02 | `docs/w11/slo-spec-02.md` | 规格：SLO 口径 |
| 03 | `docs/w11/chaos-report-03.md` | 报告 D2：混沌演练 |
| 04 | `docs/w11/reliability-report-04.md` | 报告 D3：可靠性 |
| 05 | `docs/w11/asset-versions-05.md` | 报告 D5：资产与开关 |
| 06 | `docs/w11/dod-self-assessment-06.md` | 自检：DoD 九条 |
| 07 | `docs/w11/incidents/README-07.md` | 事故索引（子目录入口） |
| 08 | `docs/w11/incidents/incident-1-08.md` | 事故 1：互相指认 500 |
| 09 | `docs/w11/incidents/incident-2-09.md` | 事故 2：封皮流进标题 |
| 10 | `docs/w11/incidents/incident-3-10.md` | 事故 3：AUTH_MODE 没生效 |
| 11 | `docs/w11/incidents/incident-4-11.md` | 事故 4：parse_api_keys 静默跳过 |
| 12 | `docs/w11/incidents/incident-5-12.md` | 事故 5：演练假绿 |

### W12 · 框架提取与面试（7 份）

| 序 | 文件 | 角色 |
|---|---|---|
| 01 | `docs/w12/w12-tasks-01.md` | 总纲 |
| 02 | `docs/w12/framework-api-02.md` | 速查：公共面 13 符号 |
| 03 | `docs/w12/prompt-release-03.md` | 治理：prompt 发布闸门与血缘台账 |
| 04 | `docs/w12/frontier-notes-04.md` | 笔记：前沿与归属 |
| 05 | `docs/w12/interview-prep-05.md` | 面试：JD 逐条提纲 |
| 06 | `docs/w12/decision-matrix-06.md` | 全局索引：12 周取舍总表 |
| 07 | `docs/w12/evidence-index-07.md` | 全局索引：证据包（含过时链接，以 06 为准） |

## 三、统一的阅读逻辑

**先分层，再按顺序**：`desgin/` 三份是「应然」（纲领 / 落地路线 / 目标态），`docs/notes/w3-w4-call-chains.md` 是「评测链路当前代码事实」，运行时观测的当前事实见 `docs/adr/adr-w13-runtime-observability-01.md` 与 `desgin/OpenTelemetry.md` §0 状态表，`docs/w3`、`docs/w4`、`docs/adr` 其余是「历史决策与设计动机」。读 W3/W4 时若发现行号、路径或命令输出与当前代码对不上，属正常——历史文档按当时版本保留，以调用链笔记为准；口径冲突时以上位纲领为准。历史验收文案里的 `llm.call` / `request` / `task.step` 是 W2/W3 当时的名字，当前实现名见 `semantics.py`（`LEGACY_NAMES` 只给读旧报告用）。

`总纲 → 规格/口径 → ADR 决策动机 → 实操手册/调研 → 验收 → 案例/报告/索引 → 设计思路复盘`。

- **先读每周的 `wN-tasks-01.md`**：它给出五日骨架和被拆解的下游文档，其余文档都是各 Day 的展开。
- **ADR 覆写任务书的判断时，以 ADR 为准**。典型：W5「提升≥10%」被 ADR §4 改成 R@1/MRR；W6「ACL 在重排后过滤」被 ADR D4 改成「精排之前」；W9「模型只拿 2 个」被 ADR-001 §6 改成 3 个。
- **历史快照要带时间戳读**：W7 的 `docs/w7/how-to-use-04.md`、`docs/w7/context-cost-ab-05.md`、`docs/w7/w7-acceptance-06.md`、`docs/w7/answer-memory-flow-07.md` 都基于生产切换前的精简版，当前状态以 `docs/w7/design/implementation-gap-analysis-13.md` 为准。
- **子目录编号续接父目录**：w7/design 从 08 接在根目录 07 之后；w11/incidents 从 07 接在根目录 06 之后。这样每个 `wN` 目录（含子目录）构成一个连续的阅读链。
- **设计与导航分离**：`../w3/eval-design-rationale-05.md` 回答"为什么这么设计"，本文回答"按什么顺序读"。W3/W4 的设计动机不要再到本文找，W5–W12 的逐篇"为什么排这里"写在各文档末尾的编号块里。

## 四、数量对照

| 范围 | 份数 | 编号方式 | 导航 |
|---|---|---|---|
| W3 | 5 | 独立 01–05（ADR 仍按周内序位编号） | 本文 §一.1 |
| W4 | 9 | 独立 01–09，`cases/` 子目录续接 | 本文 §一.1 |
| W5 / W6 / W7 / W8 / W9 / W10 / W11 / W12 | 8 + 4 + 13 + 7 + 8 + 3 + 12 + 7 = 62 | 每周独立 01 起，子目录续接 | 本文 §二 |
| **合计** | **76** | 全部为「每周独立 + 子目录续接」 | — |
