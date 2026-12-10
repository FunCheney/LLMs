# 评测系统演进设计：从离线门禁到线上质量闭环

> **上位文档**：同目录 `Observability & Eval.md`（L1 域内纲领）。本文是 P0–P3 的落地路线与验收定义；本文 §6 红线是上位文档 §4 在评测侧的展开，分层、判分口径与裁决顺序以上位文档为准，冲突时先修订上位文档再同步本文。新增设计动手前先过上位文档 §6 合规检查。
> **当前代码事实**：以 `docs/notes/w3-w4-call-chains.md` 为唯一入口（脚本、函数、命令、产物）；`docs/notes/reading-guide.md` 是阅读导航，`docs/w3` / `docs/w4` / `docs/adr` 是历史决策与设计动机，行号按当时版本保留。

## 1. 目标与非目标

### 目标

- 让每次评测结果都能回答三个问题：**跑了什么版本**、**分数怎么来的**、**差在哪一层**。
- 把线上问题沉淀成可回归的样本资产，修复后能自动验证"没复发"。
- 在线上用抽样评分和反馈/覆盖率/失败数共同看质量，而不是只盯工程 SLO。
- 回归报告区分业务退化、评分波动、评价失败、采集缺失四类，给出证据但不替人决定发布。

### 非目标（本轮明确不做）

- **不引入 OpenTelemetry**。`tracing.py` 与 `exporters/langfuse.py` 已经写明取舍：当前只需"一条请求能追到内部每次 LLM 调用"，OTel 的 sampler / batch processor / 跨进程传播属于为未出现的问题付复杂度。只有当出现跨进程排障的真实需求时才重新评审。
- **不重建评测框架**。现有 `run_eval.py` / `regression_gate.py` / `llm_judge.py` 继续作为唯一实现，新增能力以资产和包装脚本的形式接入。
- **不追求统计显著性**。当前 golden 54 条、人工标注 24 条，样本量只够"机制演示 + 风险提示"，不够下显著性结论。课程 W9 §9.3 的"样本量不足只提示风险"直接采纳为红线。
- **不把自用反馈写成用户反馈**。W11 事故复盘已经声明当前没有外部用户反馈渠道；在渠道建立前，数据一律标注为"自用/演练"。

---

## 2. 现状盘点：课程要求 vs 项目实现

| 能力（课程/设计） | 项目现状 | 判定 |
|---|---|---|
| W1–W2 Trace：一次任务一条 trace，内部调用成 span | `observability.py` 用 contextvar 贯穿 `trace_id/span_id`；`tracing.py` 有 `Span` + `TraceExporter`；`LangfuseExporter` 按 trace_id 分组，默认不上报正文 | **已有**，够用 |
| W2/W4 对照实验：固定样本、一次只变一个因素 | W9 的 ReAct/P&E/窗口/多 Agent 七档对比；W12 `prompt_promote` 的 A/B 闸门（离线 judge 恒同 → `inconclusive` 拒绝发布） | **已有**，且变量控制意识比课程更明确 |
| W3 会话与用户反馈 | 有 `SessionStore` + trace_id；**无用户反馈采集渠道** | **部分/缺失** |
| W4 Dataset：来源 Trace、参考条件、失败类型、数据集版本 | `golden_v1.jsonl` 54 条，带 `id/kind/difficulty/tags/source/expect/offline.expect/references`；`schema.md` 明确 expect 只写可机械判定项。**缺** `source_trace_id`、失败类型标注、日常回归集与独立验收集隔离 | **部分** |
| W5 §5.1 分层评估：工具步骤 / 任务完成 / 回答依据 | `metrics.py` + `classify_failures.py` 有失败分类；`attribute_failure.py` 四层归因（检索/提示词/工具/模型） | **已有**（归因层甚至更细） |
| W5 §5.2 规则评估：能确定的先用代码判 | golden 的 `text_contains` / `finish_reason` / `tool_name` / `error_code` / `frame_types` 等；四态机把 `interrupted` 排除出分母 | **已有**，但判据覆盖面限于 golden 的关键词级；参数/口径/单位类可判定项未系统化 |
| W5 §5.3–5.5 Judge：证据输入、可信度校准、误判分析 | `rubric.py` 四维 1/3/5 文字锚 + `llm_judge.py` 走 gateway + `judge_agreement.py` 输出 qwk / 名义 kappa / spearman / MAE 并有门禁 | **部分**：有系数，缺校准/验证集冻结、TPR/TNR、abstain、"一个 Judge 一个失败模式" |
| W6 OTel GenAI 标准化 | 明确不做，见 `tracing.py` 模块头 | **有意不做** |
| W7 脱敏/采样/保留期 | Langfuse exporter 默认把正文替换成 `{len, sha256[:8]}`；**无**采样率、异常全量保留、保留期、访问控制配置 | **部分** |
| W7 线上质量监控四信号 | 有 SLO：可用性/首 token p95/单任务成本（`ops/slo.py`），**无**线上抽样评分、质量趋势、反馈信号、覆盖率信号 | **部分** |
| W8 Trace 驱动的质量改进闭环 | `attribute_failure.py` + `docs/w4/root-cause-playbook-05.md` + 事故复盘 | **已有归因，缺线上入口** |
| W9 回归集与自动回归 | `regression_gate.py`：相对劣化 + 绝对下限、baseline 带 commit/alias 快照、CI 接入、`evals/history/` 每期报告 | **已有**，缺按错误类型维护、验收集隔离、重复运行噪声带、四分判定 |
| 版本可复现 | prompt 版本有 `PROMPT_PINS` / `LINEAGE.md` / `RequestLog.prompt_versions`；baseline 记模型 alias | **部分**：缺统一 run manifest（数据集/模型/prompt/工具/评测器版本打在同一份报告上） |

---

## 3. 五个关键缺口（按优先级）

### G1 · 样本没有血缘，回归集无法"发现旧问题复发"

现状：golden 是手写/录制后一次性入库的静态集，样本没有 `source_trace_id`，没有失败类型标注，也没有"日常回归集 / 独立验收集"的隔离。

后果：修好一个问题后，无法证明它"曾经失败、现在通过、以后复发能被抓住"。课程 W4 §4.1 要求"每类失败至少保留一条带来源 Trace 与复现条件的样本"，W9 §9.1 要求"日常回归集与独立验收集严格隔离"——这两条目前都没有落点。

### G2 · Judge 只证明"和人工一致"，没证明"错在哪边"

现状：24 条标注算出的名义 kappa 0.6094（W48/W49 报告），并有门禁要求系数达标。这是必要的第一步，但课程 W5 §5.4 要求分别看**真阳性率与真阴性率**——失败样本占比低时，总体一致率会掩盖漏判。

现状也没有：校准集调 prompt / 验证集冻结后只跑一次；证据不足时输出"无法判断"；一个 Judge 只测一个失败模式；分歧逐条归因（标准矛盾 / 证据不足 / 人工标注有误）。

补充一条本项目的实际证据：`evals/history/2026-W48-judge-agreement.md` 记录了 4 条解析失败。现有代码已把解析失败降级为"judge 不可用、不计入系数"，这是对的；但报告里还需要把**评价失败**和**业务失败**分列，否则读报告的人会把它当成质量退化。

### G3 · 线上只有工程 SLO，没有质量信号

现状：SLO 覆盖可用性、延迟、成本，这三类都是"系统有没有坏"。课程 W7 §7.4 要求综合读四个信号：**反馈、评分、覆盖率、失败数**，并明确指出"评分升而覆盖率降时不能断言质量改善"。

当前缺的是：线上抽样评分入口（选待评 Observation、带必要上下文、交给已校准 Judge）；覆盖率指标（多少次请求真正被评分）；反馈采集渠道；质量漂移告警。

注意 W11 已经声明没有外部用户反馈，所以这一阶段的第一版只能做"评分 + 覆盖率 + 失败数"三角，反馈信号留通道不填假数据。

### G4 · 回归判定不分类型，噪声无法解释

现状：`regression_gate.py` 对比当前期与 baseline，输出 pass/fail + 告警。但同一配置跑两次的分数波动（评分噪声）和评价器自身报错（评价失败）都可能让门禁变红。

课程 W9 §9.3 要求：能确定的先用规则判失败，模型评分设容差并保留人工复核；同配置重复运行，用均值与波动范围判断差异是否超出噪声；小样本只提示风险、不下结论。

### G5 · 版本记录分散，缺统一 run manifest

现状：`RequestLog.prompt_versions` 记了 prompt 版本；baseline 记了 commit 和模型 alias；golden 有 `v1` 版本号；但**一次评测报告**没有把"数据集版本 + 模型 alias + prompt 版本 + Judge 提示词/模型 + 工具 schema 版本"打在同一份清单上。

后果：报告说"质量下降 4 分"时，读者无法判断是模型换了、prompt 换了、Judge 换了，还是数据集变了。课程 W9 §9.2 明确要求每条样本记录样本集、模型、提示词与配置版本。

---

## 4. 目标架构

保持现有分层，不新增框架。新增的是**三种资产**和**三段链路**。

### 4.1 三种资产

| 资产 | 位置（建议） | 关键字段 |
|---|---|---|
| 版本化样本集 | `evals/datasets/<name>@<version>.jsonl` | `id`、`source_trace_id`、`failure_type`、`split`（`regression` / `holdout`）、`verified`（核验状态）、`expect`、必要上下文 |
| Judge 校准资产 | `evals/judge/calibration/<judge_id>/` | 校准集、冻结的验证集、rubric 版本、TPR/TNR 与 kappa 报告、误判归因 |
| 运行清单 | `evals/history/<week>-manifest.json` | dataset@version、model alias、prompt_versions、judge alias + rubric digest、工具版本、commit、配置指纹 |

样本集沿用 `evals/golden/schema.md` 的判据约定：`expect` 只写可机械判定项，语义判断仍归 Judge。新增字段是**血缘和分层**，不是把 golden 变成另一个 Judge。

### 4.2 三段链路

```mermaid
flowchart LR
    A[线上 Trace / 失败请求] --> B[失败样本导出]
    B --> C[人工核验与失败类型标注]
    C --> D[(版本化样本集<br/>regression / holdout)]

    D --> E[批量评测 run_eval]
    M[(run manifest)] --> E
    E --> F[规则判据 + Judge]
    F --> G[(评测报告<br/>逐例 + 分数 + Trace 链接)]

    G --> H[回归判定]
    H --> H1[业务退化]
    H --> H2[评分波动]
    H --> H3[评价失败]
    H --> H4[采集缺失]
    H1 --> I[人工决定是否发布]
    H2 --> I
    H3 --> J[修评测器]
    H4 --> J

    F --> K[线上抽样评分]
    K --> L[四信号：反馈 / 评分 / 覆盖率 / 失败数]
    L --> A
```

三条设计的边界：

- **导出链路**只产出"候选样本"，必须人工核验后才入集。线上原始输入可能含敏感信息，沿用 Langfuse exporter 的默认策略（正文不采集，只留长度与哈希，见 `exporters/langfuse.py` 注释中的 ADR-W3-02），需要正文必须走显式授权。
- **评测链路**继续复用 `run_eval.py`；新增 manifest 是**报告的一等字段**，不是另一个脚本。
- **判定链路**输出的四类结果里，只有"业务退化"会触发发布阻塞；后两类属于评测系统自己的问题，修评测器而不是改 prompt。

---

## 5. 演进路线

四个阶段，每阶段都能独立验收。顺序是刻意的：**先把版本钉死（P0），再谈样本（P1）和评分可信度（P2），最后才接线上（P3）**。反过来做会得到一堆无法归因的线上数字。

### P0 · 地基：让每次评测可复现

| 项 | 内容 |
|---|---|
| 目标 | 任何一份评测报告都能独自回答"跑了什么版本、用了什么判据" |
| 交付 | ① `run manifest` 写进每期报告；② golden 增加 `split` 字段并校验 `holdout` 不参与日常回归；③ Judge 报告分列 `业务失败 / 评价失败 / 采集缺失`；④ 校准集与验证集冻结规则落进文档 |
| 验收 | 同一 manifest 两次运行，逐例结果可比对且差异有解释；报告里三类失败分列；holdout 在 `make eval` 中不出现 |
| 风险 | manifest 必须向后兼容旧的 `evals/history/*.json`，读旧报告不能报错（沿用 `metrics.py` 对缺失字段给默认值的约定） |

### P1 · 样本闭环：从 Trace 到回归集

| 项 | 内容 |
|---|---|
| 目标 | 已修复的问题能固化为样本，复发时能被自动发现 |
| 交付 | ① 失败 Trace → 候选样本的导出脚本（只带必要上下文和引用 id，不带正文）；② 样本标注：失败类型、来源 Trace、核验状态；③ 回归集按错误类型维护，覆盖错误/边界/正常三类；④ 日常回归与独立验收集物理隔离 |
| 验收 | 至少 5 条带 `source_trace_id` 的已核验样本入集；做一次反向验证：人为破坏某条样本的判据，门禁能红；正常样本能发现"修复引入的新退化" |
| 风险 | 样本数量小，不能把"5 条都过"写成质量结论；课程内容在此处是方法论，不是统计保证 |

### P2 · Judge 可信度：从一致率到误判成本

| 项 | 内容 |
|---|---|
| 目标 | 能说出 Judge 在什么情况下会漏判/错杀，以及哪些评分需要人工复核 |
| 交付 | ① 校准集调 rubric、验证集冻结后只跑一次；② 报告 TPR/TNR，按失败模式分别看；③ rubric 支持"无法判断"（证据不足时不硬打分）；④ 分歧逐条归因：标准矛盾 / 证据不足 / 人工标注有误；⑤ 换模型或改 rubric 触发重新校准，并写入 `prompt_promote` 闸门前置条件 |
| 验收 | 校准集与验证集不混用；证据不足样本输出 abstain 而非 1–5 分；Judge 提示词或 alias 变化后校准报告版本随之变化 |
| 风险 | 当前标注只有 24 条，切分后校准集和验证集都很小；结论只能写"方向性支持"，不能写"达标"。需要扩充标注后再谈阈值 |

### P3 · 在线闭环：从跑过到盯住

| 项 | 内容 |
|---|---|
| 目标 | 线上质量变化能被发现，回归报告能区分退化/波动/评价失败 |
| 交付 | ① 在线抽样评分：常规流量按比例、异常与失败全量保留、正文脱敏与保留期配置；② 覆盖率与失败数信号上报；③ 反馈入口预留（未接入前显式标 `unavailable`，不填假数据）；④ 回归判定四分：业务退化 / 评分波动 / 评价失败 / 采集缺失；⑤ 同配置重复运行 N 次，给均值与波动区间；⑥ 告警阈值与节流 |
| 验收 | "评分升、覆盖率降"的样例不被判为质量改善；同配置重复运行给出波动区间；评价失败不计入业务退化；告警不疲劳（有节流与抑制窗口） |
| 风险 | 采样偏差与存储成本取舍；正文采集的合规边界需要单独 ADR；没有真实用户反馈前，不得把自用/演练数据写成用户反馈 |

### P4（可选）· 标准化：只在出现真实跨进程需求时做

当出现"后端 + Agent + 远程工具"需要归入同一条 Trace 的实际排障需求时，重新评审 OTel GenAI / W3C `traceparent` 传播。当前不做，理由见 `tracing.py` 模块头与 `exporters/langfuse.py`。

---

## 6. 贯穿所有阶段的设计红线

1. **离线自洽不等于线上质量**。离线档的判据锚在 fixture，只证明管道能工作（ADR-W3-01）。
2. **规则能判的不用模型**。参数、格式、状态码、单位、容差先走确定性检查；模型评分只用于真正需要判断的维度。
3. **评价失败不是业务失败**。Judge 解析失败、采集缺 span、样本读不到，都要单独呈现，不许折算成质量退化。
4. **校准集与验收集不混用**。校准集用于调 rubric，验证集在 prompt 冻结后只跑一次。
5. **小样本只提示风险**。重复运行的波动范围要写出来；样本量不足时不下"显著改善/退化"结论。
6. **版本必须钉死**。数据集、模型 alias、prompt、Judge rubric、工具 schema 任一变化，旧基线即不可比。
7. **自动检查只提供证据**。发布与否由人决定；门禁的红色是"请解释"，不是"自动回滚"。
8. **正文默认不采集**。需要正文时必须显式授权，并说明合规依据（ADR-W3-02 / Langfuse exporter 已有此约定）。

---

## 7. 与同目录 `design.md` 的对应关系

同目录 `design.md` §6 写了三条要求，本方案的落点如下：

| 原设计要求 | 本方案对应 |
|---|---|
| 全链路 Trace，记录推理/工具入参出参/耗时/Token/失败原因 | 已有，不重造；P0 只补版本绑定 |
| 离线回放与评测：导出线上失败 Trace 作为测试用例，配合断言或 LLM-as-a-Judge 回归 | P1（导出与样本化）+ P2（Judge 可信度）+ P3（回归四分判定） |
| 配套离线/在线评测集和策略拦截，把"能跑通"变成"敢上生产" | P0（split 隔离）+ P3（在线抽样评分与发布证据） |

原设计 §「4 条关键设计原则」中的"内核极简、能力外置""确定性与自主性混合"在本方案里被保留为约束：**新增能力全部以资产和脚本形式外置，不塞进框架内核**。

---

## 8. 依赖与开放问题

| 项 | 说明 |
|---|---|
| 用户反馈渠道 | 当前没有外部用户反馈；P3 的反馈信号只能预留接口。需要先确认渠道由谁提供 |
| 标注人力 | P2 的 TPR/TNR 需要扩充标注集；24 条当前标注切分后偏少，需评估能否追加 |
| 正文授权 | 失败样本往往需要正文才能复现；是否允许在受控范围内采集，需要单独合规决策 |
| 在线 Judge 成本 | 抽样比例与异常全量策略要设费用上限，避免评测成本反超收益 |
| 告警接收方 | P3 的质量漂移告警接到现有 `ops/alerts.yml` 还是单独通道，待定 |

> 以上任一问题解决不了，对应阶段应降级为"只出报告、不接门禁"，而不是用假数据把看板填满。

---

## 9. 入手路径与 P0 落地状态

### 9.1 这份设计该怎么读

不要从第 1 节顺着读到第 8 节——那是给别人评审的顺序，不是动手的顺序。按四步走：

1. **先读 §2 现状盘点表**，看右列的「已有 / 部分 / 有意不做」。先确认哪些不用做：本项目最容易白费力气的地方，是重造已经存在的 Trace、回归门禁和 Judge 一致性系数。
2. **再读 §3 五个缺口，同时打开代码**：G1 → `evals/golden/`；G2 → `evals/judge/` 与 `evals/scripts/w4/`；G3 → `ops/slo.py`；G4 → `evals/scripts/w4/regression_gate.py`；G5 → `evals/scripts/w3/run_eval.py::snapshot()`。表格和代码对着看，比只读表格有效。
3. **然后读 §5 的 P0–P3**，顺序是刻意的：先钉版本，才有可归因的样本和评分。每阶段的「验收」列就是动手时的 DoD。
4. **最后读 §6 红线与 §8 开放问题**：红线决定什么不能做，开放问题决定什么现在还不能承诺。

按调用链（不是按目录）看现有实现：

```text
Makefile::eval
  → run_eval.py::_run() → snapshot() / render_markdown()
  → regression_gate.py::evaluate()
  → judge_agreement.py::evaluate_rows()
  → llm_judge.py::LLMJudge → rubric.py::load_rubric()
```

另外，读目标态蓝图 `OpenTelemetry.md` 之前，先读 `tracing.py` 与 `exporters/langfuse.py` 的模块头——那里写了「当前为什么不做 OTel」。否则会误以为项目欠了一整套可观测系统，进而把 P0 改错方向。

### 9.2 P0 已落地（2026-12-09）

| 交付 | 落点 | 验收 |
|---|---|---|
| run manifest | `run_eval.py::build_manifest()`，`snapshot(manifest=...)` 一等字段；落盘 `<week>-manifest.json`，报告头部显示指纹 | 同一输入两次运行 manifest 逐字节相同；旧报告不传 manifest 仍可读（向后兼容） |
| `split` 隔离 | `golden_v1.jsonl` 每条带 `split`；`validate_golden.py` 校验枚举与 holdout 存在；`run_eval.py` 默认过滤，`--include-holdout` 才跑全量 | 默认 50 条 / 排除 holdout 4 条；加参数后 54 条 |
| 三类失败分列 | `judge_agreement.py::collect_gaps()` / `evaluate_rows()` / `render_report()` | 报告分列业务 / 评价 / 采集，并单列证据不足（当前 10 条 case 无 `references`） |
| 冻结规则 | 见 9.3 | 约定已落文档；代码切分留 P2 |

**一处必须注意的副作用**：`split` 改了数据集构成，日常回归分母从 54 变 50，`judge_score` 等均值指标会随之漂移。下一期门禁若变红，先确认是数据集变更还是业务退化，必要时 `make baseline-snapshot` 重建基线——不要用调门槛的方式让它变绿。

### 9.3 校准集与验证集冻结规则（P0 ④，P2 执行）

1. **两个集合，用途不重叠**：校准集用来调 rubric / 锚定描述 / judge alias；验证集只在 rubric 与 alias 都冻结后跑一次，用来报最终系数。绝不允许「看着验证集结果再改一版锚」。
2. **按 case 切，不按标注行切**：`annotations_v1.jsonl` 24 行里同一 `case_id` 有 2–3 条标注，按行随机切会让同一道题同时进两集，等于泄露。切分单位是去重后的 `case_id`（当前 12 个）。
3. **分层**：按 `difficulty` 与是否有 `references` 分层，避免验证集全是低分样本、或全是无引用样本（后者会让 `grounding` 恒 1，W48 已实测 21/24）。
4. **冻结时点**：rubric 的 `id@version#digest` 与 judge alias 一旦写进 `evals/judge/calibration/<judge_id>/`，该验证集即冻结；之后每次运行只追加报告，不改集合内容。
5. **变更触发重校准**：改 rubric 文案/权重、换 judge 模型或 alias、改 `references` 采集口径、golden 的 `split` 划分，都要新建一份校准资产并重新冻结验证集。`prompt_promote` 的发布闸门（P2）把「是否有对应校准报告」作为前置条件。
6. **样本量红线**：当前 24 条标注按 case 去重只有 12 个，切完两集都很小。P2 的结论只能写「方向性支持」，不能写「达标 / 显著改善」；阈值等扩充标注后再谈。
7. **评价失败不进任何一集**：解析失败、`abstain`、采集缺 span 的条目单独记入三类失败，不参与 TPR/TNR 的分母（见 P0 ③ 与 §6 红线 3）。

> 这一节目前只是**约定**，没有代码切分。P2 才实现 `calibration/` 资产与切分参数；在此之前不要手动把标注文件拆成两份，否则 W48/W49 的历史报告会失去可比基准。

### 9.4 W13 运行时观测已补齐（不属于 P0–P3）

2026-W50 按 `ADR-W13-01` 在**轻量 Span 上**补齐了 §3.1 的结构层。它不属于 P0–P3 中任何一阶段，也不改变本文的阶段划分：

| 已落地 | 落点 |
|---|---|
| 四级 Span 树 `agent.run` / `agent.step.{index}` / `gen_ai.chat` / `tool.execute.{name}` | `semantics.py`（唯一口径表）+ `server/middleware.py`、`planner/`、`llm/client.py`、`skills/executor.py` |
| Span Events / checkpoint 绑定 / session·user·tenant 维度 | `tracing.py::add_event()`、`observability.py::run_scope()` / `bind_checkpoint()` |
| 非阻塞批量、按整条 trace 尾部采样、错误/慢请求 100% 保留 | `exporters/pipeline.py::TracePipeline` |
| Langfuse 语义映射与默认不采正文 | `exporters/langfuse.py`、`Settings.langfuse_capture_content=False` |
| W9 planner 接进 HTTP | `server/agent_runtime.py` + `POST /v1/agent/run`；产品侧同步装配 exporter |
| 契约证据 | `packages/agent_framework/tests/w13/`（20 条）、`tests/w2/test_tracing.py`、`tests/w3/test_langfuse_exporter.py` 已改用四级命名 |

**边界，别把「结构层补齐」读成「演进完成」**：

- P1（Trace → 回归集回流）、P2（Judge 误判成本 / 校准集切分）、P3（在线质量信号与自动回归）**仍未实现**；`regression_gate.py` 仍是 pass/fail，四分判定属 P3。
- `OpenTelemetry.md` §10 引入检查单**未触发**：没有 OTel SDK / Collector、W3C `traceparent` 跨进程传播、spanmetrics / Prometheus；Langfuse Dataset 回流 UI 与真实用户反馈渠道也未接。
- 因此 `OpenTelemetry.md` §0 状态表里「四级 Span 树」是「已落地」，其余目标态项仍是「部分 / 未做」。读 §9.1 第 240 行那句「先读模块头」时，注意 `tracing.py` 模块头已同时写了「为什么不引 OTel」与「W13 补齐了语义」两件事。
