# W3 / W4 调用链路（代码级）

> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`（域内纲领，红线与判分口径以它为准）；落地路线 `desgin/eval-evolution-design.md`；目标态 `desgin/OpenTelemetry.md`。
> **本文是「离线评测链路当前代码事实」的唯一入口**：脚本、函数名、命令、产物、退出码按代码逐个核对；`docs/w3/`、`docs/w4/`、`docs/adr/` 下的历史文档保留当时的行号与命令输出，是设计动机与决策记录，不逐字对齐当前实现。
> **运行时观测是另一条链**（W13 / `ADR-W13-01`）：四级 Span 树、Span Events、按 trace 采样与非阻塞批量的当前事实见 `docs/adr/adr-w13-runtime-observability-01.md` 决策表与 `desgin/OpenTelemetry.md` §0 状态表；代码落点是 `semantics.py`（唯一口径表）、`tracing.py` / `observability.py`、`exporters/pipeline.py` / `langfuse.py`、`server/middleware.py` / `agent_runtime.py` / `routes_agent.py`，以及 `packages/agent_framework/tests/w13/`。本文不覆盖这些模块。
> **框架/产品边界与执行内核是第三条链**（W14 / `ADR-W14-01`）：业务语义归 `apps/*`（如 `growth_agent/memory.py` 的 `GROWTH_EXTRACT_SPEC`），框架 `packages/agent_framework` 只给机制；`AgentRuntime` 可注入 clients / principal / session_store，长任务由 `/v1/agent/tasks` 复用同一队列。当前事实见 `docs/adr/adr-w14-framework-boundary-01.md` 与 `packages/agent_framework/tests/w14/`。本文不覆盖这些模块。
> 面向：想知道「`make eval` 到底跑了什么」的人。所有函数名、调用顺序、退出码都是按当前代码逐个读出来的（`evals/scripts/w3/`、`evals/scripts/w4/`、`Makefile`），不是按设计文档推演。读设计动机请配合 `docs/notes/reading-guide.md` §一。

## 0. 一句话定位

**W3 负责产出，W4 负责消费。** 两者之间只有一个契约：`evals/history/<WEEK>-eval.json`。

| | W3 | W4 |
|---|---|---|
| 入口 | `evals/scripts/w3/run_eval.py`（单入口） | `regression_gate.py` / `judge_agreement.py` / `attribute_failure.py`（三个入口，互不调用） |
| 输入 | `evals/golden/golden_v1.jsonl`（默认过滤 `holdout` 后 **50 条**）+ 夹具 | W3 落盘的 `*-eval.json`、`*-manifest.json`、标注文件 |
| 输出 | `<WEEK>-eval.json` + `<WEEK>-w3-eval.md` + **`<WEEK>-manifest.json`** | `baseline.json`、`<WEEK>-judge-agreement.md`、终端归因表 |
| 失败时 | 退出码 1，但**单条 case 异常不中断整批** | gate 1 / agreement 1（条数不足为 2）/ 归因**恒为 0** |
| 版本 | `build_manifest()` 钉 dataset / model / prompt / judge / tools / commit，不含时间戳 | `baseline.json` 带 commit 与 model_snapshot |

**版本绑定的契约**：`snapshot()` 把 manifest 写成 `eval.json` 的一等字段；旧报告缺 manifest 时给默认值，`regression_gate.load_metrics()` 与 `ops/slo.series_from_eval()` 读旧文件不报错。这是上位纲领 R8「版本必须钉死」的落点。

---

## 1. W3 批量主链路

```mermaid
flowchart TD
    A["make run-eval-judge<br/>run_eval.py --week WEEK --judge"] --> B["main(argv)<br/>argparse"]
    B --> C["_run(args)"]
    C --> D["load_cases(GOLDEN_PATH)<br/>evals/golden/golden_v1.jsonl"]
    D --> D1["默认过滤 split=holdout<br/>50 条；--include-holdout 才 54 条"]
    D1 --> E{"--only ?"}
    E -->|有| E1["按 id 过滤<br/>空集 → 返回 2"]
    E -->|无| F
    E1 --> F{"--break-case ?"}
    F -->|有| F1["把该 case 判据改成<br/>text_contains: __never_appears__"]
    F -->|无| G
    F1 --> G{"--judge ?"}
    G -->|有| G1["build_judge(live=args.live)"]
    G -->|无| G2["judge = None"]
    G1 --> H["LogCapture()<br/>挂到 request logger，level=INFO"]
    G2 --> H
    H --> I{"--live ?"}
    I -->|无| J["run_offline(cases, capture, judge)"]
    I -->|有| K["run_online(cases, capture, judge)"]
    J --> L["逐条 evaluate()"]
    K --> L
    L --> M["aggregate(results) → TaskMetrics"]
    M --> N["metrics.judge_score = mean_overall(scored, DEFAULT_RUBRIC)<br/>metrics.judge_samples = len(scored)（只计评成了的）"]
    N --> NB["build_manifest()<br/>钉 dataset/model/prompt/judge/tools/commit<br/>不含时间戳"]
    NB --> O["print_table()"]
    O --> P{"--no-write ?"}
    P -->|无| Q["写 evals/history/&lt;week&gt;-eval.json<br/>写 &lt;week&gt;-w3-eval.md<br/>写 &lt;week&gt;-manifest.json"]
    P -->|有| R["只打印"]
    Q --> S{"failed + interrupted == 0 ?"}
    R --> S
    S -->|是| S1["exit 0"]
    S -->|否| S2["exit 1"]
```

三个细节值得记住：

- **退出码只看 `failed + interrupted`**（`_run` 末尾 `bad = metrics.failed + metrics.interrupted`）。**`skipped` 不影响退出码**——离线档的语义类 case 本来就该跳过，把它们算作失败会让离线档永远红。
- **`--judge` 决定有没有质量指标**。不带它 `judge=None`，`_judge()` 直接返回 `None`，落盘快照的 `judge.samples` 就是 0。
- **`--break-case` 是反向验证开关**：故意把某条判据改坏，用来证明「一条红、其余照跑」。它是这套 runner 唯一的自证手段。
- **`--include-holdout` 决定分母**：默认 50 条（`split=regression`），加参数才跑全量 54 条。旧文档里的「54 条」是数据集总数，不是默认跑的条数。

### 1.1 P0 之后新增的四件事（对照旧版文档）

| 变化 | 当前实现 | 读代码时要注意 |
|---|---|---|
| `split` 隔离 | `golden_v1.jsonl` 每条带 `split`；`validate_golden.py` 校验枚举与 holdout 存在；`_run()` 默认过滤（50 条），`--include-holdout` 跑 54 条 | 分母 54→50，`judge_score` 等均值指标会漂移；下期门禁变红先确认是数据集变更，必要时重建基线 |
| `run manifest` | `build_manifest()`（`:1060`）→ `<week>-manifest.json`，并作为 `snapshot()`（`:1144`）一等字段写进 `eval.json`、报告头部显示指纹 | 刻意不含时间戳，同一输入两次运行逐字节相同；旧报告缺字段给默认值 |
| 三类失败分列 | `judge_agreement.py::collect_gaps()` / `evaluate_rows()` 增 `business_failures` / `evaluation_failures` / `collection_gaps` / `evidence_gaps`，`render_report()` 单列 | 评价失败不再被读成质量退化；当前 10 条 case 无 `references`（证据缺口，W48「grounding 恒 1」的根因） |
| prompt 版本进 Trace | `RequestLog.prompt_versions`、`bind_observability()`、`prompts/` 内容寻址资产 + `PromptRegistry`、`PROMPT_PINS` / `LINEAGE.md` | 每条 trace 可反查用了哪版 prompt；发布闸门 `make prompt-promote` 默认不落盘 |

> 四项是 `desgin/eval-evolution-design.md` P0 的交付。另外 `--judge` 的解析失败补救（`_MAX_ATTEMPTS=2`，回灌坏输出 + 只改格式）属 W48→W49 修复，见 `docs/adr/adr-w4-judge-design-02.md`「后续演化」。

---

## 2. 离线档的网关：真适配器 + 假 HTTP

`run_offline()` 不是简单地塞一个 mock 进去，每一步都建在真实类型上：

```mermaid
flowchart LR
    A["build_offline_gateway(<br/>provider, fixture_case, expect_error)"] --> B{"expect_error ?"}
    B -->|是| C["error_client(provider, case)<br/>返回会抛指定错误码的 client"]
    B -->|否| D["MockLLMClient(<br/>delegate_adapter(provider),<br/>fixtures_root, case)"]
    C --> E["LLMGateway(<br/>registry=SingleClientRegistry,<br/>router=StaticRouter([fixture]),<br/>catalog=load_catalog(),<br/>settings=...)"]
    D --> E
    E --> F["gateway.chat / gateway.stream"]
```

`Settings` 有三个刻意的设置（`offline_fixtures.build_offline_gateway`）：

| 参数 | 值 | 为什么 |
|---|---|---|
| `_env_file` | `None` | 开发机上的 `.env.local` 不该改变离线档的数字 |
| `backoff_base_s` | `0.001` | 一条 429 用例不该让 CI 真等 1.5 秒 |
| `backoff_cap_s` | `0.002` | 同上 |

`SingleClientRegistry` 是 `Registry` 的最小替身：任何 alias 都返回同一个 client。它的注释写得很直白——多实现的每个方法都是「看起来可以但没人验证过」的死代码。

**所以离线数字只代表「执行管道可用」**。协议解析、事件组装、`RequestLog` 埋点、重试与退避这些都真的跑了；只有 HTTP 那一层换成了夹具回放。这就是 `snapshot()` 里离线档把 `pipeline` 写成真值、`quality` 写成 `null` + `status: pending-online` 的原因（ADR-W3-01 D2）。

---

## 3. 单条 case：`evaluate()` 的五步

```mermaid
flowchart TD
    A["evaluate(case, gateway, capture, expect, alias, judge)"] --> B["capture.records.clear()<br/>ChatCall(messages, task, tools,<br/>model=alias, opts={temperature: 0})"]
    B --> C{"case.kind == 'stream' ?"}
    C -->|是| D["gateway.stream(call)<br/>累积 TEXT_DELTA / TOOL_CALL / MESSAGE_END"]
    C -->|否| E["gateway.chat(call)"]
    D --> F{"抛异常 ?"}
    E --> F
    F -->|LLMError| F1["error_code_for / http_status_for<br/>写入 observation"]
    F -->|其它 Exception| F2["直接 FAILED 返回<br/>不中断整批"]
    F -->|无| G["observation 就绪<br/>text / finish_reason / tool_* / frame_types"]
    F1 --> G
    G --> H["check(observation, expect)<br/>+ _check_log(case.id, expect, capture)"]
    H --> I{"状态判定"}
    I -->|"kind=error 且有 error_code"| I1["failures 为空 → passed<br/>否则 failed"]
    I -->|"is_reliability_code(error_code)"| I2["interrupted<br/>不进 success_rate 分母"]
    I -->|其它| I3["failures 为空 → passed<br/>否则 failed"]
    I1 --> J["_ragas(case, text)"]
    I2 --> J
    I3 --> J
    J --> K["_judge(case, text, judge)"]
    K --> L["_result(...)<br/>CaseMetrics.from_request_log(capture.latest())<br/>+ tool 指标回填<br/>+ classify() 仅在 failed 时"]
```

### 3.1 断言有八个维度

`check()` 只看 `observation`，`_check_log()` 单独看 `RequestLog`。两者拼起来才是完整的判据：

| 断言键 | 比什么 |
|---|---|
| `text_contains` / `text_contains_any` / `must_not_include` | 答案文本 |
| `finish_reason` | 结束原因 |
| `tool_name` | `tool_calls` 里有没有它 |
| `frame_types` | 流式帧序列（**严格相等**，不是子序列） |
| `error_code` / `http_status` | 错误映射 |
| （`_check_log`） | 日志里的 token、成本、重试次数等字段 |

### 3.2 RAGAS 的 context 只认真正文

`_contexts()` 对两类引用区别对待：

- `kind=repo` → 读仓库内真实文件，**截断到 6000 字符**（整篇进词面判定会把 faithfulness 顶满）。
- `kind=url` → 离线档不联网，没有正文，**直接丢弃**。

这里有个刻意的取舍：**绝不拿 URL 字符串冒充 context**。`https://modelcontextprotocol.io/specification` 的实词是 `https/modelcontextprotocol/io/specification`，任何答案都不会命中，faithfulness 会恒为 0，而读者会以为「模型在编造」。

`contexts` 为空时 `_ragas()` 返回 `None`，**样本不计入 `ragas_samples`**——「分母里塞一堆算不了的样本」比不报指标更糟。

### 3.3 judge 是可选的第二道尺

`_judge()` 在 `judge is None` 时直接返回 `None`；否则构造 `JudgeCase(id, question, answer, references, tags)` 交给 `judge.score()`。`question` 取第一条 `role=user` 的消息（`_question()`）。

---

## 4. W4：三条互不调用的链路

```mermaid
flowchart LR
    S["evals/history/&lt;WEEK&gt;-eval.json"]

    subgraph GATE["① regression_gate.py — 每次合并都跑"]
        direction TB
        G1["main()"] --> G2["latest_eval()<br/>或 --current 指定"]
        G2 --> G3["load_metrics(current)"]
        G3 --> G4["evaluate(current,<br/>baseline['metrics'])"]
        G4 --> G5["逐条规则 _check(base, now)"]
        G5 --> G6["GateVerdict<br/>passed / violations / warnings<br/>compared / skipped"]
        G6 --> G7["print 或 --json"]
        G7 --> G8["exit 0 或 1"]
    end

    subgraph AGREE["② judge_agreement.py — 补标注/换 judge 时才跑"]
        direction TB
        J1["main()"] --> J2["_run(args)"]
        J2 --> J3["load_annotations(--annotations)<br/>+ load_golden(--golden)"]
        J3 --> J4{"条数 &lt; 20 ?"}
        J4 -->|是| J5["exit 2<br/>（样本不足的 kappa 会误导）"]
        J4 -->|否| J6["build_cases → score_all(judge)"]
        J6 --> J7["evaluate_rows → 三道闸门<br/>名义 kappa ≥ 0.40 / 可用 ≥ 20 / 解析失败率 ≤ 10%"]
        J7 --> J8["写 &lt;week&gt;-judge-agreement.md"]
        J8 --> J9["exit 0 或 1<br/>（任一闸门不过即 1）"]
    end

    subgraph ATTR["③ attribute_failure.py — 定位问题时才跑"]
        direction TB
        A1["main()"] --> A2["默认取最新 *-eval.json"]
        A2 --> A3["只挑 status 为 failed 或 interrupted"]
        A3 --> A4["from_case_payload()<br/>→ attribute(categories, signals)"]
        A4 --> A5["四层归因表 或 --json"]
        A5 --> A6["恒 exit 0"]
    end

    S --> G1
    S --> J1
    S --> A1
```

### 4.1 门禁的判定顺序（`evaluate`）

规则遍历时先做四道「跳过」判断，再看是否越线：

1. **当前期缺这个指标** → `required=True` 直接判红（评测跑残了）；`required=False` 记 `skipped`。
2. **基线里缺这个指标** → `skipped`（不是通过）。
3. **基线为 0** → `skipped`（「从 0 到有」既不是劣化也不是改进）。
4. 以上都过 → 进 `compared`，再走 `_check()`。

默认阈值（`DEFAULT_RULES`，来源是 W45/W46 两期实际波动倒推）：

| 指标 | 方向 | 允许劣化 | 额外约束 |
|---|---|---|---|
| `success_rate` | 越高越好 | 5% | — |
| `latency_p95_ms` | 越低越好 | 20% | 绝对增量须 > 5ms，`required=False` |
| `cost_per_task` | 越低越好 | 15% | `required=False` |
| `judge_score` | 越高越好 | 5% | `required=False` |
| `faithfulness` | 越高越好 | 10% | `required=False` |
| `tool_error_rate` | 越低越好 | 50% | `required=False` |
| `interrupted_rate` | — | — | 只进 `warnings`，不阻断（`WARNING_RULES`） |

`--strict` 会把 warning 也算失败；`--write-baseline` 走 `build_baseline()` 重建基线。

### 4.2 一致性用名义 kappa 卡

`evaluate_rows()` 同时算四个数：二次加权 kappa、名义 kappa、spearman、MAE。**门禁判定用名义 kappa**——它比加权 kappa 严，且不容易被「相邻档宽容」救回来。默认阈值 `DEFAULT_MIN_KAPPA = 0.40`（`--min-kappa` 可覆盖）；`passed` 字段才是退出码依据，其余三个是给人看的。

三道闸门之外，报告还会**分列三类失败**：`business_failures`（业务真的失败）、`evaluation_failures`（Judge 解析失败 / 评测器报错）、`collection_gaps`（缺 span、case 读不到），并单列 `evidence_gaps`（无 `references`，当前 10 条 case）。硬缺口仍阻断退出，软缺口只呈现——这是上位纲领 R5「评价失败不是业务失败」在报告里的落点，P0 ③ 之后才有。

### 4.3 归因是四层加一个「证据不足」

`attribute()` 的判定顺序固定，先可靠性、再工具、再检索、最后提示词：

| 层 | 触发条件 | 修法 |
|---|---|---|
| `model` | `error_code` 属于上游/繁忙码（置信 0.9），或其它错误码（0.7） | 查 fallback / 重试 / 降级，先看厂商状态页 |
| `tool` | `TOOL_ERROR` 且**有 tool span** | 查工具 schema、参数校验、权限 |
| `retrieval` | `HALLUCINATION` 且有检索信号 | 查 chunk / 召回 / 重排 |
| `prompt` | `FORMAT` / `BUDGET` / 纯 `ASSERTION` | 改指令分层、rubric、few-shot |
| `unknown` | 没有任何失败分类 | 先补埋点，别急着改代码 |

**`unknown` 不是第五层，是「证据不足」。** 脚本永远返回 0，因为它不是门禁，是给人读的报告。

---

## 5. `make eval` 的串联

```mermaid
flowchart LR
    A["make eval"] --> B["check<br/>lint + mypy + pytest"]
    B --> C["golden<br/>validate_golden.py"]
    C --> D["run-eval-judge<br/>run_eval.py --judge"]
    D --> E["gate<br/>regression_gate.py<br/>--current evals/history/&lt;WEEK&gt;-eval.json"]
    E --> F{"任何一步非 0 ?"}
    F -->|是| G["make 失败"]
    F -->|否| H["通过"]
```

**门禁前面那条必须是 `run-eval-judge`，不能退化成 `run-eval`。** 两者写的是同一个文件 `evals/history/<WEEK>-eval.json`，谁后跑谁说了算。一旦退化成 `run-eval`，`judge` 和 `ragas` 块会被冲成 `null`，下一期对比时 `judge_score`、`faithfulness` 全部变成「本期缺失或基线为 0 → skipped」，**门禁静默通过**。离线档 judge 是规则基线、零成本，没有理由不带。

`gate` 里的 `--current` 是显式路径，不靠「取最新一期」猜——CI 里猜错文件比报错更难查。

---

## 6. 五处容易读错的地方

1. **`skipped` 不影响退出码。** 只有 `failed + interrupted` 会让 `run_eval` 返回 1。一个 90% 被跳过的批次可以「通过」，所以要同时看 `skip_rate`。
2. **`interrupted` 不进 `success_rate` 分母。** 上游 5xx / 限流 / 鉴权失败记 `interrupted`；把它算成答错，会让团队去调 prompt 而不是看厂商状态页。
3. **`passed=True` 不等于「都验过了」。** 必须看 `GateVerdict.compared` 和 `skipped`。`compared=[]` 配 `passed=True` 意味着「一个都没比」，和「全部通过」是两件事——这也是这两个字段被强制落盘的原因。
4. **归因表的置信度是自评，不是统计量。** 0.9 表示「证据强」，0.4 表示「只能猜」。`unknown` 行的正确动作是补埋点，不是改代码。
5. **`LogCapture` 来自 W1 的 `bench_baseline.py`。** `run_eval.py` 是 `from evals.scripts.w1.bench_baseline import LogCapture`，跨周复用而非另写一份——它专门解析 `agent_framework.request` 的 JSON 行。

---

## 7. 索引

| 文件 | 关键符号 | 职责 |
|---|---|---|
| `evals/scripts/w3/run_eval.py` | `main` / `_run` / `run_offline` / `run_online` / `evaluate` / `_invoke` / `check` / `_check_log` / `_result` / `build_manifest` / `prompt_snapshot` / `snapshot` / `render_markdown` | 批量跑、断言、算指标、钉版本、落盘（1446 行） |
| `evals/scripts/w3/offline_fixtures.py` | `build_offline_gateway` / `SingleClientRegistry` / `MockLLMClient` / `error_client` | 构造离线网关 |
| `evals/scripts/w3/classify_failures.py` | `FailureCategory` / `classify` / `summarize` / `is_reliability_code` | 失败分类（码表本体在 `agent_framework.error_codes`） |
| `evals/scripts/w3/validate_golden.py` | `load` / `check_case` / `check_references` / `check_dataset` | golden 集自检（`make golden`），含 `split` 枚举与 holdout 存在性 |
| `evals/metrics.py` | `CaseStatus` / `CaseMetrics` / `EvalResult` / `TaskMetrics` / `aggregate` | 指标口径与聚合 |
| `evals/scripts/w4/regression_gate.py` | `GateRule` / `DEFAULT_RULES` / `evaluate` / `_check` / `build_baseline` | 回归门禁（当前仍 pass/fail，四分判定属 P3） |
| `evals/scripts/w4/judge_agreement.py` | `_run` / `score_all` / `collect_gaps` / `evaluate_rows` / `render_report` | judge 一致性 + 三类失败分列 |
| `evals/scripts/w4/attribute_failure.py` | `Layer` / `Signals` / `attribute` / `from_case_payload` | 四层归因 |
| `prompts/` + `agent_framework/prompts/registry.py` | `PromptRegistry` / `apply_pins` / `env_pins` / `bind_observability` | prompt 内容寻址版本与回滚 |
| `evals/scripts/w12/prompt_promote.py`、`prompt_lineage.py` | 发布闸门 / `prompts/LINEAGE.md` | prompt 发布与血缘台账 |
| `Makefile` | `check` / `golden` / `run-eval` / `run-eval-judge` / `gate` / `baseline-snapshot` / `judge-agreement` / `eval` / `prompts` | 命令入口与依赖顺序 |

---

## 8. 文档层级（读到当前实现时先确认自己站在哪一层）

| 层 | 载体 | 回答什么 |
|---|---|---|
| 上位约束 | `desgin/Observability & Eval.md` | 应然：红线、分层、判分口径、裁决顺序、设计合规检查 |
| 落地路线 | `desgin/eval-evolution-design.md` | P0–P3 的阶段目标、验收与当前缺口 |
| 目标态 | `desgin/OpenTelemetry.md` | 触发引入检查单后才实施的可观测架构 |
| **当前事实（评测链路）** | **本文** | 代码里现在有什么：脚本 / 函数 / 命令 / 产物 / 退出码 |
| 当前事实（运行时观测） | `docs/adr/adr-w13-runtime-observability-01.md` + `desgin/OpenTelemetry.md` §0 | 四级 Span 树 / Events / 采样 / 批量 / agent loop 端点已落地；OTel SDK 与 Collector 仍是目标态 |
| 导航 | `docs/notes/reading-guide.md` | 按什么顺序读、编号链、常见误读 |
| 历史动机 | `docs/w3/`、`docs/w4/`、`docs/adr/` | 当时为什么这么定（行号与命令输出按当时版本保留） |

冲突时的顺序：**上位约束 > 本文（当前事实）> 历史文档**。历史文档里出现过时的行号或路径，以本文为准；本文与上位纲领冲突，先改代码或走「改纲领 → 同步下位」流程。

**相关**：指标口径见 `docs/w3/metric-spec-02.md`；RAGAS 语义见 `docs/w4/metric-spec-ragas-03.md`；归因实操见 `docs/w4/root-cause-playbook-05.md`；阅读路线见 `docs/notes/reading-guide.md`；决策动机见 `docs/adr/adr-w3-eval-scope-03.md`、`adr-w3-trace-backend-04.md`、`adr-w4-judge-design-02.md`、`adr-w4-gate-threshold-04.md`。
