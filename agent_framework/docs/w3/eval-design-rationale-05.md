# W3 / W4 评测体系：六条设计思路

> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`（域内纲领，§4 红线是本文六条思路的上位表述）；落地路线 `desgin/eval-evolution-design.md`；**当前代码事实**以 `docs/notes/w3-w4-call-chains.md` 为唯一入口。本文是 W3/W4 时期的**设计动机复盘**，§2 引用的代码行号按当时版本保留，不要按行号去当前代码里找符号。

> 面向：代码已经跑通、想弄清楚「为什么每个 `if` 都这么写」的人。
> 本文只讲**设计思路**（为什么这样设计）；按什么顺序读代码、三条实测命令、常见误读，见 `../notes/reading-guide.md` 的 W3 / W4 阅读路线。
> 契约真相源：`../architecture.md`；口径真相源：`metric-spec-02.md`、`../w4/metric-spec-ragas-03.md`。

## 0. 一句话定位

| 周 | 解决什么问题 | 类比 | 检查点（ROADEMAP） |
|---|---|---|---|
| **W3** | 把"系统没坏"升级为"好到什么程度" | 加装**仪表盘** | `make eval` 一条命令出报告，数字可复现 |
| **W4** | 把"好到什么程度"升级为"改坏了会被拦住 + 坏了知道为什么" | 加装**刹车 + 诊断仪** | 有护栏；3 篇「现象 → 根因 → 量化改进」案例 |

判断自己有没有读懂，只需回答一个问题：**一个 `judge_score` 从 1.92 掉到 1.61，这份体系能不能告诉你"该改哪一层"，以及"这次该不该拦下合并"？**
W3 负责让这个数字存在且可信，W4 负责让它真的产生后果。

## 1. 为什么 W3/W4 没有自己的入口

因为读代码的习惯是"从入口顺着调用链往下读"，而 W3/W4 **没有自己的请求入口**。它们站在三条既有链路上：

```
/v1/draft ──┐
            ├─→ LLMGateway.chat() ─→ RequestLog ─→ span ─→ TraceExporter
run_eval ───┘       ↑                                       ├─ Noop（默认）
                    │                                       └─ Langfuse（W3 D4）
          产品与评测共用同一个入口，不是两套系统
```

所以正确的读法是**逆着数据流读**：先读"结果长什么样"（`metrics.py` 的四个 dataclass），再读"怎么算出来的"（`run_eval.py` 三个函数），最后读"算出来给谁用"（`regression_gate.py` / `attribute_failure.py`）。

## 2. 六条设计思路（每个 `if` 的来源）

### 2.1 指标只认一个来源：`RequestLog`

`CaseMetrics.from_request_log()`（`evals/metrics.py:97`）的注释写得很直白：

> 对缺失字段一律给默认值而不是抛错：日志字段随版本增删（W1 的 18 项 → W2 的 20 项），
> 读取方必须能读旧日志，否则 W11 的历史曲线一改结构就断。

这解释了两件事：
- 为什么评测代码里**搜不到 `time.monotonic()`**——自己计时就会产生第二套延迟定义，趋势曲线从那一刻起断裂；
- 为什么读旧 json 不会报错而是拿到 `None`。

**反过来验证边界**：在 `evals/` 里搜 `httpx` 或 `import openai`，应该是 0 命中。命中即说明有人绕过 gateway 自己发请求，计量和 trace 同时失效。

### 2.2 四态机决定的是**分母**，不是标签

`CaseStatus`（`metrics.py:44`）只有四个值，但关键在 `counts_toward_success`（`metrics.py:53`）：

```python
return self in (CaseStatus.PASSED, CaseStatus.FAILED)
```

`interrupted`（上游 5xx、超时）**分子分母都不进**。理由：**可靠性问题不能污染质量结论**。
如果上游抖一下就把成功率拉低到 60%，你会去查提示词，而真正该做的是看厂商状态页。

`skipped`（离线档没跑）同理——它连 `RequestLog` 都没有（`CaseMetrics.has_log`，`metrics.py:87`）。
注意 `has_log` 的判断是 `latency_ms is not None`，不是"日志对象存在"：**有日志但没延迟 = 埋点坏了**，不是"这条很快"。

### 2.3 `None` 与 `0.0` 是两个不同的结论

这条在三个地方重复出现，是整套体系里最容易写错的一处：

| 字段 | `None` 含义 | `0.0` 含义 |
|---|---|---|
| `CaseMetrics.cost` | 没有成本数据（离线夹具不计价） | 免费 / 零用量 |
| `RagasScores.*`（`metrics.py:122`） | 这条算不了（无 references、答案为空）→ **不进均值** | 算了，一条都没被支撑 → **进均值** |
| `judge_score` | 没评（没 key / 离线档） | 评了，得 0 分 |

把前者当 0，会让"数据集里一半 case 没引用"看起来像"faithfulness 掉到 0.5"。
`RagasScores` 还额外记 `method`（`lexical` / `llm`）——同一个 0.72，LLM 判定和词面匹配的可信度差一个档，报告不写这个方法，读者无法判断这个数字值多少。

### 2.4 评测是"另一个调用方"，不是"另一套系统"

`run_eval` 通过 `build_gateway_or_raise()`（`run_eval.py:661`）拿 `LLMGateway`；`LLMJudge` 也走 gateway 的 strong alias。
所以整份评测代码里没有重试、没有计量、没有 HTTP——它和 `/v1/draft` 是同一个入口的两个用户。

好处是评测顺带验证了产品链路；代价是评测必须**钉 alias + `temperature=0`**（ADR-009），否则同一个 case 两次跑出两个分，后面所有"改善"都无法归因。

### 2.5 门禁只拦"回归"，不拦"绝对水平"

`DEFAULT_RULES`（`regression_gate.py:85`）：

```python
GateRule("success_rate",    HIGHER, 0.05)                              # 必判
GateRule("latency_p95_ms",  LOWER,  0.20, min_absolute=5.0, required=False)
GateRule("cost_per_task",   LOWER,  0.15, required=False)
GateRule("judge_score",     HIGHER, 0.05, required=False)
GateRule("faithfulness",    HIGHER, 0.10, required=False)
GateRule("tool_error_rate", LOWER,  0.50, required=False)
```

三处设计都在 `GateRule` 的 docstring 里（`regression_gate.py:63`）：
- `max_regression` 是**相对**比例。0.05 = "不许比基线差 5%"——**不是**"成功率必须 ≥ 95%"。后者是 DoD，不是门禁；混用会让基线很差时的合并被无故拦下。
- `min_absolute` 只对"越低越好"的指标生效，防止小基数过敏（p95 从 40ms 到 48ms 是 +20%，但不值得拦）。
- `required=False` = "基线里没有这个指标就不判"。离线档没有 `judge_score`，不设这个就会每次都 fail。

另有 `WARNING_RULES`（`regression_gate.py:96`）单独装 `interrupted_rate`：**只告警不 fail**，与 §2.2 同一口径。

### 2.6 四层归因里 `UNKNOWN` 不是"第五层"

`Layer`（`attribute_failure.py:50`）有 5 个值，但语义只有 4 层：

```python
RETRIEVAL → 查 chunk / 召回 / 重排（W5–W6）
PROMPT    → 改指令分层、rubric、few-shot（W7/W10）
TOOL      → 查工具 schema 描述、参数校验、权限（W8）
MODEL     → 查 fallback / 重试 / 降级，先看厂商状态页（W11）
UNKNOWN   → 先补埋点，缺哪个 span 就补哪个，别急着改代码
```

`UNKNOWN` 是"**证据不足**"，它的正确处理是补埋点，不是猜一个层然后改代码。这条决定了归因的可信度：允许猜，就等于允许把模型问题归到提示词上，然后白改一周。

## 3. 与之前代码的接缝只有三处

| 接缝 | 上游（W1/W2） | W3/W4 怎么用 |
|---|---|---|
| **模型路由** | `models.yaml` 的 alias（ADR-009） | 评测钉 `alias` + `temperature=0`，不钉 wire 名 |
| **观测数据** | `observability.RequestLog` + `tracing.span` | 所有指标和归因证据的唯一来源 |
| **历史快照** | `evals/history/*.json` | W3 写、W4 门禁读；W11 成本看板、W12 趋势图也读它 |

新增的东西只有一类：**往这三条链路上挂消费者**（judge、ragas、gate、attribution、exporter）。
理解了这点，`git log` 里 W3/W4 那两周为什么 `packages/` 几乎没动，就不奇怪了。

## 4. 相关文档

| 文档 | 内容 |
|---|---|
| `../notes/reading-guide.md` | W3 / W4 阅读路线、三条实测命令、常见误读与自测题 |
| `w3-tasks-01.md` | W1–W2 交付物与 W3 的接缝表 |
| `metric-spec-02.md` | 指标口径：分子 / 分母 / 数据来源 |
| `../adr/adr-w3-eval-scope-03.md` | 为什么评测只做这些，不做什么 |
| `../adr/adr-w3-trace-backend-04.md` | 为什么协议与实现分离、默认 Noop |
| `../w4/metric-spec-ragas-03.md` | RAGAS 三指标口径与 `None` 语义 |
| `../adr/adr-w4-judge-design-02.md` | Judge 为什么走 gateway、为什么钉 alias |
| `../adr/adr-w4-gate-threshold-04.md` | 相对阈值与 `min_absolute` 的取值依据 |
| `../w4/root-cause-playbook-05.md` | 四层归因的实操手册 |
| `../w4/w3-w4-eval-rationale-09.md` | 设计依据的文献溯源（理论脉络） |
| `../notes/llm-gateway-chat.md` | 上游：`LLMGateway.chat()` 逐行注释 |
| `../notes/w3-w4-call-chains.md` | **当前代码事实唯一入口**：脚本、函数、命令、产物、退出码 |
| `../../desgin/Observability & Eval.md` | **上位纲领**：域内红线、判分口径、裁决顺序、设计合规检查 |
| `../../desgin/eval-evolution-design.md` | 评测演进路线 P0–P3 与每阶段验收 |
| `../../desgin/OpenTelemetry.md` | 目标态可观测架构与引入条件（当前不实施） |
| `../../ops/RUNBOOK.md` §9 | 一分钟自检：改完代码先跑这个 |

---

> **阅读顺序 5/5** · W3/W4 评测体系的六条设计思路（W3 收口）
> **为什么排在这里**：W3 的 4 篇文档回答了"评什么、怎么算、为什么这样分档"，本文把这套体系背后的设计动机收束成六条可迁移的原则——进入 W4 之前先立起这六条，后面 judge、门禁、归因的每个 `if` 才有依据；W4 收尾的 `../w4/w3-w4-eval-rationale-09.md` 再从理论脉络回填一遍。
> **阅读链**：上一篇 `../adr/adr-w3-trace-backend-04.md` → 下一篇 `../w4/w4-tasks-01.md`（进入 W4）
