# ADR-W13-01：运行时观测按四级 Span 树落地

> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`（L1，尤其 R2 观测不侵入主链路、R3 语义口径唯一、R8 版本必须钉死）；目标态 `desgin/OpenTelemetry.md`（L2，本文**不触发**其 §10 引入检查单）；**运行时观测当前代码事实**以本文决策表 + `desgin/OpenTelemetry.md` §0 状态表 + `packages/agent_framework/tests/w13/` 为准，`docs/notes/w3-w4-call-chains.md` 是离线评测链路的当前事实入口。本文记录本次「运行时观测整体按设计落地」的决策，正文不因后续实现改写；实施状态见文末。

- 状态：已采纳（2026-W50）
- 取代：`adr-w3-trace-backend-04.md` **决策 1 的「Span 字段一个字不改」条款**；该 ADR 决策 2–5 继续有效
- 相关：`tracing.py`、`semantics.py`、`exporters/pipeline.py`、`exporters/langfuse.py`、`server/middleware.py`、`server/routes_agent.py`
- 影响面：W4 失败归因、W10 安全审计、W11 成本看板、W9 编排范式的线上宿主

---

## 上下文

W48–W50 的核查结论：运行时主链路只在 `llm/client.py` 埋了两处 `llm.call`，agent loop（`planner/` / `multi_agent/`）只在测试与离线对比脚本里装配，生产 HTTP 服务没有 loop 宿主；`trace_sample_ratio` 进了 `Settings` 但全仓零引用；产品侧 `growth_agent/app.py` 没有装配 exporter，span 全部落到 `NoopExporter`。上位文档 §3.1 要求的四级树、Span Events、checkpoint 绑定、非阻塞批量导出均只停留在文字。

用户已明确两项前置决定：**正式把 `llm.call` 换成四级命名**、**把 W9 planner/agent loop 接进 HTTP 服务**，并按 ①–⑧ 顺序实施、同步修改文档。

---

## 决策 1 · 四级 Span 命名正式落地（修订 ADR-W3-02 决策 1）

`agent.run` / `agent.step.{index}` / `gen_ai.chat` / `tool.execute.{name}` 成为**当前实现**的真实 Span 名，不再是目标态语义：

| 层级 | 名称 | 埋点位置 |
|---|---|---|
| L1 | `agent.run` | `server/middleware.py`（root，覆盖整次 HTTP 含流式 body）、`queue/inmemory.py`（后台任务） |
| L2 | `agent.step.{index}` | `planner/react.py`、`planner/plan_execute.py`、`multi_agent/supervisor.py` 每轮循环 |
| L3 | `gen_ai.chat` | `llm/client.py` 两处（替代 `llm.call`，重试一次仍一个 span） |
| L4 | `tool.execute.{name}` | `skills/executor.py::execute`（唯一执行出口，检索类标 `retriever`） |

`Span` 因此新增 `kind` / `events` / `sampled` 字段与 `add_event()` 方法。**ADR-W3-02 决策 1 的字段冻结条款就此被取代**，理由：四级语义与 Span Events 是上位文档 §3.1/§3.2 的硬要求，下位 ADR 不能阻挡 L1 落地；其余四条决策（缺 key 降级、失败自禁用、默认不采正文、不引 SDK）一字不改。旧名兼容映射集中在 `semantics.LEGACY_NAMES`，供旧报告与归因脚本读取，不在新埋点里再写一份。

## 决策 2 · 语义属性只有一份表（R3）

新增 `semantics.py`：`SpanKind`、四级名称构造函数、`gen_ai.*` / `langfuse.*` / `agent.*` / `tool.*` 属性键、Span Event 名、`OBSERVATION_TYPE` 映射、`LEGACY_NAMES`。埋点方与 `exporters/langfuse.py` 都从这张表取键，**新增字段先补表再改埋点**。`OpenTelemetry.md` §3.1 的属性表是设计口径，两张表一一对应，冲突时先改设计再改代码。

`RequestLog` 的既有 18 个字段语义一个字不动（`ops/slo.py`、W11 成本看板、历史日志都读它）。run 级聚合（`agent.total_cost` / `agent.total_tokens` / `agent.total_steps` / `agent.latency_ms` / `agent.finish_reason`）写进 **root span 属性**，不发第二条结构化日志，避免 SLO 重复计数。注意 `RequestLog.finish_reason` 是模型 finish reason（`stop` / `error`），与 `agent.finish_reason`（`completed` / `max_steps` / `interrupted` / `error`）同名不同义，映射表里已分别注明。

## 决策 3 · Span Events 走「当前 span」，不层层传参

`tracing.py` 增加 `current_span()` 与 `add_event()`（无当前 span 时静默 no-op）。三类事件按 §3.2 落地：

- `gen_ai.first_token`：`llm/client.py` 流式首 token 处；
- `agent.guardrail.triggered`：`guardrails/pipeline.py` 的 `_fail` / `_approve`；
- `agent.human_approval`：`guardrails/hitl.py` 的 `_emit`。

事件是 Span 上的独立结构，**不是** attributes；ADR-W3-02「`first_token_ms` 不在 span 属性里」的意图（不造第二个来源）保留，实现上既有属性不删除，只新增事件。

## 决策 4 · 按 trace 尾部采样 + 有界队列批量导出（R2 / C8）

新增 `exporters/pipeline.py::TracePipeline`，实现 `TraceExporter.export(spans)`：

- `export()` 只做内存入队，**立即返回**，网络 POST 在后台 drain 任务里完成；`tracing._safe_export` 的异常兜底保持不变；
- 按 `trace_id` 缓冲整棵树，root span（`parent_span_id is None`）到达时一次性决定整条 trace 去留；错误 / 超慢请求 100% 保留，其余按 `trace_sample_ratio` 用 `sha256(trace_id)` 确定性抽样（同配置可复现，避免 R8 口径漂移）；**不按单 span 采样**，否则树会断；
- 有界队列（默认 4096 条）满时丢最旧并累加 `dropped` 计数，绝不阻塞业务线程；
- `aclose()` 排空 pending 与队列，应用 lifespan 负责调用；delegate 失败由 `TracePipeline` 与 `LangfuseExporter` 双层兜住。

Collector 侧的脱敏 / 尾部采样 / 大载荷卸载 / spanmetrics 仍是 `OpenTelemetry.md` 的目标态，本次**不引入 OTel SDK、不部署 Collector、不做 W3C `traceparent` 跨进程传播**。§10 检查单仍未触发（评测闭环 P1/P2 未完成、无跨进程排障常态需求）。

## 决策 5 · agent loop 接进 HTTP 服务

新增 `server/routes_agent.py`（`POST /v1/agent/run`）与 `server/agent_runtime.py`：装配 `LLMReasoner`（走 `LLMGateway.chat(ChatCall)`，自动获得 `gen_ai.chat` span 与 RequestLog）、`StepRunner` + `SkillExecutor`（内置 Skill 库 + 进程内 MCP server）、`PlanExecutePlanner` + `AutonomyBudget`。这样 `agent.step` / `tool.execute` 两层在生产里才有宿主，四级树不是纸面结构。

`planner/reasoners.py::LLMReasoner._ask()` 原先直调裸 `LLMClient.chat()`，绕过网关、不产 span、不产 RequestLog；改为优先走 `LLMGateway`，保留裸 adapter 分支以兼容离线脚本。进程内 MCP server 是确定性桩（结果带 `synthetic: true` 语义），接真传输只需换 `clients`，不改编排层。

`state.checkpoint_id` 当前用 `trace_id:turn` 作为**逻辑**回放点；接 `memory/short_term.py` 的真实 `Checkpoint` 时替换为真实 id，字段口径不变。

## 决策 6 · 隐私与主体维度

`server/middleware.py` 从 `x-session-id` / `x-user-id` / `x-tenant-id` 解析主体维度（字符集校验，不合法即忽略），经 `observability.run_scope()` 设为 contextvar，写入 root span 与 Langfuse trace metadata。`langfuse_capture_content` 进 `Settings`，默认 `False`；`_sanitize()` 对 `langfuse.observation.input` / `output` / `arguments` 默认只留 `{len, sha256[:8]}`。需要全文必须显式授权并在部署配置里单独打开（沿用 ADR-W3-02 决策 4）。

---

## §6 Design Contract 开工检查（C1–C10）

| # | 结论 |
|---|---|
| C1 归属 | 属 L3 实现层 + 本 ADR；不改 L1 的分层、判分口径、红线。`OpenTelemetry.md` 只更新状态表与配置面，仍不定义评测流程 |
| C2 变量控制 | 本次是采集侧改造，不跑 A/B、不产出质量分数；离线评测默认 `split=regression` 且 `--include-holdout` 才 54 条，口径未动 |
| C3 版本 | `RequestLog` 18 字段语义钉死；run manifest 六类版本字段不动；新增 `semantics.py` 是口径表而非数据集/模型/Judge 版本；旧报告 `load_metrics()` / `series_from_eval()` 继续可读，`LEGACY_NAMES` 兼容旧 span 名；`trace_sample_ratio` 用确定性哈希，同配置重跑结果一致 |
| C4 判据 | 不涉及判分；规则判据 / Rubric Judge 的优先级未改 |
| C5 失败分类 | 不新增判据；`RequestLog` 仍是每次 LLM 调用一条，run 级聚合不另发日志；评价失败/采集缺失仍由评测报告分列 |
| C6 样本 | 不新增 golden case；`source_trace_id` 的回流入口保留在 `run_eval.py`，本次不接通（属 P1） |
| C7 隐私 | 默认 `capture_content=False`；新增 input/output/arguments 进脱敏名单；主体维度只取校验过的 header，正文不落盘；`_sanitize` 的长度兜底保留 |
| C8 降级 | `TracePipeline.export()` 非阻塞、有界队列、丢最旧；`_safe_export()` + `LangfuseExporter` 双层异常兜底；缺 key 仍返回 `NoopExporter`；`aclose()` 在 lifespan 排空。后端挂掉不影响主链路 |
| C9 证据 | 本次产出的是 trace 证据，不是发布决策；发布与否仍由人决定（R9） |
| C10 冲突 | **唯一冲突**：ADR-W3-02 决策 1 冻结 `Span` 字段。处理：本文决策 1 明确取代该条款，并在 ADR-W3-02「后续演化」加指向；L1 §3.1 现状句同步改写为四级命名已落地，L2 §0 状态表同步。L1 红线本身未改，无需修订上位文档 |

---

## 验证与影响面

- 验证：`make lint`、`make type`、`make prompts`、全量 `pytest`；新增 `tests/w13/` 覆盖四级树、事件、按 trace 采样、非阻塞批量、缺 key 降级、隐私默认、loop 端点。
- 不改变：`run_eval.py` / `regression_gate.py` / `llm_judge.py` 的判分口径；`ops/slo.py` 的数据源；`make eval` 的产物文件名；旧 `*-eval.json` 的可读性。
- 未做（明确记录）：OTel SDK / Collector / W3C 传播 / spanmetrics / Langfuse Dataset 回流 UI / 真实用户反馈渠道。这些由 `OpenTelemetry.md` §10 检查单裁决。

### 实施状态（2026-W50 收尾）

①–⑧ 已按用户指定顺序全部完成，结论仍是「按设计落地、但检查单未触发」：

| 步骤 | 落点 |
|---|---|
| ① 定口径 | 本文 + L1 §1.2/§3.0/§3.1/§7.1/R3 + L2 顶部说明与 §0 状态表 + `adr-w3-trace-backend-04.md` 后续演化（C10 冲突已声明取代） |
| ② 抽象 | `semantics.py`、`tracing.py`（`kind` / `events` / `sampled` / `add_event` / `current_span`）、`observability.py`（`run_scope` / checkpoint / 主体 contextvar）、`config.py`（三项 trace 配置 + `langfuse_capture_content`）、`exporters/pipeline.py` |
| ③ root span 与产品装配 | `server/middleware.py`、`queue/inmemory.py`；框架 `server/app.py` 与产品 `growth_agent/app.py` 都改走 `build_pipeline` 并在 lifespan `aclose()` |
| ④ 改名与事件 | `llm/client.py` 两处 `gen_ai.chat` + 首 token 事件；`guardrails/pipeline.py` / `hitl.py` 补护栏与审批事件 |
| ⑤ step / tool 与 loop 接入 | `planner/react.py`、`plan_execute.py`、`multi_agent/supervisor.py`、`skills/executor.py`；`planner/reasoners.py::LLMReasoner` 改走 `LLMGateway`；`server/agent_runtime.py` + `routes_agent.py`（`POST /v1/agent/run`） |
| ⑥ 映射与采样 | `exporters/langfuse.py`（`langfuse.observation.type`、`span.events`、root 由 `parent_span_id is None` 认、trace metadata 写主体与 run 聚合、正文默认指纹化） |
| ⑦ 测试 | `tests/w2/test_tracing.py` 与 `tests/w3/test_langfuse_exporter.py` 断言改用四级命名；新增 `tests/w13/` 20 条；`make lint` / `make type`（148 文件）/ `make prompts` / 全量 pytest 全绿 |
| ⑧ L3 文档同步 | `docs/notes/w3-w4-call-chains.md`、`reading-guide.md`、`llm-gateway-chat.md`、`docs/w12/framework-api-02.md`、`docs/w2/w2-tasks.md`、`docs/w3/w3-tasks-01.md`、`docs/log.md`、`evals/scripts/w2/w2_e2e_check.py`、`desgin/eval-evolution-design.md` §9.4 |

三处收尾修正（不属决策变更，只让代码与文档自洽）：

- **公共 API 审计**：新增符号触发 `test_audit_script_passes` 失败。按「补导出、不放宽审计」处理——顶层 `__init__.py` 导出 `configure_exporter`（13 → 14 个），`server/__init__.py` 导出 `build_agent_runtime` / `AgentRuntime` / `router`，产品侧 `growth_agent/app.py` 改从子包浅路径 import。`--check` 恢复全绿。
- **`span()` 签名**：为过 mypy 把控制参数与动态属性分离，新增 `attributes: dict[str, Any] | None` 参数（直接 kwargs 仍由 `**extra` 接住），8 处 `**{...}` 改为 `attributes={...}`；`OBSERVATION_TYPE` 的 key 类型由 `dict[SpanKind, str]` 对齐为 `dict[str, str]`（`Span.kind` 是 str）。接口语义未变。
- **口径唯一性**：`LEGACY_NAMES` 只给旧报告读；`tests/w13/` 用 `semantics.py` 常量断言，历史文档里的 `llm.call` / `request` / `task.step` 按 L3 规则保留当时事实并加「已被取代」注。

### 2026-W50 追加：Langfuse v4 端点迁移（W16）

真机验证时发现：Langfuse Cloud 于 **2026-11-16** 关闭了旧 `/api/public/ingestion`（trace/span/generation 事件），任何写入返回 `410 Gone`，只保留 score 事件。这是外部平台升级，不是本设计口径变更。处置：

- `exporters/langfuse.py` 的出口从 legacy ingestion 改为 **OTLP/HTTP** `/api/public/otel/v1/traces`，带 `x-langfuse-ingestion-version: 4` 实时摄取头；每个 `Span` 映射成一个完整、不可变的 OTLP span（不重复导出同一 ID 去"更新"）。
- ④ 的 `langfuse.observation.type`、⑥ 的 Span Events 与 root metadata 口径**不变**：语义类型仍走 `semantics.OBSERVATION_TYPE`；Events 从 `metadata["span.events"]` 改走 OTLP 原生 `events[]`（同一份数据、更标准的载体）；session / user / tenant / run 聚合按 v4 observations-first 要求**复制到每个 span** 的 `langfuse.*` 属性，避免子节点上查不到。
- 四条 W3 约束（缺 key → Noop、失败自禁用、默认不采正文、不引 SDK）**一字未改**：仍然只用 httpx 发一个 POST，不引 `langfuse` SDK 也不引 OTel SDK。决策 5 继续成立。
- `TracePipeline` 的按 trace 尾部采样、非阻塞批量、有界队列在这一层之下，不受出口变更影响；上层埋点一行未动。
- 配置侧注意：`Settings` 读的是 `LANGFUSE_HOST`（无前缀、字段名大写即 env 名），写成 `LANGFUSE_BASE_URL` 会被静默忽略并退回默认 EU 区；US 区须显式填 `https://us.cloud.langfuse.com`。

---

> **阅读顺序**：`desgin/Observability & Eval.md` §6 → 本文 → `desgin/OpenTelemetry.md` §0（运行时观测现状）与 `docs/notes/w3-w4-call-chains.md`（评测链路当前事实）→ `docs/adr/adr-w3-trace-backend-04.md`（历史决策与隐私边界）。
