# OpenTelemetry + Langfuse 可观测方案：目标态蓝图与引入条件

> **上位文档**：同目录 `Observability & Eval.md`（L1 域内纲领）。本文只定义目标态可观测架构与引入条件；本文 §1 原则是上位文档 §4 红线在采集侧的展开，分层、判分口径与裁决顺序以上位文档为准，冲突时先修订上位文档再同步本文。
> **当前代码事实**：以 `docs/notes/w3-w4-call-chains.md` 为唯一入口；本文第 0 节是「目标态 vs 现状」的映射，不是实现说明。
> **状态：目标态设计，不是当前实现。**
> 当前项目**不引入 OpenTelemetry**。`tracing.py` 与 `exporters/langfuse.py` 已经写明取舍：现阶段只需要回答“一条请求能不能追到内部每一次 LLM 调用”，OTel 的 sampler / batch processor / 跨进程传播属于为还未出现的问题付复杂度。
> **但本文 §3.1 的四级 Span 命名与语义属性已经落地**（ADR-W13-01）：它属于上位文档 §3.1 的运行时观测，用轻量 `Span` + `TracePipeline` 实现，不依赖 OTel SDK。本文其余部分（Collector 治理、W3C 传播、spanmetrics、Langfuse OTLP 入口）仍是目标态。
> 本文保留这套目标态设计，用来回答两个问题：**如果要上 OTel + Langfuse，目标长什么样**；**什么条件下才值得上**。
> 当前阶段的落地路线见同目录的 `eval-evolution-design.md`（P0 版本可复现 → P1 样本闭环 → P2 Judge 可信度 → P3 在线质量与自动回归）。

本文是一份可直接用于技术评审与落地的《通用 Agent 底座可观测与评测系统设计方案（基于 OpenTelemetry + Langfuse 混合架构）》，纯架构与机制设计，不含实现代码。
核心思路是“标准协议采集 + 边缘网关治理 + Langfuse 专项存储与分析 + 场景化视图分析”。
相比单机跑通 SDK，工程化可观测系统需要解决高并发不阻塞主链路、大体积 Prompt 存储膨胀、跨服务（如 MCP / 子 Agent）链路断裂以及指标与追踪联动四大核心问题。

## 0. 现状定位：目标态与当前实现的映射

| 本文目标态 | 项目当前对应 | 状态 |
|---|---|---|
| 四级 Span 树（`agent.run` / `agent.step.{index}` / `gen_ai.chat` / `tool.execute.{name}`） | `semantics.py` 唯一口径表 + `tracing.py` 的 `Span` / `SpanEvent` + `server/middleware.py`（root）+ `planner/`（step）+ `llm/client.py`（generation）+ `skills/executor.py`（tool） | **已落地**：四级语义、Span Events、root 聚合均在轻量 Span 上实现；OTel SDK / Collector 未引入 |
| Collector 脱敏 / 尾部采样 / 大载荷卸载 | `LangfuseExporter` 默认把正文替换成 `{len, sha256[:8]}`，缺 key 降级为 Noop；`exporters/pipeline.py` 做按 trace 的尾部采样与有界队列批量 | **部分**：进程内采样与非阻塞批量已落地；Collector 侧脱敏、保留期、大载荷卸载未做 |
| W3C `traceparent` 跨服务串联 | 无；当前以单机 + 离线回放为主 | **未做**：出现跨进程排障需求再评审 |
| Span-to-Metrics 派生 | `ops/slo.py` 直接从 `RequestLog` 算可用性 / 首 token p95 / 单任务成本 | **已有替代**：不重复埋一套指标 |
| 版本随 Trace 记录 | `RequestLog.prompt_versions`（W12）+ run manifest 的 dataset@version+sha256 / model alias / prompt_versions / judge rubric digest / 工具 schema digest / commit / 配置指纹 | **已落地**：六类版本进 manifest；不含时间戳以保证可复现 |
| 多轮 Agent 编排的线上宿主 | `server/agent_runtime.py`（`LLMReasoner` → `PlanExecutePlanner` → `StepRunner` → `SkillExecutor`）+ `POST /v1/agent/run`；框架与产品 `create_app()` 都装配 `AgentRuntime`，工具默认只接只读 `search` / `fetch` | **已落地**：W9 planner 不再只活在测试与离线脚本里，step / tool 两层在生产有宿主。W14 起 `AgentRuntime` 可注入 clients / principal / session_store / planner_factory，长任务走 `POST /v1/agent/tasks` 复用同一队列（`ADR-W14-01`） |
| 主体维度 / 逻辑回放点 / 时间点事件 | `observability.run_scope()`（session / user / tenant）、`bind_checkpoint()`（`trace_id:turn`）、`tracing.add_event()`；Langfuse trace metadata 写主体与 run 聚合，`span.events` 写事件 | **已落地**：checkpoint 仍是逻辑点，未接 `memory/short_term.py` 的真实 `Checkpoint` |
| Trace-to-Dataset 回流 | `evals/golden/golden_v1.jsonl` 54 条静态集 | **未接通**：样本没有 `source_trace_id`，日常回归集与验收集未隔离（见评测方案 P1） |
| 反馈 / Judge / 回归闭环 | `llm_judge.py` + `judge_agreement.py` + `regression_gate.py` | **部分**：有系数与门禁，缺校准集冻结、TPR/TNR、回归四分判定（见评测方案 P2/P3） |

**结论**：下面这套方案描述的是目标态，不是已经存在的能力。当前工作优先把评测闭环接通；OTel 的引入条件见文末第 10 节。运行时观测（四级树 / Events / 采样 / 批量）已在轻量 Span 上补齐，框架与产品两个进程都装配了 `TracePipeline`，契约证据在 `tests/w13/`（20 条）与改名后的 `tests/w2` / `tests/w3` 断言里；这**不等于**检查单触发：检查单第 5 条（评测闭环 P0–P2）仍未满足，P1/P2 前不引入 OTel。

## 1. 设计目标与核心原则

1. **零厂商锁定（Vendor-Neutral）**：底座内核仅依赖内部抽象契约，底层通过标准 OTel 协议采集，确保未来可平滑切换至自研后端，上层业务零改动。
2. **零侵入与非阻塞（Zero-Intrusion & Non-Blocking）**：埋点完全织入底座生命周期中间件；采集链路采用异步批量与背压保护，可观测系统抖动或宕机绝对不影响 Agent 主对话流程。
3. **AI 语义完备与全链路串联**：既能还原大模型的 Prompt、思考过程、Token 消耗与多轮推理轨迹，又能通过 W3C Trace Context 串联下游微服务、数据库与远程 MCP Server。
4. **观测与评测闭环（Data Flywheel）**：打通“线上异常发现 → 脱敏沉淀为黄金测试集 → 离线自动化回归评测 → 门禁卡点”的完整工程闭环。

## 2. 总体架构与数据流转

系统采用“四层解耦管道架构”，将采集、治理、存储与业务应用彻底分离：

```text
[Agent 底座运行时] —— OTLP/gRPC 或 OTLP/HTTP(Protobuf)，异步零阻塞 ——▶
[OTel Collector 网关层] —— 脱敏 / 采样 / 属性裁剪 / 大载荷卸载 / 协议转换与路由分流 ——▶
    ├──▶ [AI 专项存储与分析：Langfuse] ——▶ 单次排障、树状瀑布流、BadCase 导出、数据集与评分
    │      ClickHouse（Trace 明细）/ PostgreSQL（元数据·数据集·评分）/ Redis（异步队列）
    └──▶ [基础设施监控：Prometheus / VictoriaMetrics] ——▶ Token 成本大盘、P95 延迟、错误率告警
```

分层职责：

- **采集层**：抽象 Tracer / Span 契约 + 生命周期自动埋点中间件；异步内存环形缓冲区（Ring Buffer）+ OTel SDK 适配器。
- **治理层**：独立边缘网关集群，承担隐私脱敏、尾部采样、Span 转 Metrics 实时派生（详见第 4 节）。
- **存储层（主线：Langfuse）**：ClickHouse 存 Trace 明细、PostgreSQL 存元数据 / 数据集 / 评分、Redis 作异步队列与缓存；前端原生渲染对话气泡、Token 计费与多轮瀑布流。必要时可切到 Tempo / 自建 ClickHouse 等 OTLP 兼容后端，上层埋点与判分口径不变（接入面见第 6 节）。基础设施指标进 Prometheus / VictoriaMetrics。
- **视图层**：成本大盘、推理轨迹瀑布流、工具健康度与告警（详见第 7 节）。

## 3. 四级 Span 树与语义映射

遵循 OpenTelemetry GenAI Semantic Conventions，并针对 Agent 多轮特性补充专属字段，使通用 OTel 链路在 Langfuse 中精准渲染为 AI 专属视图（对话气泡、Token 计费、多轮瀑布流）。

### 3.1 四级层级树（Trace Tree）

| 层级 | Span | 生命周期 | 核心属性 |
|---|---|---|---|
| Level 1 | `agent.run`（Root Span） | 从接收请求到输出最终回复或触发中断/异常 | `session.id`、`user.id`、`langfuse.trace.metadata.tenant_id`、`agent.name`、`agent.finish_reason`（completed / max_steps / interrupted / error） |
| Level 2 | `agent.step.{index}`（Step Span） | 包裹 Agent Loop 中的单轮“思考—行动—观察” | `agent.step_index`、`state.checkpoint_id`（关联状态机快照，支持线上断点回放） |
| Level 3 | `gen_ai.chat`（Generation Span） | 单次 LLM 请求发出到流式输出完全结束 | `langfuse.observation.type = "generation"`、`gen_ai.system`、`gen_ai.request.model`（用于自动计费）、`gen_ai.usage.input_tokens` / `output_tokens`、`gen_ai.response.finish_reasons`、`langfuse.observation.input`（完整消息历史）、`langfuse.observation.output`（回复与思考过程） |
| Level 4 | `tool.execute.{name}`（Tool Span） | 单个工具、RAG 检索或子 Agent 交接的执行过程 | `langfuse.observation.type = "tool"`（检索类为 `"retriever"`）、`tool.name`、`tool.category`（local / mcp / sub_agent）、`tool.status`、`langfuse.observation.input`（入参 JSON）、`langfuse.observation.output`（返回或报错堆栈） |

### 3.2 关键事件标记（Span Events）

- `gen_ai.first_token`：流式响应收到首个 Token 时触发。流结束时才结束 `gen_ai.chat` Span，从而精确区分“模型首字响应慢”与“输出内容过长”。
- `agent.guardrail.triggered`：触发安全拦截、预算上限或死循环熔断时记录策略名称与原因。
- `agent.human_approval`：触发人机协同（Human-in-the-Loop）挂起与审批恢复的时间点。

### 3.3 上下文透传（Context Propagation）

- **协程内并发隔离**：利用 Python `contextvars`，`asyncio.gather` 并发调用多个工具时，子 Span 自动挂载到当前 `agent.step` 节点下，保持相同 `trace_id` 与正确的父级 `step_span_id`。
- **跨边界链路串联**：调用外部微服务或远程 MCP Server 时，从当前上下文提取 W3C `traceparent` / `tracestate` 注入 HTTP/SSE 请求头，将主 Agent 与下游服务串成同一棵 Trace 树。

### 3.4 语义规范防踩坑

- **禁止将高基数动态值写入 Span Name**：Span 名称必须收敛（用 `tool.execute.query_order` 而不是 `tool.execute.ORD-9527`），动态参数统一放 Attributes / Events，否则指标基数爆炸。

## 4. Collector 边缘治理与稳定性

不建议让 Agent 应用直连数据库，在中间部署独立 OTel Collector 网关承担四项治理职责。

### 4.1 四项治理职责

1. **隐私合规脱敏（PII Redaction）**：数据落盘前，正则掩码身份证号、手机号、邮箱、API Key、Bearer Token 等敏感信息。
2. **智能尾部采样（Tail-based Sampling）**：
   - 100% 全量保留：状态为 ERROR、工具调用失败、推理步数超阈值的长尾任务、端到端耗时超 P95 阈值的慢请求。
   - 比例采样：健康且快速的常规对话按 10% ~ 20% 落盘，降低存储成本。
3. **大载荷分级卸载（Large Payload Offloading）**：单条属性阈值如 64KB；正常 Prompt 与工具出参随 OTel 发送至 Langfuse 便于前端直观查看，超长文档检索上下文、二进制解析结果转存对象存储（S3 / MinIO），Span 属性只留 `s3://...` 引用，防止 Langfuse 的 ClickHouse 写入阻塞。
4. **Span-to-Metrics 派生**：通过 `spanmetrics` 连接器从 Trace 流实时聚合 QPS、延迟直方图、错误率、Token 消耗速率推送至 Prometheus，无需在业务代码里写两套埋点。

### 4.2 背压与降级

- **有界异步队列**：SDK 内部固定容量队列（如 4096 条 Span），后台线程批量发送；队列写满时执行 Drop Oldest 并记录本地丢弃计数器，绝不阻塞业务线程或引发 OOM。同时配置导出超时时间。
- **动态内容采集开关**：配置中心下发 `capture_content`（支持按租户或全局）。洪峰期一键关闭完整 Prompt / 出参采集，仅保留耗时、Token 数、状态码等轻量元数据。

## 5. 混合存储与路由

以 Langfuse 为主线，基础设施指标单独旁路，两者不互相替代。

- **主线：Langfuse（AI 专项存储与分析）**：ClickHouse 存 Trace 明细（按 `tenant_id` / `session_id` / `tool.name` 多维过滤检索、一键导出 BadCase）、PostgreSQL 存元数据 / 数据集 / 评分、Redis 作异步写入队列与缓存。前端原生提供对话气泡、Token 计费与多轮瀑布流，无需自建查询层。
- **备选链路明细存储**：Tempo / 自建 ClickHouse / Arize Phoenix 等 OTLP 兼容后端；Collector 可双写以便对比或平滑迁移，切换时上层埋点不变（见第 6 节）。
- **实时监控与告警**：Prometheus / VictoriaMetrics 存秒级聚合指标，Grafana 大盘与 Alertmanager 告警；这部分不进 Langfuse。

## 6. Langfuse 接入设计

> 本节写的是目标态接入面。当前项目仍由 `LangfuseExporter` 直接导出，尚未部署 Collector；切换前先按第 10 节检查单评审。

### 6.1 接入点

1. **SDK 适配层**：底座内部只依赖抽象 Tracer / Span 契约，OTel SDK 适配器负责把 Span 转成 OTLP；Langfuse 侧通过 `langfuse.observation.*` / `langfuse.trace.metadata.*` 属性承接 AI 语义（见 3.1 节）。换后端只换适配器，上层埋点不动。**当前状态**：抽象契约（`tracing.py` 的 `TraceExporter` / `Span`）与语义属性（`semantics.py` → `exporters/langfuse.py`）已就位，OTel SDK 适配器尚未实现；接 OTel 时只需新增一个适配器，`span()` 调用点不改。
2. **Collector 出口（数据入口）**：Collector 以 OTLP/HTTP（Basic Auth）指向 Langfuse 的 OTLP 端点；脱敏、尾部采样、大载荷卸载全部在 Collector 完成，Langfuse 收到的已是治理后数据，不在 Langfuse 侧重复配一遍。
3. **评测侧入口（回流）**：`langfuse.observation.input` / `output` 是回归评测的取数来源；Dataset、Score 与 `needs_review` 标签是回流入口（见第 8 节）。判分仍以本地 `run_eval` / `regression_gate` / `llm_judge` 为准。

### 6.2 配置面

- **连接与鉴权**：Langfuse endpoint、public / secret key 从环境变量注入，不写进代码或配置库；OTLP 走 Basic Auth。缺 key 时沿用现有降级策略（Noop exporter），不影响主链路。
- **采样与保留**：异常 / 慢请求 100% 保留、正常请求 10% ~ 20%，Collector 侧配置；保留期按租户分级。**当前进程内已落地轻量版**（`exporters/pipeline.py`）：按整条 trace 尾部采样，`trace_sample_ratio` 来自 `Settings`，错误 / 超慢请求全保留，其余用 `sha256(trace_id)` 确定性抽样，整棵树同进同出。切换 Collector 时需重新确认口径，与上位文档 R2 一致。
- **内容采集**：`capture_content` 开关（按租户或全局）决定是否把 Prompt / 工具出参原文送到 `langfuse.observation.input` / `output`；关闭时只留长度与哈希，与现有正文不落盘的默认策略一致。当前由 `Settings.langfuse_capture_content`（默认 `False`）驱动 `build_exporter()`，`input` / `output` / `arguments` 已并入 `_sanitize()` 脱敏名单。
- **属性映射**：3.1 节的属性表是唯一口径；新增字段先补表再改埋点，避免多服务各写一套 `langfuse.*`。
- **数据集划分**：Golden Dataset 按业务线分组，日常回归集与验收集隔离，样本带 `source_trace_id`（见 `eval-evolution-design.md` P1）。

### 6.3 数据流

```text
Agent 埋点 → OTel SDK（contextvars 维持四级树）
          → Collector（脱敏 / 采样 / 大载荷卸载）
              ├→ Langfuse ← OTLP/HTTP
              │    ├ Trace / Span → ClickHouse 明细 → 瀑布流 / 成本视图 / BadCase 导出
              │    ├ 元数据 / Dataset / Score → PostgreSQL
              │    └ 异步写入队列 → Redis
              └→ spanmetrics → Prometheus → Grafana / Alertmanager

回归时：Langfuse Dataset 取样本 → 本地 run_eval 判分 → Score 回写 Langfuse
```

## 7. 场景化视图与告警

| 视图/告警维度 | 核心监控指标 | 告警阈值与处置动作 | 主要受众 |
|---|---|---|---|
| 成本与预算看板 | 按租户/模型统计的 Input/Output Token 消耗、单任务平均费用、日累计费用 | 单租户小时级费用突增超过基线 200% 时触发预警，联动底座配额熔断 | 架构与运维 |
| 性能与延迟看板 | 端到端 P50/P95 延迟、模型首字延迟（TTFT）、各工具平均响应耗时 | TTFT P95 连续 5 分钟超过 3 秒，触发模型网关自动降级或切换备用线路 | 架构与运维 |
| 推理轨迹瀑布流 | 单次 `agent.run` 的时间轴；点击任意 `gen_ai.chat` / `tool.execute` 节点查看完整 Prompt 历史、Reasoning 与工具入参出参 | 按 Trace 下钻排障，不作为告警源 | 研发排障 |
| 工具健康度与循环异常 | 工具调用频次、报错率、超时率、单次运行平均推理步数（Avg Steps）、最大步数截断率 | 某类 Agent 平均步数异常飙升或报错率 > 5%，提示疑似 Prompt 诱导死循环或外部工具故障 | 质量治理 |

## 8. 可观测与评测闭环（Data Flywheel）

> 目标态提醒：这一节假设反馈渠道、Trace 脱敏回流、Dataset 版本化都已就绪。当前项目**没有外部用户反馈渠道**（W11 事故复盘已声明），也没有样本血缘；现阶段的对应落地路径是 `eval-evolution-design.md` 的 P0–P3，尤其是“样本带来源 Trace”“Judge 校准/验证集冻结”“回归报告四分判定”。引入 OTel 之前应先完成 P0–P2，否则只是把不可信的分数更快搬进看板。

依托 Langfuse 的 Dataset 与 Evaluation 能力，构建自动化质量演进闭环：

1. **坏案例自动打标（Bad Case Tagging）**：业务前端的“点踩”反馈通过 `trace_id` 回传为 Langfuse Score；底座触发工具异常、参数校验连续失败或达到最大步数上限时，自动给 Trace 打上 `needs_review` 标签。
2. **一键沉淀黄金测试集（Trace-to-Dataset）**：算法与研发在 Langfuse 界面筛选异常 Trace，审阅当时的输入与工具返回快照，修正期望输出后一键转存至对应业务的 Golden Dataset。
3. **双轨自动化评测流水线（CI/CD Regression）**：
   - **轨迹过程评测（Trajectory Eval）**：确定性规则断言验证工具选择准确率、JSON Schema 合规性、推理步数是否退化。
   - **最终结果评测（Outcome Eval）**：配置评分量规（Rubric），由 LLM-as-a-Judge 评估事实忠实度（有无幻觉）与任务完成度。
   - **发布卡点**：上下文压缩策略、路由逻辑或核心 Prompt 变更时自动触发回归，结果回传 Langfuse 对比大盘，核心指标退化即阻断上线。

## 9. 阶段性落地路线图

前置条件：第 10 节检查单至少满足两条；在此之前先完成 `eval-evolution-design.md` 的 P0–P2。

- **Milestone 1（基础链路打通）**：落地底座抽象 Tracer 接口与 OTel 适配器，部署单机版 Langfuse 与 OTel Collector，实现四级 Span 树采集与基础成本统计。
- **Milestone 2（生产治理加固）**：上线 Collector 脱敏规则、尾部采样策略与 Prometheus 指标派生大盘，完善动态内容采集降级开关与大载荷卸载。
- **Milestone 3（评测闭环运营）**：打通用户反馈回传链路，建立各核心业务线的黄金评测集，将自动化回归评测接入 CI/CD 发布流水线。

---

## 10. 引入 OTel 的条件检查单

建议门槛：以下几条中出现**至少两条**时，才重新评审本文方案并落 ADR；只有一条时继续用现有 `Span` + `LangfuseExporter`。

1. **跨进程排障成为常态**：Agent、后端服务、远程 MCP / 子 Agent 需要归入同一条 Trace，靠日志里的 `trace_id` 手工拼接已经不够。
2. **采集本身开始影响主链路**：流式中断、进程退出丢数据、导出超时拖慢请求，或需要独立背压/采样机制。
3. **自研 exporter 的维护成本超过收益**：多租户隔离、保留期、访问控制、合规审计逐条都要自己写，且已有明确需求。
4. **指标口径需要标准化**：多个服务都要读同一套 GenAI 语义属性，自研字段已经出现不一致。
5. **评测闭环 P0–P2 已完成**：样本有血缘、Judge 已校准、回归能四分判定。未完成前先做 `eval-evolution-design.md`；OTel 只会让不可信的分数更快地进入看板。

引入时也**不替换**现有评测实现：`run_eval` / `regression_gate` / `llm_judge` 继续是唯一判分口径，OTel / Collector 只负责采集、治理与派生指标。

> **本次范围的明确边界**（ADR-W13-01）：四级 Span 命名、语义属性、Span Events、按 trace 采样与有界队列批量导出已在轻量 Span 上落地，属于上位文档 §3.1 的运行时观测；它**没有**引入 OTel SDK / Collector / W3C `traceparent`，也不改变上面五条检查项的判定。检查单第 5 条仍需 P1（样本闭环）与 P2（Judge 可信度）完成后才成立。
