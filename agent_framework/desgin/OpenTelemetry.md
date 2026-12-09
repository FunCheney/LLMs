
基于 OpenTelemetry（OTel）构建通用 Agent 底座的可观测系统，核心思路是“标准协议采集 + 边缘网关治理 + 专用存储分流 + 场景化视图分析”。
相比单机跑通 SDK，工程化可观测系统需要解决高并发不阻塞主链路、大体积 Prompt 存储膨胀、跨服务（如 MCP / 子 Agent）链路断裂以及指标与追踪联动四大核心问题。

一、 总体技术架构设计（4 层流水线）
```text
[Agent 底座运行时] (Python SDK / 抽象 Tracer 接口)
       │  (异步 OTLP/gRPC 推送，零阻塞主流程)
       ▼
[OTel Collector 网关层] (脱敏、采样、属性裁剪、协议转换与路由分流)
       ├───▶ [Trace 链路存储] (ClickHouse / Tempo / Langfuse) ──▶ 单次排障、树状瀑布流、BadCase 导出
       └───▶ [Metrics 指标存储] (Prometheus / VictoriaMetrics) ──▶ Token 成本大盘、P95 延迟、错误率告警

```

二、 核心模块详细设计


1. SDK 采集与语义规范层（Agent Runtime 侧）

在底座内部统一遵循 OpenTelemetry GenAI Semantic Conventions，并针对 Agent 多轮特性补充专属字段：
• 四级 Span 层级树：
	• agent.run（Root Span）：记录 session.id、user.id、tenant.id、agent.name、agent.finish_reason。
	• agent.step.{n}（Step Span）：记录 agent.step_index、state.checkpoint_id（与状态机快照绑定，支持断点回放）。
	• gen_ai.chat（LLM Span）：记录 gen_ai.system、gen_ai.request.model、gen_ai.usage.input_tokens、gen_ai.usage.output_tokens、gen_ai.response.finish_reasons，以及首字延迟事件（gen_ai.first_token）。
	• tool.execute.{name}（Tool Span）：记录 tool.name、tool.type（local / mcp / sub_agent）、tool.status。
• 跨边界上下文透传（Context Propagation）：
	• 协程内并发：依赖 Python contextvars，在使用 asyncio.gather 并行调用多个工具时，自动保持相同的 trace_id 和正确的父级 step_span_id。
	• 跨服务/远程 MCP：通过 W3C traceparent Header 注入远程 HTTP/SSE 请求，将主 Agent 与下游 MCP Server 或子 Agent 串成同一棵 Trace 树。
• 背压保护（Backpressure）：
	• 配置 BatchSpanProcessor 的最大队列长度（如 max_queue_size=4096）和导出超时时间，队列满时直接丢弃最旧 Span 并递增本地监控计数，确保可观测故障绝对不影响 Agent 正常对话。

2. OTel Collector 边缘治理层（独立网关进程）

不建议让 Agent 应用直连数据库，而是在中间部署 OpenTelemetry Collector 承担脏活累活：
• 隐私与安全脱敏（Redaction Processor）：在数据落盘前，通过正则匹配自动掩码手机号、身份证、API Key、Bearer Token 等敏感信息。
• 尾部采样（Tail-based Sampling）：
	• 100% 保留异常与慢请求：凡是出现 ERROR 状态、工具调用失败、达到 max_steps 或耗时超过 P95 阈值的 Trace 全量保留。
	• 比例采样正常请求：健康且快速的常规对话按 10% ~ 20% 采样，大幅降低存储成本。
• 大载荷卸载（Large Payload Offloading）：单条 Span 超过设定阈值（如 64KB 的长上下文或检索文档）时，自动将原始文本转存至对象存储（S3 / MinIO），Span 内仅保留引用 URL。
• Span-to-Metrics 派生：利用 Collector 的 spanmetrics 连接器，直接从 Trace 流中实时聚合成 Prometheus 指标（QPS、延迟直方图、错误率、模型 Token 消耗速率），无需在代码里写两套埋点。

3. 混合存储与路由层（Storage Layer）

根据查询模式的不同，将采集数据分流到最合适的存储引擎：
• 链路明细与大文本（ClickHouse 或 Jaeger / Grafana Tempo）：
	• ClickHouse 适合高频写入、按 tenant_id / session_id / tool.name 多维过滤检索，以及一键导出 BadCase 做离线评测。
	• 若前期希望零运维快速看图，Collector 可直接通过 OTLP 协议同时双写一份到 Langfuse 或 Arize Phoenix。
• 实时监控与告警指标（Prometheus / VictoriaMetrics）：
	• 存储秒级聚合指标，支撑 Grafana 大盘与 Alertmanager 实时告警。

4. 场景化可观测视图与告警（Visualization & Alerting）

系统上线后，重点建设三类核心视图与告警规则：
• 视图一：Agent 成本与性能大盘（面向架构与运维）
	• 按租户、模型、Agent 类型统计 Token 消耗与预估费用；监控首字延迟（TTFT）、端到端 P50/P95 延迟。
• 视图二：推理轨迹瀑布流（面向研发排障）
	• 还原单次 agent.run 的时间轴，点击任意 gen_ai.chat 或 tool.execute 节点，可直接查看完整 Prompt 历史、思考过程（Reasoning）与工具入参出参。
• 视图三：工具健康度与死循环监控（面向质量治理）
	• 统计各工具的调用频次、报错率、超时率；监控平均推理步数（Avg Steps），一旦某类任务平均步数异常飙升，立即触发“疑似死循环/工具参数震荡”告警。

三、 关键工程落地规范（防踩坑清单）

1. 禁止将高基数动态值写入 Span Name：Span 名称必须收敛（如用 tool.execute.query_order 而不是 tool.execute.ORD-9527），动态参数统一放入 Attributes 或 Events，否则会导致监控指标基数爆炸。
2. 全链路流式（Streaming）的耗时切分：流式输出时，在收到第一个 Token 瞬间打一个 gen_ai.first_token Event，流结束时再结束 gen_ai.chat Span，从而精确区分“模型首字响应慢”还是“输出内容过长”。
3. 动态内容采集开关：在配置中心下发 capture_content 开关，日常生产环境可按租户开启详细 Prompt 采集，遇到极端流量洪峰时动态降级为“仅采集元数据（Token/耗时/状态）”。



### 方案二

以下是一份可直接用于技术评审与落地的 《通用 Agent 底座可观测与评测系统详细设计方案（基于 OpenTelemetry + Langfuse 混合架构）》（纯架构与机制设计，不含实现代码）。

一、 设计目标与核心原则

1. 零厂商锁定（Vendor-Neutral）：底座内核仅依赖内部抽象契约，底层通过标准 OpenTelemetry（OTel）协议采集，确保未来可平滑切换至自研后端，上层业务零改动。
2. 零侵入与非阻塞（Zero-Intrusion & Non-Blocking）：埋点完全织入底座生命周期中间件；采集链路采用异步批量与背压保护，可观测系统抖动或宕机绝对不影响 Agent 主对话流程。
3. AI 语义完备与全链路串联：既能还原大模型的 Prompt、思考过程、Token 消耗与多轮推理轨迹，又能通过 W3C Trace Context 串联下游微服务、数据库与远程 MCP Server。
4. 观测与评测闭环（Data Flywheel）：打通“线上异常发现 → 脱敏沉淀为黄金测试集 → 离线自动化回归评测 → 门禁卡点”的完整工程闭环。

二、 总体架构与数据流转设计

系统采用“四层解耦管道架构”，将采集、治理、存储与业务应用彻底分离：
text
┌─────────────────────────────────────────────────────────────────────────┐
│ 1. 采集层：通用 Agent 底座运行时 (Agent Runtime)                        │
│    • 抽象追踪接口 (Tracer / Span 契约) + 生命周期自动埋点中间件          │
│    • 异步内存环形缓冲区 (Ring Buffer) + OTel SDK 适配器                  │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ OTLP over HTTP (Protobuf)
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ 2. 治理层：OpenTelemetry Collector (独立边缘网关集群)                    │
│    • 隐私脱敏 (Redaction)   • 大载荷卸载 (S3/MinIO)                     │
│    • 尾部采样 (Tail Sampling) • Span 转 Metrics 实时派生                 │
└─────────────────┬─────────────────────────────────────┬─────────────────┘
                  │ OTLP/HTTP (Basic Auth)              │ Remote Write
                  ▼                                     ▼
┌───────────────────────────────────────┐ ┌───────────────────────────────┐
│ 3. AI 专项存储与分析层：Langfuse      │ │ 4. 基础设施监控层：Prometheus │
│    • ClickHouse (高频 Trace 明细存储) │ │    • QPS / P95 延迟 / 错误率  │
│    • PostgreSQL (元数据/数据集/评分)  │ │    • Grafana 大盘与实时告警   │
│    • Redis (异步写入队列与缓存)       │ └───────────────────────────────┘
└───────────────────────────────────────┘
请谨慎使用此类代码。

三、 核心数据模型与语义映射规范

为了让通用的 OTel 链路数据在 Langfuse 中精准渲染为 AI 专属视图（对话气泡、Token 计费、多轮瀑布流），制定以下四级 Span 树结构与属性映射规范：

1. 四级层级树模型（Trace Tree）

• Level 1：agent.run（Root Span / 顶层任务）
	• 生命周期：从接收用户请求开始，到输出最终回复或触发中断/异常结束。
	• 核心属性：session.id（多轮会话归集）、user.id、langfuse.trace.metadata.tenant_id（多租户过滤）、agent.name、agent.finish_reason（completed / max_steps / interrupted / error）。
• Level 2：agent.step.{index}（Step Span / 推理轮次）
	• 生命周期：包裹 Agent Loop 中的单轮“思考—行动—观察”。
	• 核心属性：agent.step_index、state.checkpoint_id（关联状态机快照 ID，支持线上断点回放）。
• Level 3：gen_ai.chat（Generation Span / 大模型调用）
	• 生命周期：单次 LLM API 请求发出到流式输出完全结束。
	• 核心属性：langfuse.observation.type = "generation"、gen_ai.system（供应商）、gen_ai.request.model（用于自动计算费用）、gen_ai.usage.input_tokens、gen_ai.usage.output_tokens、langfuse.observation.input（完整消息历史）、langfuse.observation.output（模型回复与思考过程）。
• Level 4：tool.execute.{name}（Tool Span / 工具与检索执行）
	• 生命周期：单个工具、RAG 检索或子 Agent 交接的执行过程。
	• 核心属性：langfuse.observation.type = "tool"（检索类设为 "retriever"）、tool.name、tool.category（local / mcp / sub_agent）、langfuse.observation.input（入参 JSON）、langfuse.observation.output（返回结果或报错堆栈）。

2. 关键事件标记（Span Events）

• gen_ai.first_token：流式响应收到首个 Token 时触发，用于精确拆分首字延迟（TTFT）与整体生成耗时。
• agent.guardrail.triggered：触发安全拦截、预算上限或死循环熔断时记录策略名称与原因。
• agent.human_approval：触发人机协同（Human-in-the-Loop）挂起与审批恢复的时间点。

四、 关键工程机制详细设计


1. 跨并发与跨服务上下文透传（Context Propagation）

• 协程内并发隔离：底座利用语言原生的协程局部上下文（如 Python contextvars），当单步内并发执行多个工具时，所有子 Span 自动挂载到当前 agent.step 节点下，避免链路错乱。
• 跨边界链路串联：当底座调用外部微服务或远程 MCP Server 时，自动从当前上下文提取 W3C 标准 traceparent 与 tracestate 注入请求头，将主 Agent 与下游外部服务串联在同一棵 Trace 树中。

2. OTel Collector 边缘治理策略

在采集端与存储端之间部署独立的 OTel Collector 网关，承担四项核心治理职责：
• 隐私合规脱敏（PII Redaction）：在数据落盘前，通过正则规则自动掩码输入输出中的身份证号、手机号、邮箱、API Key 及 Bearer Token。
• 大载荷分级卸载（Large Payload Offloading）：
	• 设定单条属性阈值（如 64KB）。正常 Prompt 与工具出参直接随 OTel 发送至 Langfuse 便于前端直观查看。
	• 超大载荷（如长文档检索上下文、二进制文件解析结果）由底座或 Collector 自动转存至对象存储（S3 / MinIO），Span 属性中仅保留 s3://... 引用地址，防止 ClickHouse 写入阻塞。
• 智能尾部采样（Tail-based Sampling）：
	• 100% 全量保留：状态为 ERROR 的请求、工具调用失败的链路、推理步数超过阈值的长尾任务、以及端到端耗时超过 P95 阈值的慢请求。
	• 比例采样：健康且快速的常规对话按 10% ~ 20% 比例采样落盘，显著降低存储成本。
• 指标实时派生（Span-to-Metrics）：Collector 实时从 Trace 流中提取聚合指标推送至 Prometheus，无需在业务代码中重复编写监控埋点。

3. 稳定性与背压保护（Backpressure & Degradation）

• 有界异步队列：SDK 内部设置固定容量的内存队列（如 4096 条 Span），后台线程定时批量发送。当网络抖动导致队列写满时，执行丢弃最旧数据（Drop Oldest）策略并记录本地丢弃计数器，绝不阻塞业务线程或引发 OOM。
• 动态内容采集降级开关：通过配置中心下发 capture_content 动态开关（支持按租户或全局控制）。在极端流量洪峰期，可一键关闭完整 Prompt/出参采集，仅保留耗时、Token 数、状态码等轻量元数据。

五、 场景化视图与告警体系设计

系统建设三类核心看板与分级告警规则：

视图/告警维度	核心监控指标	告警阈值与处置动作
成本与预算看板	按租户/模型统计的 Input/Output Token 消耗、单任务平均费用、日累计费用	单租户小时级费用突增超过基线 200% 时触发预警，联动底座配额熔断。
性能与延迟看板	端到端 P50/P95 延迟、模型首字延迟（TTFT）、各工具平均响应耗时	TTFT P95 连续 5 分钟超过 3 秒，触发模型网关自动降级或切换备用线路。
质量与循环异常	单次运行平均推理步数（Avg Steps）、工具调用报错率、触发最大步数截断率	某类 Agent 平均步数异常飙升或报错率 > 5%，提示存在 Prompt 诱导死循环或外部工具故障。


六、 可观测与评测闭环（Data Flywheel）设计

依托 Langfuse 的 Dataset 与 Evaluation 能力，构建自动化质量演进闭环：
1. 坏案例自动打标（Bad Case Tagging）：
	• 业务前端的“点踩”反馈通过 trace_id 回传为 Langfuse 的 Score（评分）。
	• 底座触发工具异常、参数校验连续失败或达到最大步数上限时，自动给 Trace 打上 needs_review 标签。
2. 一键沉淀黄金测试集（Trace-to-Dataset）：
	• 算法与研发人员在 Langfuse 界面筛选异常 Trace，审阅当时的输入与工具返回快照，修正期望输出后一键转存至对应的业务黄金评测集（Golden Dataset）。
3. 双轨自动化评测流水线（CI/CD Regression）：
	• 轨迹过程评测（Trajectory Eval）：通过确定性规则断言验证工具选择准确率、JSON Schema 合规性以及推理步数是否退化。
	• 最终结果评测（Outcome Eval）：配置评分量规（Rubric），由 LLM-as-a-Judge 评估回答的事实忠实度（有无幻觉）与任务完成度。
	• 发布卡点：每次底座升级上下文压缩策略、路由逻辑或核心 Prompt 时，自动触发回归测试并回传实验结果至 Langfuse 对比大盘，核心指标出现退化时自动阻断上线。

七、 阶段性落地路线图

• Milestone 1（基础链路打通）：落地底座抽象 Tracer 接口与 OTel 适配器，部署单机版 Langfuse 与 OTel Collector，实现四级 Span 树采集与基础成本统计。
• Milestone 2（生产治理加固）：上线 Collector 脱敏规则、尾部采样策略与 Prometheus 指标派生大盘，完善动态内容采集降级开关与大载荷卸载。
• Milestone 3（评测闭环运营）：打通用户反馈回传链路，建立各核心业务线的黄金评测集，将自动化回归评测接入 CI/CD 发布流水线。