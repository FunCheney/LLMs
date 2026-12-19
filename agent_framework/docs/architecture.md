# 架构设计（当前实现 · W1 定基线，W2–W19 逐周落地）

> 本文描述**当前代码的结构与契约**，不含实现代码。W1 定下的分层边界与数据契约仍是全项目基线，W2–W19 在其上逐周扩展。
> 变更成本从低到高：命名 → 目录 → 数据契约 → 分层边界。因此数据契约与分层边界仍是 review 的重点。
> 少数标注「W1 原始」的段落是历史快照，仅用于追溯决策背景；与现状不一致时以现状为准。

---

## 0. 三条设计原则（项目守约）

1. **边界只有一个：wire format ↔ internal format**。适配器只做翻译，不承载任何业务判断。
2. **业务层永远看不到厂商 SDK / 原始 JSON**。一旦泄漏，每个模块都要为多厂商写分支。
3. **每个抽象必须有"第二实现"来证明它值得存在**。LLMClient 有 3 家 provider + mock；Router 有 `TaskRouter` / `StaticRouter` / `DifficultyRouter` 三种实现；Session 有内存/Redis 两个 store；Memory 有框架内实现 + 产品侧 PG adapter。写不出第二实现的抽象就是过度设计。（Retriever 目前只有 Protocol + `RetrievalPipeline`，尚未凑齐两家——这是已知的欠账。）

---

## 1. 仓库布局（uv workspace，2 个成员）

```text
agent_framework/                         # 仓库根 = uv workspace
├── pyproject.toml                       # workspace members + 工具配置（ruff/mypy/pytest）
├── packages/
│   └── agent_framework/                 # 框架包
│       ├── pyproject.toml
│       ├── src/agent_framework/
│       │   ├── config.py                # pydantic-settings + models.yaml 加载与校验
│       │   ├── models.yaml              # 随包发布的 provider/model/route/limits 目录
│       │   ├── error_codes.py / cli.py / bootstrap.py
│       │   ├── observability/            # 观测唯一入口：tracing / metrics / logging /
│       │   │   │                         # trajectory / snapshots / scope / recorder /
│       │   │   │                         # projections / store / sqlite_store
│       │   │   ├── semantics.py          # Span 语义口径的唯一表
│       │   │   ├── processors/           # 脱敏 / 采样 / 批处理 / 聚合
│       │   │   ├── exporters/            # base / langfuse / otlp / console / memory / pipeline
│       │   │   ├── detectors/            # 循环 / 无进展 / 重试 / 预算 / 漂移等八类
│       │   │   └── instrumentation/      # agent / llm / tool / memory / retrieval / context / workflow
│       │   ├── llm/
│       │   │   ├── types.py             # 全部数据契约（只依赖 pydantic）
│       │   │   ├── errors.py            # 异常层次 + ERROR_HTTP 映射（唯一来源）
│       │   │   ├── base.py              # LLMClient 抽象 + Capability 枚举
│       │   │   ├── client.py            # LLMGateway：能力协商 / 重试 / 计量 / fallback
│       │   │   ├── registry.py          # alias → LLMClient 懒加载工厂与缓存
│       │   │   ├── router.py            # Router 协议 + TaskRouter / StaticRouter
│       │   │   ├── difficulty_router.py # 按调用难度动态路由
│       │   │   └── providers/
│       │   │       ├── openai_compat.py # OpenAI / Qwen / DeepSeek / Ollama / vLLM
│       │   │       ├── anthropic.py
│       │   │       ├── mock.py          # 回放夹具，离线测试与评测产用
│       │   │       └── _common.py
│       │   ├── server/
│       │   │   ├── app.py               # FastAPI 实例 + 依赖注入 + 异常处理器
│       │   │   ├── composition.py       # RuntimeStack：prompt/skill/护栏/session 统一装配
│       │   │   ├── agent_runtime.py     # 执行内核：注入 clients/principal/护栏/断点/事件
│       │   │   ├── agent_task.py        # AgentCall 异步任务分发
│       │   │   ├── sse.py               # StreamEvent / AgentEvent → SSE 帧编码/解码
│       │   │   ├── routes_chat.py       # POST /v1/chat
│       │   │   ├── routes_task.py       # /v1/tasks · /v1/agent/tasks
│       │   │   ├── routes_agent.py      # /v1/agent/run · /v1/agent/runs/{id}
│       │   │   ├── auth.py / errors.py / middleware.py / schemas.py / question.md
│       │   ├── context/                 # 预算裁剪 + ContextBuilder + 降级 / 漂移
│       │   ├── memory/                  # 目标态记忆 + 短期状态 + 版本化 + 压缩
│       │   ├── retrieval/               # 查询改写 / 混合召回 / 融合 / ACL / 上下文组装
│       │   ├── knowledge/               # 知识治理 / 引用 / 增量更新
│       │   ├── skills/                  # Tool / Skill / MCP 装载、执行、审计、沙箱
│       │   ├── planner/                 # ReAct / Plan-Execute / ResearchPlanner
│       │   ├── multi_agent/             # Supervisor / Handoff / SharedState（含 LangGraph 变体）
│       │   ├── resilience/              # 并发闸门 / 熔断 / 语义缓存 / 幂等 / 降级
│       │   ├── workflow/ / session/ / queue/ / guardrails/
│       │   ├── runtime/                 # Run 九态 / Checkpoint 投影 / 事件流 / 续跑
│       │   └── prompts/                 # PromptRegistry：front-matter 指纹校验 / pin 解析 / 场景枚举
│       └── tests/                       # 按周分层 w1/…w17/ + fixtures/ + conftest.py
├── apps/
│   └── growth_agent/                    # 产品包（dogfood 框架）
│       ├── pyproject.toml
│       └── src/growth_agent/
│           ├── app.py                   # FastAPI 入口 + 路由装配
│           ├── answer.py / runtime.py   # /v1/answer 编排与运行时装配
│           ├── routes_answer.py / routes_article.py / routes_draft.py / routes_memory.py / routes_tools.py
│           ├── pipeline/                # seo.py / style.py
│           ├── rag.py / tools.py
│           └── memory.py / memory_target.py  # 记忆门面 + PG adapter
├── evals/                               # golden / history / judge / scripts/w1…w12 + metrics
├── prompts/                             # prompt 资产：{id}@{version}.md，版本与 sha256 在 front-matter
│   ├── releases/                        # 发布台账：每周每 id 一份 yaml（from/to/verdict/evidence 四外键）
│   └── LINEAGE.md                       # 血缘台账（生成物）：生效版本 / 上次评测 / 回滚目标
├── ops/                                 # Dockerfile / compose / Caddyfile / pgvector / SLO / RUNBOOK
└── docs/                                # architecture.md / adr/ / notes/ / w1/…w12/ / weekly-guide.md
```

**依赖方向单向**：`growth_agent → agent_framework`，框架**永不** import 产品。目前靠人工遵守，尚未接入 import-linter（W1 原文 Plan：W12 再用工具）。

**服务端点**：框架侧 `/v1/chat`、`/v1/tasks`、`/v1/tasks/{task_id}`、`/v1/agent/run`（含 `stream`/`run_id`/`resume`）、`/v1/agent/tasks`、`/v1/agent/runs/{run_id}`、`POST /v1/agent/runs/{run_id}/cancel`、`/health`；产品侧 `/v1/answer`、`/v1/draft`、`/v1/article`、`/v1/memory`、`/v1/tools*`、`/v1/approvals*`、`/health`。

---

## 2. 分层与职责（含"禁止事项"，review 时逐条对照）

| 层 | 目录 | 职责 | **禁止** |
|---|---|---|---|
| 传输层 | `server/` | HTTP/SSE 编解码、请求校验、异常→HTTP 映射、request_id 注入 | 拼 prompt；直连厂商 HTTP；业务分支 |
| 编排层 | `apps/` + `planner/` + `multi_agent/` | 决定"调谁、调几次、什么时候停" | 感知厂商字段差异；直接操作 wire format |
| 客户端层 | `llm/client.py`（`LLMGateway`） | 能力协商、重试、计量、日志埋点、fallback、流式边界控制 | 感知任何厂商字段差异；adapter 内自带重试 |
| 适配层 | `llm/providers/` | wire ↔ internal 双向翻译 | 重试、日志、缓存、业务判断 |
| 契约层 | `llm/types.py`、`errors.py` | 纯数据结构与异常定义 | import 任何 provider / 网络库 |
| 上下文/记忆层 | `context/`、`memory/` | 预算裁剪、会话视图、记忆抽取与召回 | 直接拼接厂商消息格式 |
| 检索/知识层 | `retrieval/`、`knowledge/` | 查询改写、混合召回、融合、ACL、引用治理 | 越过 ContextBuilder 直接注入 prompt |
| 韧性层 | `resilience/` | 并发闸门、熔断、语义缓存、幂等、降级 | 在 adapter 内重复实现 |

> 自检口诀：**改一个 provider 的字段映射，只能动 `providers/` 下一个文件。**
> 客户端层用编排方法而非装饰器链（ADR-008）；`LLMGateway` 是这一层的唯一入口。

---

## 3. 数据契约（全项目基线）

数据契约集中在 `llm/types.py`，只依赖 pydantic。校验从"口头约定"升级为 `model_validator`，违反契约在构造期即失败。

### 3.1 Message（内部统一格式）

| 字段 | 类型 | 约定 |
|---|---|---|
| `role` | `system \| user \| assistant \| tool` | `system` 只允许出现在首条（由 `Conversation` 校验，多 system 由 adapter 自行合并） |
| `content` | `str \| list[ContentBlock] \| None` | 默认 `None`；assistant 带 `tool_calls` 时可为空 |
| `tool_calls` | `list[ToolCall]` | 默认空列表；仅 `assistant` 可有 |
| `tool_call_id` | `str \| None` | 仅 `tool` 必填（`model_validator` 强制），且该消息必须紧跟对应的 `assistant(tool_calls)` |
| `name` | `str \| None` | 仅 `tool` 消息，标记来自哪个工具（部分厂商需要） |
| `provider_meta` | `dict[str, Any] \| None` | 原样保存厂商特有字段（ADR-007）：`reasoning_content`、`thinking.signature`；业务层只整体传递，不得构造/拆解/解读 |

**ADR-001：采用"扁平结构 + content 可扩展"，而非 Anthropic 式纯 block 列表。**
理由：扁平结构 5 家厂商都能一对一映射，适配器代码量最小；content 联合类型保留了多模态演进空间。代价：多模态混排（同一消息里文字+图片+工具结果交错）表达力弱——W10 若真需要，再加 `blocks` 分支，届时只影响 adapter。

### 3.2 ToolSpec

| 字段 | 说明 |
|---|---|
| `name` | `snake_case`，全局唯一；与 Skill 名同源（W8 直接复用） |
| `description` | 默认空字符串；**设计约定**是写成"什么时候该用/不该用"——工具描述质量直接决定选择准确率 |
| `parameters` | JSON Schema（`dict[str, Any]`），默认空字典；顶层约定为 `object` |

当前 `ToolSpec` 没有 `strict` 字段（原设计稿预留，实现时未落地）；工具选择强度由配套契约 `ToolChoice(mode, name)` 表达：`mode ∈ {auto, none, required}`，`name` 仅在 `required` 时允许出现（有 `model_validator` 强制）。厂商不支持某 mode 时由客户端层按能力降级，adapter 只如实翻译。能力枚举 `Capability` 含 `stream` / `tools` / `parallel_tools` / `json_mode` / `vision` / `prompt_caching`。

### 3.3 ToolCall（统一后）

| 字段 | 说明 |
|---|---|
| `id` | 厂商返回则沿用；不返回则本地生成，**必须**稳定贯穿到 `tool` 消息 |
| `name` | 工具名 |
| `arguments` | **一定是 `dict`**。`model_validator(before)` 在厂商返回 JSON 字符串时 `json.loads`；解析失败 → `arguments={}` 且 `arguments_error` 非空，**不许抛异常打断整轮** |
| `raw_arguments` | 原始字符串，调试与审计用 |
| `arguments_error` | 参数解析失败原因（非 `None` 表示参数不可用） |
| `index` | 流式拼接时的厂商序号（可选） |

### 3.4 LLMResponse 与 Usage

`LLMResponse` 的真实字段：`id` / `model` / `provider` / `message: Message` / `finish_reason` / `raw_finish_reason` / `usage: Usage` / `latency_ms`（由 client 填充，adapter 不测量延迟）。

`text` / `tool_calls` / `response_id` 是**便捷 property**（分别从 `message.content`、`message.tool_calls`、`id` 读取），不是存储字段。

`Usage`：`input_tokens` / `output_tokens` / `total_tokens` / `estimated`；`total_tokens` 缺省时自动由前两者求和。当厂商未返回 usage 时由 adapter 粗估并置 `estimated=True`。

`finish_reason` 统一枚举（唯一映射表 `normalize_finish_reason()`，adapter 只调用它，不各自维护）：

| 内部值 | 典型上游原值 | 语义 |
|---|---|---|
| `stop` | `stop` / `end_turn` / `stop_sequence` / `pause_turn` | 正常结束 |
| `length` | `length` / `max_tokens` | 触顶截断 |
| `tool_calls` | `tool_calls` / `function_call` / `tool_use` | 要调工具 |
| `content_filter` | `content_filter` / `refusal` | 被拦截 |
| `aborted` | `aborted` | 中断 |
| `upstream_error` | `insufficient_system_resource` / `upstream_error` | 上游资源不足，**不可当成 stop 成功响应** |
| `unknown` | 其他 | 保留原值到 `raw_finish_reason` |

### 3.5 StreamEvent

`StreamEvent.type: StreamEventType`（W1 原文写作 `kind`，现已改名）。`usage` 不是独立事件，而是 `StreamEvent.usage` 字段（通常在 `message_end` 带出）；`done` 改名为 `message_end`。

| `type` | 载荷字段 | 说明 |
|---|---|---|
| `message_start` | — | 流开始帧 |
| `text_delta` | `text_delta` | 增量文本 |
| `reasoning_delta` | `reasoning_delta` | 增量推理内容（ADR-007） |
| `tool_call` | `tool_call: ToolCall` | **完整**工具调用（见 ADR-002） |
| `message_end` | `finish_reason` / `raw_finish_reason` / `usage` | 终止帧 |
| `error` | `data` | 流中断 |

SSE 事件名 = `StreamEvent.type.value`（`server/sse.py`）。帧内 `data` 为单行 JSON，每帧带 `request_id`；`provider_meta` 属内部回传信息，**不发送**给调用方。

**ADR-002：tool_call 增量由 adapter 内部组装，只在参数完整后发一个 `tool_call` 事件，不向上发 delta。**
理由：OpenAI 按 `index` 累加、Anthropic 按 `content_block_start/delta/stop` 事件流，两家拼装逻辑完全不同；把这套复杂度关在 adapter 里，planner 只需消费完整 ToolCall。代价：工具参数大到一定程度时首字节延迟变高——可接受，因为工具调用不面向人眼。
**同时约定**：`text_delta` 结束后才可能出现 `tool_call`（顺序保证），消费方可安全按序处理。

### 3.6 错误模型与 HTTP 映射

映射表 `ERROR_HTTP` 只定义在 `llm/errors.py`（`architecture` §3.6 是唯一来源），客户端层与传输层共用同一份 code。

| 内部异常 | 触发 | retryable | 对外 HTTP | 对外 code |
|---|---|---|---|---|
| `UpstreamAuthError` | 厂商 key 无效/欠费 | ❌ | **502** | `UPSTREAM_AUTH` |
| `RateLimitError` | 429 / 限流 code | ✅ | 429（带 `Retry-After`） | `RATE_LIMITED` |
| `UpstreamTimeoutError` | 连接/首 token 超时 | ✅ | 504 | `UPSTREAM_TIMEOUT` |
| `BadRequestError` | 400/参数非法 | ❌ | 400 | `BAD_REQUEST` |
| `ContentFilteredError` | 被拦截 | ❌ | 422 | `CONTENT_FILTERED` |
| `UpstreamServerError` | 5xx / 网络错误 / 上游过载 | ✅ | 502 | `UPSTREAM_ERROR` |
| `CapabilityError` | 模型不支持该能力 | ❌ | 400 | `CAPABILITY_UNSUPPORTED` |
| `ServerBusyError` | 入口层并发/队列满 | ❌（靠 `Retry-After` 让调用方退避） | 503 | `SERVER_BUSY` |
| `CircuitOpenError` | 熔断期间快速拒绝 | ❌ | 503 | `CIRCUIT_OPEN` |
| `TaskNotFoundError` | 查不到 task_id | ❌ | 404 | `TASK_NOT_FOUND` |
| *未登记异常* | 兜底 | — | 502 | `UPSTREAM_ERROR` |

`map_provider_error()` 的判定顺序本身就是设计：① `models.yaml` 注入的厂商特有 code → ② 欠费 code/文案（必须早于 429，否则欠费会被无限重试）→ ③ 鉴权 code → ④ 内容拦截 code → ⑤ 限流 code → ⑥ HTTP 状态码分类。

**ADR-005：上游鉴权失败绝不映射为 401。** 我方 401 只表示"调用方没通过我方鉴权"。把上游 key 问题映射成 401 会让调用方以为自己凭证错了——这是线上排障最常见的误导。

所有异常统一携带：`provider`、`model`、`status_code`、`request_id`、`retry_after`、`raw_error`（前五项同时进日志与响应体）。

### 3.7 重试语义

- **只允许在首 token 之前重试。** 一旦有 `text_delta` 发出，任何错误都只能以 `error` 事件终止，绝不能重放。
- 可重试：`RateLimitError` / `UpstreamTimeoutError` / `UpstreamServerError` / 连接错误。
- 不可重试：4xx（除 429）、`ContentFilteredError`、`CapabilityError`、`ServerBusyError`、`CircuitOpenError`、已开始输出。
- 退避：`backoff_base_s × 2^n`（默认 `0.5s`），`backoff_cap_s=8.0` 封顶；抖动乘 `×(0.5 + rand)`（**只向下抖**，刻意避免把并发重试尖峰推高）；优先听 `Retry-After`（取 `min(retry_after, cap)` 后再抖）。最多 `max_attempts=3` 次。
- 流式的判定边界 = `first_token_timeout_s`（默认 10s），不是整条请求超时。

**ADR-003：重试只在 `client.py` 实现一次，adapter 内部禁止自带重试。**
理由：adapter 自带重试会导致"3 provider × 3 次重试 = 9 次真实调用"的成本黑洞，且日志重复计数。
> 注：`ServerBusyError` / `CircuitOpenError` 的 `retryable=False` 是刻意的——若置 True，100 并发过载会被放大成 300 并发，半开探测名额也会被重试挤满。退避是**调用方**的事。

---

## 4. 配置、路由与成本

### 4.1 配置分层

- **密钥**：只走环境变量（`OPENAI_API_KEY` / `DASHSCOPE_API_KEY` / `DEEPSEEK_API_KEY` / `ANTHROPIC_API_KEY`），绝不进 yaml、绝不进日志（日志里 key 一律打码为 `sk-***last4`）。
- **模型与价格**：`models.yaml`（随包发布，由 `config.py` 的 `Catalog` 校验），真实配置如下（节选）：

```yaml
providers:
  openai:   { type: openai_compat, base_url: https://api.openai.com/v1, api_key_env: OPENAI_API_KEY }
  deepseek: { type: openai_compat, base_url: https://api.deepseek.com/v1, api_key_env: DEEPSEEK_API_KEY }
  qwen:     { type: openai_compat, base_url: https://llm-wj4otmfjyzw0g8ro.cn-beijing.maas.aliyuncs.com/compatible-mode/v1,
              api_key_env: DASHSCOPE_API_KEY, flags: { send_parallel_tool_calls: true } }
  anthropic:{ type: anthropic,     base_url: https://api.anthropic.com,   api_key_env: ANTHROPIC_API_KEY }
  mock:     { type: mock, flags: { delegate: openai, case: text_basic, fixtures_root: packages/agent_framework/tests/fixtures } }

models:
  qwen3.8-flash:
    provider: qwen
    model: qwen3.8-flash          # alias 与 wire 名分离；此例厂商无快照 ID，二者相同（ADR-009 附注二）
    tier: cheap
    capabilities: [stream, tools, parallel_tools]
    pricing: { input: 2.0, output: 8.0, cache_read: 0.2, currency: CNY, per: 1000000 }
  deepseek-flash:
    provider: deepseek
    model: deepseek-flash
    tier: cheap
    capabilities: [stream, tools]
    pricing: { input: 1.5, output: 4.5, cache_read: 0.05, currency: CNY, per: 1000000 }
  gpt-4o-mini:
    provider: openai
    model: gpt-4o-mini
    tier: cheap
    capabilities: [stream, tools, json_mode, parallel_tools]
    pricing: { input: 0.15, output: 0.60, cache_read: 0.075, currency: USD, per: 1000000 }
  claude-sonnet-4-6:
    provider: anthropic
    model: claude-sonnet-4-6
    tier: strong
    max_tokens: 4096             # Anthropic 必填
    capabilities: [stream, tools, parallel_tools, prompt_caching]
    pricing: { input: 3.0, output: 15.0, cache_read: 0.3, currency: USD, per: 1000000 }

routes:
  default: { primary: qwen3.8-flash, fallback: [deepseek-flash, gpt-4o-mini] }
  cheap:   { primary: qwen3.8-flash, fallback: [deepseek-flash, gpt-4o-mini] }
  strong:  { primary: claude-sonnet-4-6, fallback: [gpt-4o-mini] }
tasks:
  chat: cheap
  research: strong

limits:                           # 入口层并发闸门（W2 D2）：per_alias > per_provider > global
  global: 16
  per_provider: { anthropic: 4, qwen: 8, deepseek: 8, openai: 8, mock: 32 }
  per_alias: { claude-sonnet-4-6: 2 }
```

`per` 必须是 `1000000`（`config.py` 强制）；允许 CNY/USD 混币但 `currency` 必进日志；`cache_read` 是缓存命中输入价（`compute_cost` 暂不使用，W11 接入 prompt caching 时启用）。

### 4.2 路由契约

`Router` 协议：`route(task: str) -> list[str]` 返回**候选模型有序列表**（首个为主，其余为 fallback 链）。实现有：

- `TaskRouter`：按 `task → tier → 候选列表`（默认策略，读 `models.yaml` 的 `routes`/`tasks`）。
- `StaticRouter`：固定别名列表，用于测试与特殊场景。
- `DifficultyRouter`：按**单次调用难度信号**动态改选模型（`route_for(call)` + `explain(call)` 可解释），是"按成本/延迟"策略的落地。

fallback 触发条件与重试条件一致，且**全链只允许绕一圈**（禁止 A→B→A）。每次 fallback 必须打日志（`fallback_from` / `fallback_reason`），看板靠它统计"降级率"。

### 4.3 成本计量

`cost = input_tokens × price_in + output_tokens × price_out`，货币与单位取自 `pricing`；`cache_read` 命中时单列计价。
- usage 缺失时按字符数粗估，并打 `usage_estimated=true`。
- **字段口径**：`Usage` 用 `input_tokens` / `output_tokens`；`RequestLog`（日志）用 `prompt_tokens` / `completion_tokens`——两套名字并存但含义不同，不要混用。
- 计量结果写入 `observability`，**同时**计入本次请求的日志行——成本熔断直接读这里。

---

## 5. 可观测（全项目的根）

每条请求**必须**产出一条结构化日志（`RequestLog`），字段固定（W1 定基线；后续按"只加不改、语义不漂移"原则追加）：

`request_id`、`task`、`tier`、`provider`、`model`、`fallback_from`、`prompt_tokens`、`completion_tokens`、`cost`、`currency`、`latency_ms`、`first_token_ms`、`retry_count`、`finish_reason`、`error_code`、`stream`、`usage_estimated`、`trace_id`、`span_id`、`cache_hit`

两条硬要求：
1. `request_id` 从 HTTP 入口注入，贯穿到每条 provider 日志（用 contextvar，不许层层传参）。
2. **`first_token_ms` 必测**——它是 p95 ≤ 1.5s 的唯一数据来源。

追加字段的语义：`usage_estimated` 区分"成本低"与"厂商没给 usage"；`trace_id` / `span_id` 支撑 W2 D3 链路追踪；`cache_hit` 区分"缓存省了钱"与"这笔钱根本没算清"（命中时 `cost=0 & usage=0`）。

---

## 6. 测试策略（"证据"来源）

| 类型 | 目标 | 是否联网 |
|---|---|---|
| 契约单测 | types / router / 错误映射 / SSE 编解码 | 否 |
| **Provider 一致性测试（conformance）** | **同一组断言在多 provider 上参数化跑** | 否（用录制夹具） |
| 适配器回放测试 | 用真实录制响应验证解析（含 tool_call 拼接、流式事件序列） | 否 |
| 真机冒烟 | 各家各跑 1 次，人工确认 + 记录延迟成本 | 是（手动，`-m live`） |

测试按周分层放在 `packages/agent_framework/tests/w1/` … `w12/`，另有 `fixtures/` 与 `gateway_helpers.py`。

**conformance 套件是最有价值的资产**（面试可直接讲）：它把"归一化是否真的成立"变成可执行断言，而不是口头声明。断言至少覆盖：
1. 同一 `messages` + 同一 `ToolSpec`，各家解析出的 `ToolCall.name` / `arguments` 完全一致
2. `finish_reason` 在 tool_calls 场景下各家都归一为 `tool_calls`
3. 流式输出拼接后与一次性输出等价（同一夹具）
4. usage 字段各家都能映射（缺失时 `estimated` 标记）

夹具分两级（ADR-010）：`_synthetic/` 永久保留手写基线；真录制带 `synthetic=false + recorded_at` 并存到 `tests/fixtures/<provider>/`；`mock.py` 读夹具回放。录制走 transport 层 tee，不另写 HTTP 客户端，且不覆盖 `request.json`（ADR-011）。**评测都跑在这套夹具上，不烧钱、不受外部波动影响。**

---

## 7. W1 当时的"明确不做"（W1 原始边界，现已逐周解除）

> 以下 ❌ 是 W1 定稿时的边界快照，用于追溯当时的取舍；**现状见每行备注**。

- ❌ 工具执行循环（当时只做归一化，不 `execute`）→ **W8/W9 已落地**：`skills/executor.py`、`skills/action.py`
- ❌ RAG / 记忆 / Skills → **W5–W8 已落地**：`retrieval/`、`knowledge/`、`memory/`、`skills/`
- ❌ 我方 API 鉴权 → **W10 已落地**：`server/auth.py`
- ❌ 语义缓存、熔断器 → **W11 已落地**：`resilience/semantic_cache.py`、`resilience/circuit_breaker.py`
- ❌ 流式取消/断点续传 → **W17 已落地**：`runtime/checkpoint.py` 把事件流投影进 `Run`，`/v1/agent/run?stream=true` 推 SSE，`POST /v1/agent/runs/{id}/cancel` 软取消（见 `adr-w17-checkpoint-streaming-01`）
- ❌ P0 机制零件没接进主链路（Hooks / 工具描述 / 并发 / 持久化断点）→ **W18 已落地**：通用生命周期 Hooks（`runtime/hooks.py`）、工具用法两阶段注入（`AgentState.tool_catalog/tool_instructions`）、默认关闭的工具并发（`PlanExecutePlanner.parallel_tools`）、断点存储装配（`build_checkpoint_store`，file 后端复用 `JsonRunStore`）；见 `adr-w18-p0-mechanism-wiring-01`
- ❌ LangChain / LangGraph / 任何 Agent 框架 → LangGraph 作为**可选变体**落地：`multi_agent/langgraph_variant.py`，主链路不依赖
- ❌ `/v1/chat` 走 Temporal → **仍未越界**：流式走直连，`workflow/` 只有接口缝，长任务未接 Temporal
- ❌ 多模态、图片、文件 → **仍未实现**：仅在 `Capability` 中预留 `VISION`，`ContentBlock` 保留扩展位

---

## 8. 扩展点（W1 留缝，现已落地状态）

| 扩展 | 插入位置 | 计划周 | 当前状态 |
|---|---|---|---|
| 新 provider | 新增 `providers/x.py` + registry 注册，不改 client | 随时 | 已落地（openai_compat 兼容 5 家 + anthropic + mock） |
| 新路由策略（按成本/难度/负载） | 实现 `Router` 协议 | W11 | 已落地（`DifficultyRouter`） |
| Guardrail 中间件（注入检测） | 编排层 | W10 | 已落地（`guardrails/`） |
| 工具执行 / Skill / MCP | `skills/`，消费 `ToolCall` | W8 | 已落地（含 MCP `servers/`） |
| Trace 上报 Langfuse | `observability/exporters/` 挂同一条 `RequestLog` | W3 | 已落地（`observability/exporters/langfuse.py`） |
| 记忆与知识库 | 编排层注入 context，契约不变 | W5–W7 | 已落地（`memory/` + `retrieval/` + `knowledge/`） |
| HITL / 四层护栏接 agent loop | `StepRunner` 审批门 + `AgentRuntime.run()` 包护栏 | W15 | 已落地（注入式，默认不设防；见 `adr-w15-agent-guardrails-01`） |
| 统一装配根（prompt/skill/护栏/session 一次装齐） | `server/composition.py` 的 `RuntimeStack` | W16 | 已落地（唯一注册表 / 审批门 / 行为监控；见 `adr-w16-composition-root-01`） |
| Checkpoint 与流式事件 | `runtime/checkpoint.py` 的 `AgentEvent` + `RunProjector`；SSE 与 run 管理端点 | W17 | 已落地（续跑跳过已完成步、软取消；见 `adr-w17-checkpoint-streaming-01`） |
| 通用生命周期 Hooks | `runtime/hooks.py` 的 `HookRegistry`；`StepRunner` + `PlannerBase` + `AgentRuntime` 七个点 | W18 | 已落地（观测型不否决、失败不打断；见 `adr-w18-p0-mechanism-wiring-01`） |
| 工具描述进 agent loop | `AgentState.tool_catalog/tool_instructions`；`StepRunner.tool_catalog()/instructions_for()` | W18 | 已落地（两阶段注入、按可见面裁剪；见 `adr-w18-p0-mechanism-wiring-01`） |
| 并发工具执行 | `PlannerBase._run_batch()` 唯一 `gather` 点；`PlanExecutePlanner.parallel_tools` | W18 | 已落地（默认关、无依赖步骤并发、需人批退回串行；见 `adr-w18-p0-mechanism-wiring-01`） |
| Checkpoint 持久化 | `runtime.checkpoint.build_checkpoint_store`；`Settings.agent_checkpoint_backend` | W18 | 已落地（memory 默认 / file 复用 `JsonRunStore`；见 `adr-w18-p0-mechanism-wiring-01`） |
| 模型调用与真实尝试分离 | `observability/trajectory.py` 的 `ModelCall` / `ModelAttempt`；`llm/client.py` 熔断器前建 call | W19 | 已落地（重试降级可数、未知成本不归零；见 `adr-w19-telemetry-completion-01`） |
| 上下文快照 | `ContextSnapshot` + `SnapshotManifest`；`provenance` 三级证据 | W19 | 已落地（`messages`/`segments`；不改发往模型的字节；见 `adr-w19-telemetry-completion-01`） |
| 观测持久化与读接口 | `observability/sqlite_store.py` + `projections.py`；4 个 `/executions` 子路径 | W19 | 已落地（单写者、默认关闭、对象级授权；见 `adr-w19-telemetry-completion-01`） |

---

## 9. ADR 摘要

下表 12 条是 W1 的决策摘要，`ADR-001~ADR-012` 是**本表内部序号，不存在同名独立文件**（如 `ADR-001.md` 已不存在）。其中 4 条有更完整的独立成文，但归属 `ADR-ARCH` 序列，需按**内容**而非编号对应（见下表之后的映射）。`docs/adr/` 下实际有两类独立成文的 ADR，命名规则不同，切勿按下表编号去检索它们：

| 类型 | 命名规则 | 数量 | 说明 |
|---|---|---|---|
| 架构级 | `adr-arch-NN-<slug>.md` | 5 | 编号 `ADR-ARCH-01~05`，横跨 W1–W12，与下表 12 条编号**无关** |
| 周内 | `adr-wN-<slug>-NN.md` | 20 | W2–W19 各周内部决策；`wN` 为来源周次，末尾 `NN` 为**该周内**的阅读顺序（如 `docs/adr/adr-w5-retrieval-stack-03.md`、`docs/adr/adr-w9-langgraph-dependency-04.md`） |

注意文件名末尾的 `NN` 与**正文自称的决策编号**不是一回事，是三套独立的编号：

- **文件名末尾 `NN`**：该周内的阅读顺序（如 `docs/adr/adr-w8-mcp-boundary-03.md` 是 W8 第 3 篇要读的文档）。
- **正文 `ADR-W<N>-<NN>`**：该周内的决策序号，与 `docs/log.md` 里的 D1/D2 对齐。W2–W7 用两位（`ADR-W5-01`），W8/W9/W11 用三位（`ADR-W8-001`、`ADR-W9-002`、`ADR-W11-001`）。
- **下表 `ADR-00N`**：W1 的 12 条决策，与上面两套都不通用。

跨文档引用周内决策时请写全 `ADR-W<N>-<NN>`，不要简写成 `ADR-001`——那会被读成下表的第一行。

架构级 5 篇：`docs/adr/adr-arch-01-layering.md`（分层与单向依赖）、`docs/adr/adr-arch-02-mock-replay.md`（Mock 只做回放）、`docs/adr/adr-arch-03-adapter-boundaries.md`（Adapter 不重试/不记日志/不做业务判断）、`docs/adr/adr-arch-04-public-api.md`（产品只依赖公共 API）、`docs/adr/adr-arch-05-pgvector.md`（pgvector 选型）。

下表与独立成文的对应关系（**按内容对应，编号无关**）：ADR-004（依赖单向）↔ `docs/adr/adr-arch-01-layering.md`，并由 `docs/adr/adr-arch-04-public-api.md` 补充产品侧约束；ADR-003（重试归属）↔ `docs/adr/adr-arch-03-adapter-boundaries.md`；ADR-010 / ADR-011（夹具分级与录制方式）↔ `docs/adr/adr-arch-02-mock-replay.md`。`docs/adr/adr-arch-05-pgvector.md` 来自 W5，不在下表 12 条内。其余 8 条（ADR-001/002/005/006/007/008/009/012）确实只有本表摘要。

| 编号 | 决策 | 主要代价 |
|---|---|---|
| ADR-001 | 内部消息扁平结构 + content 可扩展 | 多模态混排表达力弱 |
| ADR-002 | tool_call 由 adapter 组装完整后单次发出 | 工具参数大时首字节延迟升高 |
| ADR-003 | 重试只在 client 实现，adapter 禁止重试 | client 需感知流式边界 |
| ADR-004 | 框架与业务同仓不同包、依赖单向 | 需守住 import 方向 |
| ADR-005 | 上游鉴权失败映射 502 而非 401 | 调用方需按 code 区分错误 |
| ADR-006 | 协议基准选 `/chat/completions`，不实现 Responses API（详见 `docs/w1/llm-api-matrix.md` §5） | 避开"仅 Responses 支持 tool calling"的型号 |
| ADR-007 | `Message.provider_meta` 透传 `reasoning_content` / `thinking.signature`，业务层禁止解读 | 多一个不透明字段，需防泄漏到对外响应 |
| ADR-008 | 客户端层用编排方法（`LLMGateway`）而非装饰器链（详见 `docs/w1/w1-day4.md` §7.1） | 单方法较长，靠私有方法控制可读性 |
| ADR-009 | alias 与 wire model 名分离；允许混币种但 `currency` 必进日志 | 排查时要同时看两个名字 |
| ADR-010 | 夹具分两级：`_synthetic/` 永久保留手写基线，真录制带 `synthetic=false + recorded_at`（详见 `docs/w1/w1-day5.md` §5） | 夹具目录翻倍，需维护 A13 键路径比对 |
| ADR-011 | 录制走 transport 层 tee，不另写 HTTP 客户端，且不覆盖 `request.json` | Registry 多注入点；漂移需人工裁决 |
| ADR-012 | 日志在应用边界配置，指标读取方挂 handler 消费同一条 `RequestLog` | 每个可执行入口都要调一次，需幂等 |
