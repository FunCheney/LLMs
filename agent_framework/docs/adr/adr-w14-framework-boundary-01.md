# ADR-W14-01：框架/产品边界与通用执行内核

- 状态：已采纳（2026-W50）
- 上位：`desgin/Observability & Eval.md`（L1 纲领）、`desgin/design.md`（L0 六层架构）
- 前置：`ADR-W13-01`（运行时观测四级树）、`ADR-W3-02`（trace 后端与隐私边界）
- 本文记录一次**边界决策**：把 `agent_framework` 从"从 growth-agent 里长出来的框架"收敛为"上层可实现任意 agent 的通用底座"。

## 背景

目标是：`agent_framework` 提供能力，上层依赖它实现各种 agent。核对后发现依赖方向是对的
（`apps/* → agent_framework`，ADR-004 单向依赖，`api_audit.py --check` 守着），
但**语义边界没划干净**，且执行内核与长任务运行时缺位：

1. 框架内置了品牌语义：`memory/extract.py` 的 key 词表与 prompt、`runtime/assets.py`
   的产品模块名、`server/auth.py` 的 realm、`skills/servers/upstream.py` 的营销 stub；
2. `AgentRuntime` 写死了 stub 工具与匿名主体，上层无法注入自己的 client / 会话 / 主体；
3. `/v1/tasks` 只跑一次 `gateway.chat()`，长任务无法跑 agent loop。

## 决策

### 决策 1：业务语义归上层，框架只给机制（① 语义回流）

- `ExtractionSpec` 把 key 词表与场景规则做成可注入策略；框架默认 `DEFAULT_EXTRACT_SPEC`
  不含任何业务 key（不过滤）。品牌词表定义在 `apps/growth_agent/memory.py`，构造期注入。
- `runtime/assets.py` 的 inline prompt 模块改为注册制 `register_prompt_modules()`，
  由应用在 `create_app()` 边界声明；框架默认注册为空（等于"prompt 都已外置"）。
- `WWW-Authenticate` 的 realm 从 `Settings.auth_realm` 读，默认 `agent-framework`，
  服务名由部署方决定。
- 内置 stub 语料改为中性示例（标题/摘要/正文不含行业数据）；**关键词只是匹配模式**，
  不是业务语义。行业 stub 由上层注入自己的 `SearchUpstream` / `FetchUpstream`。

### 决策 2：执行内核可注入（② 统一执行内核）

`AgentRuntime` / `build_agent_runtime()` 提供四类注入点，上层不必复制执行内核：

| 注入点 | 作用 | 默认 |
|---|---|---|
| `clients` | 工具 client 字典（server 名 → client） | 只读 stub，不联网 |
| `principal` | 本次运行的主体（权限判定） | 匿名 |
| `session_store` | 会话历史；`run(session_id=...)` 时装载并回写 | None（无状态，W13 基线） |
| `planner_factory` / `reasoner` | 编排范式与大脑 | PlanExecute / LLMReasoner |

- `principal` 按请求注入（`run(principal=...)`），**绝不写回单例 self**，避免并发串号；
  HTTP 端点从 `request.state.principal`（鉴权中间件）取。
- 历史以文本前缀注入 task（不改 reasoner 协议），有上限（20 条 / 每条 2000 字），
  避免旧对话吃光预算、并把同一任务在不同历史下变成不同 fingerprint。
- 安全边界不因泛化放松：工具始终走 `SkillExecutor` 五道门，principal 决定权限。

### 决策 3：长任务与短任务同一执行语义（③ 长任务运行时）

- 队列层只做"入队 → 透传 → 存结果"，载荷类型改为泛型 `Any`，不再 import `ChatCall`
  （避免 queue 反向依赖业务类型）。
- 新增 `AgentCall`（task / session_id / max_steps / principal）与 `make_task_dispatcher()`：
  `ChatCall` 走 W2 的一次模型调用，`AgentCall` 走 `AgentRuntime`。两条路径共用同一个
  `InMemoryTaskQueue` 的状态机、失败可见与 trace 贯穿。
- `POST /v1/agent/tasks` 入队，`GET /v1/tasks/{task_id}` 查状态；与同步 `/v1/agent/run`
  共用同一执行内核，差别只在宿主（队列 vs HTTP）。
- W2 的 `/v1/tasks` 语义零破坏（仍是 `ChatRequest → 一次 gateway.chat()`）。

## C1–C10 合规检查

- **C1 目标**：本决策只收敛边界与装配，不改判分口径与红线。
- **C2 层级**：本文是 L3 决策记录；上位 L1/L2 不改判分口径。
- **C3 版本**：`RequestLog` 18 字段、run manifest 六类版本、`LEGACY_NAMES` 均未动。
- **C4 四分判定**：不涉及（本次是框架能力改造，不是评测判分）。
- **C5 判分口径**：未动。
- **C6 门禁**：`api_audit.py --check`、《C1–C10》全绿；新增符号 `register_prompt_modules`
  已在 `runtime/__init__.py` 浅层导出以满足审计。
- **C7 隐私**：realm 默认中性；stub 正文不含真实数据；历史注入仍受 `capture_content=False`
  约束（不上报正文到 Langfuse）。
- **C8 降级**：鉴权 realm、stub 上游、session_store 都有安全默认；无 key/无 store 时按原行为降级。
- **C9 冲突**：无。ADR-W13-01 的四级树语义完全保留，本文只扩展装配面。
- **C10 演进**：本文明确取代"框架内置品牌语义"这一历史做法（原先没有 ADR 记录，
  是 W7/W8 实现的隐式约定）；`legacy` 行为通过产品侧注入完整保留。

## 验收

- `make lint` / `make type`（149 文件）/ `make prompts` / `api_audit.py --check` / 全量 pytest 全绿。
- 新增 `tests/w14/`（边界与执行内核、长任务分发），既有 W7/W8/W9/W11/W13 测试零回归。

## 阅读顺序

`desgin/Observability & Eval.md` §7 → `ADR-W13-01` → 本文 →
`docs/notes/w3-w4-call-chains.md`（评测链路当前事实）。
