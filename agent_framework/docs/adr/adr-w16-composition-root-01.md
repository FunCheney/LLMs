# ADR-W16-01：统一装配根（RuntimeStack）

- 状态：已采纳（2026-12-13）
- 上位：`desgin/design.md`（L0 六层架构）、`ADR-W14-01`（框架/产品边界）
- 前置：`ADR-W10`（四层护栏与 HITL）、`ADR-W13-01`（四级 Span 树）、`ADR-W15-01`（护栏接入 agent loop）

## 背景

W14 / W15 之后，机制零件基本齐了，但装配动作散在四处，且有两处重复实例：

1. `ToolRuntime`（`apps/growth_agent/tools.py`）与 `build_agent_runtime()` 各建一份
   `SkillRegistry`。前者扫 `tools_skills_dir` 加载外部 Skill，后者只有内置项。
   于是 `/v1/tools` 列出的工具集与 `/v1/agent/run` 实际能调的工具集**静默不一致**——
   调用方按列表选了一个外部 Skill，agent loop 却报 `tool_not_found`。
2. 审批门同样有两个候选：`ToolRuntime.approvals` 与 W15 注入 `AgentRuntime` 的 gate。
   `ensure_guardrails()` 当初刻意**不注入** gate，就是因为再建一个会让同一动作
   挂两条 pending，批了一边另一边仍拦着。W15 之后这个回避不再够用：agent loop
   需要同一个 gate，而不是「没有 gate」。
3. prompt 绑定在 `create_app()`、session store 在框架 `create_app()`、行为监控在三处
   各建一份。谁建谁关、哪份生效没有单一答案。

## 决策

### 决策 1：框架提供唯一装配根 `RuntimeStack`

新增 `server/composition.py`：

```python
stack = build_runtime_stack(gateway, settings=..., prompt_modules=(...))
```

一次产出 `registry` / `approvals` / `behavior` / `guardrail` / `session_store` /
`agent_runtime` / `prompt_versions`。这些字段都是**实例**而非工厂：判断是不是
同一套东西只能靠身份比较，传一个「配置相同的新实例」不算共享。

放在 `server` 包而不是顶层：这是「怎么把服务装起来」的入口语义，与 `create_app`
同一层；顶层起步面继续只承诺「起一个服务、发一条 chat」。

### 决策 2：唯一注册表，工具面与执行内核共用

`build_agent_runtime()` 增加可选 `registry` 参数。装配根把同一个实例传给它和
`build_tool_runtime(stack=...)`；后者在拿到 stack 时**不再重复扫** `tools_skills_dir`
（否则同名 Skill 会先判重再记进 `registry.errors`，热重载列表出现假故障）。

不传 stack / registry 的旧调用路径保持原样：测试与离线脚本不必先建一整套进程组件。

### 决策 3：审批门与行为监控也唯一，护栏复用同一实例

`GuardrailPipeline(approval=approvals, behavior=behavior)` 由装配根创建，
同时注入 `AgentRuntime`。W10「不建第二个 gate」的约束因此从「不注入」升级为
「注入同一个」：审批归属点仍只有一处（工具面 `ActionRuntime` 与 agent loop 的
`StepRunner` 共用 gate），但护栏管线不再与它失联。

行为监控共用意味着 `/v1/approvals` 上的频率告警与 agent loop 实际观察到的是
同一份数据，不再有两套口径。

与 `ADR-W15-01` 的「默认不设防」不冲突：那条约束针对的是 `build_agent_runtime()`
这个**框架底层入口**，直接调用它仍是 `None`。装配根是更高一层的**产品装配选择**，
明确决定「服务启动时把护栏装上」；两条入口的默认各自清楚，不互相覆盖。

### 决策 4：惰性组件登记进装配根，不提前加载

检索模型 18–20s，放进启动路径会让 healthcheck 超时；PG 记忆复用它的 embedder。
两者仍由产品侧惰性装配，装配根只提供 `attach_memory()` 作为建好之后的**单一挂点**。
session store 不惰性：按 `settings.session_backend` 建好即挂上，由产品 lifespan 收口关闭。

### 决策 5：注入优先，默认可回退

框架 `create_app(session_store=..., agent_runtime=...)` 的显式注入仍有最高优先级；
产品侧裸 FastAPI 测试若没有 `app.state.stack`，`ensure_tools()` / `ensure_guardrails()`
回退到 W8/W10 的独立装配。这让本次改动对既有测试零回归。

## C1–C10 合规检查

- **C1/C2/C4/C5**：不改判分口径、四分判定与红线定义。
- **C3**：`RequestLog` 字段、manifest 六类版本、`LEGACY_NAMES` 均未动；prompt 版本
  只是从 create_app 挪到装配根绑定，生效值不变。
- **C6**：`api_audit.py --check` 通过；`RuntimeStack` / `build_runtime_stack` 从
  `agent_framework.server` 浅路径导出。
- **C7**：装配根不采正文，不新增任何上报字段；prompt 版本仍只记 `ref#digest`。
- **C8**：默认仍是可回退路径；唯一实例一旦建立，工具面与 agent 面无法各自换一份。
- **C9**：与四级 Span 树无冲突——装配根只持有组件，不开 span、不改层级。
- **C10**：本文补齐 W14/W15 留下的装配缺口，不取代任何既有 ADR。

## 验收

- `tests/w16/test_composition_root.py`：注册表 / 审批门 / 行为监控 / 护栏 /
  session store 的身份一致性、外部 Skill 只扫一次、prompt 模块注册、惰性记忆挂载、
  旧路径零回归、产品 app 端到端接线，共 7 条全绿。
- `make lint` / `make type`（150 文件）/ `api_audit.py --check` / 全量 pytest 全绿；
  W10/W13/W14/W15 与产品测试零回归。

## 阅读顺序

`ADR-W14-01` → `ADR-W15-01` → 本文 →
`server/composition.py`（装配根）→ `server/agent_runtime.py`（registry 注入口）→
`apps/growth_agent/{app,runtime,tools}.py`（产品消费方式）。
