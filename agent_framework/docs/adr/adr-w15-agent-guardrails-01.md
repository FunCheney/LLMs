# ADR-W15-01：HITL 与四层护栏接入 agent loop

- 状态：已采纳（2026-W51）
- 上位：`desgin/design.md`（L0 六层架构）、`ADR-W14-01`（框架/产品边界）
- 前置：`ADR-W10`（四层护栏与 HITL）、`ADR-W13-01`（四级 Span 树）

## 背景

W14 把 `AgentRuntime` 收敛成通用执行内核，但核对后发现一条安全缺口与一处装配缺口：

1. **dangerous 工具可绕过审批**：审批归属点在 `ActionRuntime`（W8/W10，`ActionRuntime.submit`
   先 `guard.approve()` 再 `executor.execute()`），而 agent loop 走的是
   `StepRunner → SkillExecutor.execute()`，后者只做权限判定（`guard.check()`），
   从不调 `approve()`。`StepRunner.requires_human()` 虽有实现，却只有 Supervisor 在用。
   结论：`/v1/agent/run` 里一个 `publish` 权限的工具可以无人审批直接执行。
2. **四层护栏不在 agent loop 上**：`GuardrailPipeline` 是 W10 定的"所有路径必经的唯一入口"，
   但只有产品的 `/v1/article` 链路接了它；框架的执行内核不经过它，于是输入注入检测、
   输出合规、行为监控在 agent loop 上全部缺位。

## 决策

### 决策 1：审批门接在 StepRunner（唯一执行出口）

`StepRunner` 是所有 planner（ReAct / PlanExecute / ResearchPlanner / Supervisor）的共用执行出口，
在这里加审批门，一次覆盖所有编排范式。新增可选注入点 `approval: ApprovalGate | None`：

- `None`（默认）→ 不设防，W13/W14 行为零变化；
- 注入 gate → 在 `executor.execute()` **之前**调 `gate.guard_execute(skill, arguments)`：
  - 非 dangerous 动作：gate 返回 `None`，直接执行；
  - 未审批的 dangerous 动作：抛 `ApprovalRequired` → HTTP 层已有处理器返回 202 + approval_id；
  - 已批准：把 `request.id` 传进 `executor.execute(approval=...)`，写进工具审计。

顺序是刻意的：审批在 `executor` 的可见面/权限/沙箱**之前**，避免让人去批一件根本执行不了的事；
而权限判定仍只在 executor 一处做，两处不重复实现。

**审批归属点唯一**：本注入点是"同一个 gate 实例"的注入口，不是新建第二套 gate。
产品若让 agent loop 用真工具，必须把 `ToolRuntime.approvals` 传进来，否则会出现
"批了这边、那边仍拦着"（`apps/growth_agent/runtime.py::ensure_guardrails` 已记录过这个坑）。

### 决策 2：GuardrailPipeline 包住 AgentRuntime.run()

`AgentRuntime` 新增 `guardrail: GuardrailPipeline | None`，在 `run()` 里用它包住 planner 执行：

- **输入层照常检测**，但传 `preserve_input=True` 让 `execute` 拿到原始 task——task 是**指令**，
  不是待分析的数据，包成 `<untrusted>` 会让 reasoner 把本次任务当成外部内容；
- **审批层不在这里传 `approval_for`**：agent loop 的审批是逐工具发生的，归决策 1，
  一处归属，避免重复问；
- **成本在跑完后才知**，传 `cost_of=lambda r: r.trace.cost` 给行为层记 `budget_spent`；
- `scope` 用 `principal.subject_id`，让频率告警能按主体聚合。

为此给 `GuardrailPipeline.run()` 增加两个**向后兼容**的参数：`preserve_input` 与 `cost_of`。
默认行为（`False` / `None`）完全不变，W10 的调用点零改动。

### 决策 3：默认不设防，边界由上层决定

`approval=None` / `guardrail=None` 是默认状态，框架不擅自加一道会改变行为的门。
这是 W14 边界原则的延续：框架给机制，产品决定要不要设防、用什么语义。
安全默认值体现在**一旦注入就 fail-closed**：没批的 dangerous 动作绝不执行，
没有任何参数能跳过审批。

## C1–C10 合规检查

- **C1/C2/C4/C5**：本次是执行内核能力接入，不改判分口径、四分判定与红线定义。
- **C3**：`RequestLog` 字段、`run manifest` 六类版本、`LEGACY_NAMES` 均未动。
- **C6**：`api_audit.py --check` 通过；新增符号 `ApprovalGate` / `GuardrailPipeline` 从公共面导出。
- **C7**：审批摘要仍只留前 80 字符与参数摘要，不把正文写进 trace；`preserve_input` 只影响
  传给 planner 的文本，不改变上报内容。
- **C8**：两个注入点都有安全默认（None = 基线）；注入后失败是 fail-closed。
- **C9**：与 ADR-W13-01 的四级树无冲突——审批挂起/恢复仍以 span event 记录，层级不变。
- **C10**：本文补上 W10 决策在 agent loop 上的缺失接线，不取代任何既有 ADR。

## 验收

- `tests/w15/test_agent_guardrails.py`：未批不执行、批了才执行、重放幂等、非危险放行、
  输入检测、指令语义保留、行为事件、端到端红线、默认零回归，共 10 条全绿。
- `make lint` / `make type`（149 文件）/ 全量 pytest 全绿；W9/W10/W13/W14 零回归。

## 阅读顺序

`ADR-W14-01` → 本文 → `guardrails/pipeline.py`（四层入口）→
`planner/base.py::StepRunner`（审批门）→ `server/agent_runtime.py`（装配点）。
