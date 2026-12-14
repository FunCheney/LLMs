# ADR-W18-01：P0 机制接进主链路（Hooks / 工具描述 / 并发 / 持久化 Checkpoint）

- 状态：Accepted
- 来源周次：W18
- 依赖：ADR-W08（Skill 执行五道门）、ADR-W09（规划器）、ADR-W15（HITL / 护栏）、ADR-W16（统一装配根）、ADR-W17（Checkpoint 与流式事件）

## 背景

一次基座能力盘点发现四条同构的缺口：**机制零件都有，卡在最后一公里**。

1. 通用生命周期 Hooks 完全缺位。全框架搜不到 `HookRegistry` / `on_run_start` / `before_model`；唯一叫 `before_model_call` 的函数在 `memory/compaction.py`，是记忆压缩流程不是 hook。`GuardrailPipeline` 虽已接进 `AgentRuntime.run()`（W15），但固定五层、顺序硬编码，产品无法注册自己的 `before_tool` / `on_error`。
2. 工具描述没进 agent loop。`describe_all()` / `instructions_of()` 在 `skills/loader.py` 实现完整，`/v1/tools` 也在用；但 `planner/` 零调用。`StepRunner.visible_tools()` 只把名字塞进 `AgentState`，模型知道"有哪些工具"，不知道"什么时候用、怎么用"。
3. 并发工具执行没接上。`Plan.ready_steps()` 能算并行候选，`Capability.PARALLEL_TOOLS` 有定义，但 `ReActPlanner` / `PlanExecutePlanner` 实际逐个 `await`，`planner/` 里没有 `gather` / `create_task`。
4. Checkpoint 只有内存实现。`InMemoryCheckpointStore` 进程重启即丢，装配根默认建它。`resume.JsonRunStore` 已经是满足 `CheckpointStore` 协议的文件实现，但从没被装配根使用。（注意 `growth_agent/memory_target.py` 的 `PgCheckpointStore` 存的是 W7 记忆系统 `mf_checkpoints`，与本协议的 `Run` 断点同名不同物，不能拿来用。）

四条的共同点是：不补机制，补接线；同时保证默认零回归。

## 决策

### 1. Hooks 是观测点，不是第二套否决通道

新增 `runtime/hooks.py`：`HookRegistry` 按 7 个点注册（`on_run_start` / `before_model` / `after_model` / `before_tool` / `after_tool` / `on_error` / `on_run_end`），异步串行派发。三条硬边界：

- **不能否决**：hook 抛异常不拦断工具或模型调用。拦断仍只属于 `GuardrailPipeline` / `ApprovalGate`（W10 单一归属点）。否则系统里出现两套"谁能拦这次调用"的答案，审计只看得到一套。
- **失败不打断主链路，但不静默**：hook 异常被吞掉，同时发 `EVENT_HOOK_ERROR` 到 trace、写 warning、记进按 run 生成的 `HookReport`。`HookReport` 随 `TaskResult.hook_failures` 与 `as_dict()` 交出，调用方能判断"这次的可观测性是否完整"。
- **默认不启用**：`hooks=None` 时热路径不构造任何 ctx，W13–W17 行为零变化。

发射点的选择遵循"唯一出口"：`StepRunner.run_structured()` 的 `before_tool` 放在审批与 replay **之后**、真正执行之前（跳过/待批的调用由 W17 的 `STEP_REPLAYED` / `APPROVAL_REQUIRED` 事件承载，不污染"实际执行"计数）；模型点收在 `PlannerBase` 的 `_ask_next` / `_compose` / `_propose` / `_replan` 四个共用包装，两种规划器自动覆盖；run 级三点在 `AgentRuntime.run()`。`HookContext` 是 frozen 快照，改不了 `Decision` / `StepRecord`——能改决策等于开放第二条控制权矩阵。

### 2. 工具用法两阶段注入，按可见面裁剪

`AgentState` 新增 `tool_catalog` 与 `tool_instructions`。`StepRunner` 提供两个只读方法：

- `tool_catalog()`：用 `VisibilityDecision.describe_all()` 给每个可见工具一行 `name: description`（W8 实测约 20 token/个，30 个工具也能进 context）；
- `instructions_for(tool)`：只对**当前步骤选中的工具**调 `registry.instructions_of()`，注入 mission / principles / instructions 正文，且先查可见面——否则模型给一个可见面外的工具名就能把该工具全部用法套出来，等于用 prompt 绕过 W8 治理。

`LLMReasoner.next_action()` 把目录常驻、把选中工具的 instructions 附加到 body。关键点：这两串都由**代码**按 `(principal, stage)` 算，"工具是否可见"在控制权矩阵里归 code，模型只能在代码给的集合里选。全量 instructions 注入在 W8 实测占 2778 字符 vs 目录 531（19.1%），因此"选中后才注入"是能扩到 30 个工具的前提，不是优化。

### 3. 并发只接在工具执行，且默认关

`PlanExecutePlanner` 增加 `parallel_tools`（默认 `False`）与 `max_parallel=4`。默认关是为了让 W9 三档编排对比与既有基线逐字一致。开启后的执行顺序：

1. **决策阶段仍串行**：`_ask_next` 逐步骤问模型，保住 turn 序号、hook 顺序与 step span 语义。模型决策并发只会让 trace 变非确定，收益却小——延迟大头是工具的网络/检索 IO。
2. **执行阶段才并发**：`PlannerBase._run_batch()` 是全项目唯一的 `gather` 点，接收调用方构造好的协程（span / hook / checkpoint 仍由规划器按范式包裹，基类不认识观测层）。
3. **三道准入**：只把 `ready_steps()` 里互不依赖的步骤放进批次；预算按 `max_steps - steps` 截断（并发 N 步就是 N 个 step）；任何一步需人批则**整批退回串行**——同时弹两个审批框会让审批归属点裂成两处。
4. **结果按发起顺序落账**：`gather` 保证同序，`_record` 与 plan 状态更新与完成顺序无关；批内多步失败只按第一个重规划（重规划输入是整份 plan，已覆盖其余失败步）。

开关通过基类空实现 `configure_parallel()` + `AgentRuntime` 构造后调用注入，不改 `planner_factory` 签名——自定义规划器没有该方法就被跳过，不会被新 kwarg 炸掉。

### 4. Checkpoint 持久化是装配，不是新实现

`build_checkpoint_store(backend, directory)` 按配置返回存储：`memory`（默认，W17 行为）用 `InMemoryCheckpointStore`；`file` 用现有的 `resume.JsonRunStore`（一 run 一 JSON，满足协议），装配根据 `Settings.agent_checkpoint_backend` / `agent_checkpoint_dir` 选择。**不另造存储实现**：两套实现会漂移出两套续跑判据。明确不接 W7 的 `PgCheckpointStore`：签名是 `async save(Checkpoint)`，存的是记忆图状态快照，与 `save(Run)` 既不同型也不同语义。

## 代价与明确不做

- Hook 串行派发：慢 hook（外部通知）会拖住主链路，需要异步就自己 `create_task`。换取的是"观测完成"有确定序。
- `record.index` 在并发下反映发起顺序而非完成顺序；事件本身带 `step_id`，投影器据此区分，不受影响。
- 并发只对 `PlanExecutePlanner` 有效；`ReActPlanner` 是 D5 的对照组，刻意保持单步朴素，不接并发以免污染对比。
- 文件断点整份覆写，两个进程同时续跑同一个 run 会互相盖事件；`JsonRunStore.save()` 只允许事件数单向增长来兜底。生产多实例场景应换 PG/Redis 实现同一协议，本轮不做。
- 本轮不做 OTel SDK / Collector / W3C `traceparent`、A2A、多模态输入（仍按外部需求排期）。

## 验证

`tests/w18/test_p0_wiring.py` 9 条：七个 hook 点覆盖、hook 故障不打断但进 report、`on_error` 在失败路径触发、工具目录与 instructions 进 `AgentState`、并发重叠（`max_active == 2` 是并发真发生的硬证据）、默认串行、`file` 断点在**新 store 实例**上凭 run_id 续跑不重做、未知后端拒绝、装配根暴露 hooks/parallel 配置。全量 pytest、`ruff`、`mypy` 均通过；W9/W15/W16/W17 回归无变化。
