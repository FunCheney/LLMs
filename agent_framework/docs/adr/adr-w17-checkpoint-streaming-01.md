# ADR-W17-01：Checkpoint 与流式事件接进 agent loop

- 状态：Accepted
- 来源周次：W17
- 依赖：ADR-W11（统一执行模型）、ADR-W13（四级 Span 树）、ADR-W15（HITL / 护栏）、ADR-W16（统一装配根）

## 背景

W11 已经有一整套断点机制：`Run` / `Step` / `Attempt` / 九态状态机、只追加的事件流、`ResumableRunner`、时间线渲染。但它与 W13 接进 HTTP 的 agent loop 之间缺一段装配——`AgentRuntime.run()` 一次都没调用过它，队列任务也只是内存态。设计文档同时要求"事件驱动与全链路流式"，而 `/v1/agent/run` 返回的是整体 `JSONResponse`，前端只能等整轮结束。

两个缺口有同一个根因：**执行内核没有事件出口**。补两套各自独立的事件（一套给断点、一套给 SSE）会立刻在"审批等了多久""这步是否重跑"上给出两个答案，所以必须共用一条流。

## 决策

### 1. 一条 `AgentEvent` 流，两个消费者

执行内核发 `AgentEvent`（`run_started` / `thinking` / `tool_started` / `approval_required` / `step_replayed` / `tool_finished` / `run_finished`），`FanoutSink` 分发给：

- `RunProjector`：把事件投影进 `Run` 的事件流并逐步落盘；
- HTTP SSE 编码器：同一批事件直接编成 `text/event-stream` 帧。

事件是 agent 层的，不复用模型层的 `StreamEventType`：后者描述一次模型调用（`text_delta`），前者描述一次步骤（"准备调工具""等待审批"），混在一个枚举里前端就得靠 `data` 猜层级。

事件出口是**注入式**的：`build_agent_runtime()` 直接调用仍不发事件（W13–W16 零回归）；统一装配根显式打开 checkpoint。单次 SSE 请求传的 sink 优先于实例级 sink——每个请求有自己的队列。

### 2. 事件发射点选在唯一执行出口

- `StepRunner.run_structured()`：审批前发 `approval_required`（未批时抛 `ApprovalRequired`，不执行），审批后才发 `tool_started`，执行后发 `tool_finished`；
- `PlannerBase._ask_next()`：发 `thinking`，因此 ReAct / PlanExecute / 自定义规划器只要走共用循环就自动覆盖；
- `AgentRuntime.run()`：发 `run_started` / `run_finished`。

规划器通过**构造后 `bind_events()`** 接 sink，不改 `planner_factory` 签名——自定义规划器不会因为多一个 kwarg 而炸。

### 3. 跳过与重跑沿用 W11 判据

续跑键为 `(tool, args_digest)`：

- 已完成步命中 → `StepRunner` 返回 `replayed=True` 的 `StepRecord`，**不碰 executor**，副作用与账单都不重复；
- `RUNNING` / `WAITING_TOOL` 的步 → 标成 `TOOL_FAILED` 重跑，幂等键兜副作用；
- `WAITING_APPROVAL` 的步 → **绝不自动执行**（W10 红线），续跑停在这里等人。

`RunProjector` 额外加一条常驻的 `__agent_run__` 锚步：W11 的 `derive_state()` 只看已有步骤，步骤是边跑边加的，没有锚点时"第一个工具成功"就会把 run 推导成 `COMPLETED`，第二个工具再启动就是终态复活（非法迁移）。锚步在 `run_finished` 之前保持 `RUNNING`，让 run 状态跟着整轮走。

### 4. 取消是软取消

`POST /v1/agent/runs/{id}/cancel` 调 `Run.cancel()`，不硬杀协程。投影器每步从 store 回读一次（取消可能来自另一个 HTTP 请求），发现 `CANCELLED` 后在下一个 `tool_started` / `thinking` 抛 `RunCancelled`：当前步跑完，后续不再启动，断点保留可续跑。

### 5. 协议层

- `POST /v1/agent/run` 新增 `stream` / `run_id` / `resume`；同步与流式走同一个 `AgentRuntime.run()`，差别只在交付方式；
- 新增 `GET /v1/agent/runs/{id}`（返回 `Run` + 时间线）与 `POST /v1/agent/runs/{id}/cancel`；
- `POST /v1/agent/tasks` 透传 `run_id` / `resume`，长任务与同步运行共用断点语义。

## 代价与明确不做

- 投影器每事件从 store 回读一次，正确性优先于这点 IO；生产换 PG/Redis 实现时仍可保留（也可改成版本号乐观检查）。
- `__agent_run__` 锚步在时间线上多一行；`replay_keys()` 与时间线渲染都要显式跳过它。
- 本轮**不做** OTel SDK / Collector / W3C `traceparent`、A2A 协议、多模态输入；按外部需求排期。

## 验证

`tests/w17/test_checkpoint_stream.py` 8 条：续跑跳过已完成步、中断步重跑、审批红线、软取消、`AgentEvent ↔ SSE` 帧无损、三个协议端点、默认零回归。`make lint` / `make type` / `make prompts` / API 审计 / 全量 pytest 均通过。
