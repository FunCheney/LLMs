# ADR-W19-01：Gateway 快照、模型调用与持久化读接口

- 状态：已采纳
- 周次：W19
- 关联：`adr-w18-p0-mechanism-wiring-01`、`adr-w17-checkpoint-streaming-01`、`adr-w13-observability-01`
- 设计来源：`desgin/observability-eval/ObservabilitySystem261218.md` 及其配套《统一数据模型与接入设计》

## 背景

W18 之前，telemetry 已完成阶段 0–2：Execution 作用域、四个决策边界、动作生命周期都已接入。
但观测在最关键的一环是空的——**模型调用**。

具体缺口：

1. `llm/client.py` 完全没有 telemetry 引用。模型调用数、重试、降级、成本都只能从
   Span 与 RequestLog 反推，而 Span 的粒度是"一次真实尝试"，不是"一次逻辑调用"。
2. 上下文快照不存在。设计里那个典型排障问题——"第一次搜索成功了，为什么恢复后
   回答里没有这条证据"——在当前代码里无法回答。
3. 记录只存在内存里，进程重启即丢，也没有受授权的读接口。

## 决策

### 1. 逻辑调用（ModelCall）与真实尝试（ModelAttempt）分开记

Gateway 的 Span 天然是"一次尝试"。重试 3 次、降级换 2 个候选，会让一次逻辑调用
产生多次上游请求。把两者合成一个数，就数不出重试与降级。

- `ModelCall` 在**熔断器之前**建立。熔断打开、缓存命中、路由失败都允许零尝试。
- `ModelAttempt` 在每次真实上游调用后记一条，`attempt_no` 在**整条候选链上连续编号**，
  换 alias 也不归零——否则降级链上"第几次尝试"会重算出假象。
- 两者通过 `call_id` 关联，多个 attempt 共享同一个 `snapshot_id`。

### 2. 未知成本不当作 0

超时请求拿不到 usage。此时 `cost_usd_micros` 留 `None`，`usage_source` 标 `unknown`，
汇总时计入 `unknown_cost_attempts`。

**为什么**：把未知当 0 会让"总成本"在故障期间看起来反而下降——正好在最需要成本数据的
时候给出误导性数字。HTTP 层同样返回 `null` 而非 `0`。

### 3. 快照声明 Gateway 收到的输入，不反推来源

`ContextSnapshot` 的 `provenance` 是**证据能力**，不是采集精度：

| 级别 | 证据 | 来源 |
|---|---|---|
| `messages` | 角色、顺序、长度、指纹 | 所有 Gateway 调用 |
| `segments` | 历史 / 任务 / 观察 / 工具说明等来源片段 | `LLMReasoner._ask` 显式声明 |
| `allocated` | 候选、预算、选中与排除原因 | 只有真实使用 ContextBuilder 时 |

证据不足时**降级**而不是猜测。不能从一段拼好的 user 文本反推"记忆占了多少"——
那是编数据。

`representation` 字段区分"模型看到的是真实结果"还是"续跑跳过的占位符"，
这是定位断点恢复信息丢失的唯一可落地证据。

**不改字节**：来源片段经 ContextVar 传给网关，不动 `ChatCall`、不改发往模型的任何字节。
`pending_segments` 关闭时连清单都不构造。

### 4. 流式调用在生成器局部持有 call

异步生成器在 `yield` 期间会把 ContextVar 暴露给消费方。实现上用委托结构，
并在**本生成器的 Context 内显式 `aclose()` 内层**。

**为什么**：交给事件循环的 finalizer 回收，会在另一个 Context 里 reset span 的
ContextVar token，直接抛 `Token was created in a different Context`，
失败流就从 trace 里消失。这是实现中被测试抓到的真实故障，不是预防性设计。

一次流式调用是一次逻辑请求，delta 不是请求——按 delta 记会让模型请求数虚高几十倍。

### 5. 读接口默认关闭，且拒绝匿名主体

记录器本身只供受信本地代码读取（内容标签用进程内密钥，不能跨进程持久关联）。
因此：

- `telemetry_read_api_enabled` 默认 `false`；
- 授权依据是认证层写入的 `request.state.principal`，**不是**请求头、请求体或用户提交的
  `run_id`——那些都可以伪造；
- 未获授权一律 404 而非 403，避免泄露"这个 run 存在"；
- 跨 run 引用 execution_id 必须失败，不能靠猜。

### 6. 持久化用 SQLite 单写者，轨迹不进 Checkpoint

`SqliteRecorder` 在一个事务里写整棵执行树：要么全有要么全无。避免出现"有节点没有动作"
的半截轨迹——那比没有轨迹更难查。

**不塞进 Checkpoint**：Checkpoint 是控制路径（决定下一步能做什么），观测是只读投影。
混在一起会让"能否恢复"依赖"观测是否写成功"，也会让观测的保留策略被断点生命周期绑架。

`ordinal` 启动时从库里恢复水位，避免重启后序号回退撞 `UNIQUE(run_key, ordinal)`。
单写者假设：多进程并发写需要存储层做原子认领与带版本写入，不能用无锁 MAX+1 假装并发安全。

### 7. 成本只由 attempt 汇总

`RunTrace.cost`、`RequestLog`、Span、`ModelAttempt` 四处都有成本。**不相加**。
计费以独立账本为准，`ExecutionUsage` 只汇总去重后的尝试。

## 被否决的方案

- **给 `ChatCall` 加 `source` 字段传片段**：改动业务契约，且让观测开关有可能影响请求内容。
  改用 ContextVar，零字节影响。
- **把 attempt 编号按候选重置**：降级链上会出现两个 `attempt_no=1`，
  "第几次才通"变得不可读。
- **快照复用相同内容**：内容相同也保留不同 `snapshot_id`。一次逻辑请求一份快照是硬约束，
  否则无法回答"这次调用用了哪份输入"。
- **读接口默认开启**：记录器不是鉴权系统，内容标签不可跨进程持久关联。

## 影响

- 新增 `telemetry/sqlite_store.py`、`telemetry/projections.py`；
  扩展 `telemetry/contracts.py` 与 `recorder.py`。
- `semantics.py` 新增 `gen_ai.call_id`、`context.snapshot_id` 及模型调用/成本口径。
- `llm/client.py` 的 `chat` / `_chat_impl` / `stream` 接入 call 与 attempt；
  `planner/reasoners.py` 声明 segments 片段。
- 新增 4 个读端点（`/executions`、`/trajectory`、`/events`、`/snapshots/{id}`）。
- 未接入时行为零变化：默认 `NoopRecorder`，不构造清单，不产生额外 Span。

## 验证

`tests/w19/` 47 项：

- **call/attempt 分离**：重试产生 1 call + 2 attempts；跨 fallback 编号连续；全链失败仍落账。
- **成本口径**：超时未知成本计入 `unknown_cost_attempts`；估算与上报 usage 分别标记。
- **快照**：`messages` / `segments` 两级 provenance；开关关闭时请求字节不变；正文永不入库。
- **持久化**：换新连接读回、ordinal 重启后续接、scope 隔离、未知成本往返不归零。
- **授权**：默认关闭、拒绝匿名、拒绝缺失主体、跨 run 引用 404。
- **端到端**：并行倒序完成仍按决策顺序、同参数重复调用可区分、纯回答无动作、
  续跑标 `replayed` + `placeholder` 且不进执行器、待审批不虚构结果、观测故障不改业务结果。

全量 1697 passed / 30 skipped；`ruff` 与 `mypy` 全绿。
