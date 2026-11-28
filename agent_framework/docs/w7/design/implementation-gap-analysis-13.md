# W7 记忆系统：设计落地状态

> 更新于 2026-11-28。**生产链路已切换到目标态记忆系统**。本文是记忆相关文档的状态唯一入口：
> 设计基准在 `design/memory*.md`，接线细节在 `../answer-memory-flow-07.md`，边界判据在
> `../memory-vs-knowledge-02.md`。

## 0. 一句话结论

生产 `/v1/answer` 与 `/v1/memory` 现在直接调用 `TargetMemoryRuntime`：长期六表
（来源/身份/版本/证据/派生/outbox）+ 短期四表（TaskState/Events/Summaries/Checkpoints）
全部落 PostgreSQL，双游标、结构化摘要、版本乐观锁、候选→校验→生效管线在跑。
精简版 `LongTermMemory`/`WorkingMemory` 的公共 API 仍保留在框架层供回归与迁移使用，
但**不再是生产装配**。

## 1. 代码地图

### 框架层（`packages/agent_framework/src/agent_framework/memory/`）

| 模块 | 职责 | 设计对应 |
|---|---|---|
| `schema.py` | 三类记忆 kind、scope、evidence、status、六表结构、TaskState/Event/Summary/Checkpoint、双游标、MemoryResult | long §核心存储；short §1 |
| `migrations.py` | 版本化 DDL：v1 长期六表、v2 短期四结构、v3 向量列；幂等升级、拒绝隐式降级 | long §功能六；short §2 |
| `versioned.py` | MemoryStoreV2 协议；候选→校验→生效；三类差异化更新；来源优先级冲突；乐观锁；三条读路径；派生 stale；outbox 判定 | long §功能一~六 |
| `short_term.py` | 四存储协议 + 内存实现；五类写入；路径 A 恢复；路径 B 构造输入；三种移除 | short §2/§3/§7 |
| `compaction.py` | `before_model_call` 四步循环；token 计数协议；交互组压缩边界；摘要校验；安全提交 | short §4/§5/§6/§8 |
| `target_runtime.py` | 装配门面 + 接入设计 7 个时机 + 运维门面（add_source/forget/list_memories/close） | memory_apply |

### 产品层（`apps/growth_agent/src/growth_agent/`）

| 模块 | 职责 |
|---|---|
| `memory_target.py` | `MemoryStoreV2` 的 PG 六表实现；短期四存储 PG 实现；`build_pg_target_runtime()` 装配（事务 + `FOR UPDATE` 乐观锁、向量/关键词混合召回） |
| `memory.py` | 生产门面 `MemoryRuntime`：内部持有 `TargetMemoryRuntime`，对外保持 `recall_for_query/session_view/record_turn/forget_key` 签名；结构化摘要器；旧 `PgVectorMemoryStore` 保留供数据迁移与 e2e 测试 |

## 2. 设计文档逐项落地状态

| 设计文档要求 | 状态 | 实现位置 |
|---|---|---|
| long：三类记忆差异化更新（semantic 顶替 / episodic 追加 / procedural 验证后发布） | ✅ | `versioned._propose` / `_append_episodic` / `verify_method` |
| long：六表 + 版本化 + 来源分性质 + 适用条件 | ✅ | `schema.py` / `migrations.py` / `PgMemoryStoreV2` |
| long：两入口 `propose_from_source` / `remember_explicitly` | ✅ | `VersionedMemory` |
| long：常驻 / 属性 / 经验三条读取路径 | ✅ | `read_resident` / `query_attribute` / `recall` |
| long：来源矛盾按优先级处理（弱来源不顶替强来源） | ✅ | `evidence_priority()` + `_propose` 冲突分支 |
| long：派生依赖 stale + 撤回 + 删除传播 | ✅ | `mark_derivations_stale` / `retract` / `delete` |
| long：outbox 与版本同事务、执行前版本检查 | ✅ | `PgMemoryStoreV2.commit` / `outbox_task_is_stale` |
| long：全文 + 向量混合召回 | ⚠️ | 接口完成；有 embedder 走向量，无 embedder 退化为关键词召回（保守，偏漏不偏误） |
| long：LLM 原子候选提取器 | ⚠️ | 框架提供 `Candidate` 契约与 `propose()` 管线；生产用既有 `MemoryExtractor`（三 key 白名单）经 `extract_and_write()` 转成候选。通用候选抽取仍是调用方职责 |
| long：重复归并 / 案例提炼 / 主题概览 | ❌ | 只有依赖记录与 stale 标记，三种派生内容的生成未实现 |
| long：来源删除后重算依赖、抑制策略 | ❌ | 未实现 |
| short：TaskState/Events/Summary/Checkpoint + 双游标 | ✅ | `schema.py` / `Pg*Store` |
| short：五类写入时机 + 两条读路径 | ✅ | `TargetMemoryRuntime` 7 个门面 |
| short：token 预算压缩 + 交互组边界 + 安全提交 | ✅ | `compaction.py`；生产注入 `make_target_summarizer` |
| short：超大工具结果 offload 默认实现 | ❌ | 只有 `OffloadFn` 协议，未接 `WorkingMemory.truncate_tool_result` |
| apply：模型前/后、工具、检查点、任务结束、后台维护接入 | ⚠️ | 前 6 个时机有门面；后台 outbox worker 尚未启动（只有判定与队列表） |
| evl：三组对照 + 两个闭环端到端评估 | ❌ | 现有 `context_cost_ab.py` 评的是旧实现；新系统评估未补 |

## 3. 本次修复的两处语义缺陷

1. **scope 复核方向相反**：`active_identities()` 用 `identity.scope.contains(scope)`（记忆覆盖查询），
   而 `recall()` 复核用 `scope.contains(identity.scope)`（查询覆盖记忆），方向相反导致租户级记忆
   被召回后又被过滤；`read_resident/query_attribute` 按 scope 精确建键，租户级偏好在项目下读不到。
   已统一为 `identity.scope.contains(scope)`，并给精确读取加租户回退 `_identity_with_inheritance()`。
   新增 `test_tenant_scope_memory_inherited_by_project` 守护。
2. **冲突判定近乎死代码**：旧条件要求 `status ACTIVE and evidence_type INFERENCE`，
   但 INFERENCE 不在任何 `DEFAULT_POLICIES` 的接受集合里，走不到；真实矛盾来源
   （document_claim vs tool_observation）会静默 supersede。已改为按 `evidence_priority()` 比较来源强度：
   弱来源标 CONFLICT 不顶替，同级异源标冲突待复核，强来源顶替。同时未验证候选作为旁支 revision
   留痕，不再把已生效事实挤出当前值。新增 2 条回归测试守护。

## 4. 生产链路与降级语义

```
/v1/answer
  → ensure_answerer（惰性，复用 bge-m3）
  → build_memory_runtime(settings, gateway, embedder=...)
  → build_pg_target_runtime(dsn, embedder, summarizer)
  → MemoryRuntime 门面
      ├─ recall_for_query → TargetMemoryRuntime.recall（六表 + 主库复核）
      ├─ session_view     → context_material + build_messages_from_material（结构化摘要 + 双游标）
      └─ record_turn      → save_user_turn + on_final_answer + 显式指令时 extract_and_write
/v1/memory
  → GET  runtime.recall（同一门面）
  → DELETE runtime.forget_key（按 predicate/subject 定位并 hard delete）
```

降级语义保持 W7 纪律：`/v1/answer` 的记忆故障（召回/视图/写入）只记 WARNING，不挡回答；
`/v1/memory` 是运维面，失败抛 `CONFIG_ERROR`（500），不静默空结果。
`MEMORY=off` 时整条链路旁路，`session_view` 不调用。

## 5. 测试与验证

| 测试文件 | 守什么 |
|---|---|
| `packages/agent_framework/tests/w7/test_memory_target_design.py` | 目标态契约 16 条：long §7 八项 + 新增 3 条修复回归 + short 关键不变量 |
| `packages/agent_framework/tests/w7/test_long_term_memory.py` / `test_working_memory.py` / `test_memory_extract.py` | 精简版公共 API 回归（保留，保证升级不破坏既有调用方） |
| `apps/growth_agent/tests/test_answer_memory.py` | `/v1/answer` 记忆注入不污染 system、off 档旁路、消息结构基线 |
| `apps/growth_agent/tests/test_memory_target_runtime.py` | 新门面：`MemoryRuntime` → `TargetMemoryRuntime` 的映射、结构化摘要注入、forget_key |
| `apps/growth_agent/tests/test_memory_isolation.py` | 表级隔离：`rag_chunks` 拒绝、非法表名拒绝 |
| `apps/growth_agent/tests/test_memory_pgvector_e2e.py` | 旧表数据迁移/兼容（需 `PGVECTOR_DSN`，默认跳过） |

全量命令：`uv run pytest -q`；静态：`uv run ruff check . && uv run mypy .`。

## 6. 剩余边界（诚实交代）

- 后台 outbox worker 未启动：索引/缓存失效任务会入队但没人消费；当前每个 LLM 查询都回主库复核，
  所以索引落后不会返回失效版本，代价是少了一层缓存收益。
- 通用 LLM 原子候选提取、派生归并、来源删除重算、抑制策略未实现（见 §2 ❌ 行）。
- 评估脚本 `context_cost_ab.py` 的实验二仍是旧实现口径；新系统的三组对照需要重跑。
- 无 PG 环境下无法验证 `PgMemoryStoreV2` 的真实 SQL；框架层用内存实现守语义。

## 7. 面试口径

> "设计文档的六表、三类差异化更新、双游标、结构化摘要、乐观锁、outbox 一致性都落了代码，
> 而且已经切到生产：apps 层有 PG 六表 adapter，回答链路直接调 TargetMemoryRuntime。
> 我在对照时抓到并修了两个真 bug——scope 复核方向反了导致租户级继承失效，
> 冲突判定因为 INFERENCE 不在策略白名单里走不到——都补了回归测试。
> 还没做的是通用候选提取、派生归并和后台 outbox worker，我不会把设计当已实现讲。"

---

> **阅读顺序 13/13** · 设计与实现的逐项差距（最新状态唯一入口）
> **为什么排在这里**：最后收口：汇总 08-12 五份设计文档的落地状态、两处 bug 修复与剩余边界，并与 06/07 历史快照互指。先读前面具体设计再读它，才知道哪些是设计、哪些已落地。
> **阅读链**：上一篇 `memory_evl-12.md` → 终点
