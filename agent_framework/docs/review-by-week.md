# 按周复习索引：evals/scripts 与 tests

> 生成于 2026-11-26，同日按本表把文件物理迁移到 `w1/` … `w12/`。覆盖 **28** 个脚本 + **77** 个测试文件，另有 2 个共用文件留在测试根目录。

## 0. 目录已经按周拆开（2026-11-26 迁移）

```
evals/scripts/w1/ … w12/          # 28 个脚本，每周一个子包（含 __init__.py）
packages/agent_framework/tests/w1/ … w12/   # 77 个测试文件
packages/agent_framework/tests/  # conftest.py、gateway_helpers.py、fixtures/ 留在根目录
```

迁移时同步改了三类硬编码，否则会断：

1. `parents[N]` 深度 +1（原来指仓库根的 `parents[3]` 现在是 `parents[4]`）；
2. 跨周脚本 import 改成包内绝对导入（`from evals.scripts.w1.bench_baseline import LogCapture`）；
3. `Makefile` 的 9 条命令指向新路径；`pyproject.toml` 加了 `pythonpath` 让
   `from conftest import ...` 仍可解析。

**迁移后实测**：`1501 collected / 1471 passed / 30 skipped`，与迁移前完全一致；
`make smoke/golden/e2e/baseline`、`run_eval`、`make gate` 全通过。

分类依据（按优先级）：文件顶部 docstring 自述的 `Wn Dm` → `docs/wN/` 任务书与 ADR 的文件名引用 →
`docs/log.md` 周记录。修改时间**不作为依据**（2026-11-24 批量改别名时大批文件被重写）。

## 1. 十二周总览

| 周 | 主题 | 脚本数 | 测试数 | 复习命令 | 本次实跑 |
|---|---|---:|---:|---|---|
| W1 | 网关与协议底座 | 2 | 14 | `uv run pytest -k "config or conformance"` | 146 passed |
| W2 | 运行底座 | 3 | 7 | `uv run pytest -k session` | 23 passed |
| W3 | 评测体系 | 4 | 5 | `make golden` | 54 条 / 三档分布 |
| W4 | Judge 与回归门禁 | 3 | 4 | `make judge-agreement` | 24 条可用 / kappa 0.3429 |
| W5 | 检索栈 | 1 | 4 | `uv run pytest -k "retrieval_metrics or retrieval_pipeline"` | 44 passed |
| W6 | 知识治理 | 1 | 6 | `uv run pytest -k "citation or acl"` | 68 passed |
| W7 | 上下文与记忆 | 1 | 6 | `uv run pytest -k "context or memory"` | 112 passed / 5 skipped |
| W8 | 工具与沙箱 | 1 | 9 | `uv run pytest -k "skill or sandbox or visibility or mcp"` | 162 passed |
| W9 | Agent 范式 | 2 | 5 | `uv run pytest -k "planner or trajectory or multi_agent"` | 102 passed |
| W10 | 产品化 | 1 | 3 | `uv run pytest -k "injection or guardrail"` | 95 passed |
| W11 | 稳定性与受控进化 | 5 | 11 | `uv run pytest -k "breaker or idempotency or runtime_model or slo"` | 89 passed |
| W12 | 框架化与收官 | 4 | 3 | `uv run pytest -k "public_api or cli"` | 48 passed |

## 2. 逐周清单

### W1 · 网关与协议底座

四家 adapter 的一致性、重试/流式归属、配置与录制夹具。

**脚本**（`evals/scripts/w1/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `bench_baseline.py` | Day5 · 首 token / 延迟 / token / 成本的基线对比表。 | W2 |
| `record_fixtures.py` | Day5 · 真机录制夹具（把"手写协议样本"换成"真机流量"）。 | W1 Day5 |

**测试**（`packages/agent_framework/tests/w1/`）

| 文件 | 在守什么 |
|---|---|
| `test_anthropic.py` | Anthropic 的单家细节：system 顶层、tool_result 合组、分段 usage、thinking |
| `test_bench_baseline.py` | 基线脚本的离线自测。 |
| `test_config.py` | 配置层测试：结构错误必须在启动时炸，凭据缺失必须在首次使用时炸。 |
| `test_cost.py` | 可观测层测试：成本、打码、request_id 作用域。 |
| `test_conformance.py` | A1–A8：provider 一致性（conformance）测试。 |
| `test_gateway_retry.py` | 重试归属与 fallback（A9 + 教程 §9 的 test_gateway_retry）。 |
| `test_gateway_stream.py` | 流式链路测试：committed 状态机（A10）、空流、资源释放、计量一致（A11）。 |
| `test_live.py` | 真机用例（-m live）：只有需要验证"我们对协议的理解"时才跑。 |
| `test_openai_compat.py` | openai_compat 的单家细节：协议噪声、组装器、差异 flags。 |
| `test_record_fixtures.py` | 录制器的离线自测（不联网、不需要任何 key）。 |
| `test_router.py` | 路由层测试：只回答"候选是谁"，不回答"要不要 fallback"。 |
| `test_server_chat.py` | HTTP 层测试：POST /v1/chat 的状态码、投影与帧格式。 |
| `test_sse.py` | SSE 编解码（A12）：帧必须可逆，且不许把内部字段漏出去。 |
| `test_types.py` |  |

**复习命令**：`uv run pytest -k "config or conformance"` → 本次实跑 146 passed。

### W2 · 运行底座

会话、队列、限流、trace、smoke 门禁。

**脚本**（`evals/scripts/w2/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `w2_e2e_check.py` | W2 端到端自检：过载 503 / 任务端点 / trace 贯穿（离线档，零网络）。 | W2 |
| `locustfile.py` | W2 D4 · 压测脚本（locust）：打 /v1/chat 的 stream 与非 stream 两类。 | W2 D4 |
| `run_smoke.py` | W2 D5 · 10 条 smoke eval 的最小 runner（CI 门禁的执行体）。 | W2 D5 |

**测试**（`packages/agent_framework/tests/w2/`）

| 文件 | 在守什么 |
|---|---|
| `test_session.py` | 会话层测试（W2 D1）。 |
| `test_queue.py` | 任务队列测试（W2 D2）：状态机、失败可见、队列满、trace 贯穿。 |
| `test_tasks_api.py` | POST /v1/tasks / GET /v1/tasks/{id} 的 HTTP 层测试（W2 D2）。 |
| `test_smoke_runner.py` | smoke runner 的门禁能力测试（W2 D5 / Gate「反向验证能拦住」）。 |
| `test_tracing.py` | trace 贯穿测试（W2 D3）。 |
| `test_concurrency.py` | 并发闸门测试（W2 D2 / Gate「过载不自重试」）。 |
| `canonical_input.py` | conformance 的**唯一**输入真相源。 |

**复习命令**：`uv run pytest -k session` → 本次实跑 23 passed。

### W3 · 评测体系

指标字典、golden set、批量 runner、Langfuse、失败分类。

**脚本**（`evals/scripts/w3/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `offline_fixtures.py` | 离线档的网关工厂（W3 抽出，run_smoke 与 run_eval 共用）。 | W3 |
| `validate_golden.py` | golden set 的静态校验（W3 D2，进 CI）。 | W3 D2 |
| `run_eval.py` | W3 D3 · golden 批量评测 runner（make eval 的执行体）。 | W3 D3 |
| `classify_failures.py` | 失败自动分类（W3 D5）：规则先行，LLM 兜底。 | W3 D5 |

**测试**（`packages/agent_framework/tests/w3/`）

| 文件 | 在守什么 |
|---|---|
| `test_metrics.py` | 指标层的边界用例（W3 D1 / Gate「指标可定义」）。 |
| `test_golden_dataset.py` | golden set 的守门测试（W3 D2）。 |
| `test_run_eval.py` | 批量 runner 的行为测试（W3 D3 / Gate 3、4、5）。 |
| `test_langfuse_exporter.py` | Langfuse exporter 的测试（W3 D4 / Gate 6「trace 落地 + 缺 key 自动降级 |
| `test_classify_failures.py` | 失败分类器的规则测试（W3 D5 / Gate 7「UPSTREAM 与 HALLUCINATION 不混淆」）。 |

**复习命令**：`make golden` → 本次实跑 54 条 / 三档分布。

### W4 · Judge 与回归门禁

一致性系数、回归门禁口径、四层归因。

**脚本**（`evals/scripts/w4/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `judge_agreement.py` | Judge 一致性校验（W4 D1）：make judge-agreement。 | W4 D1 |
| `regression_gate.py` | CI 回归门禁（W4 D3）：指标劣化就让流水线变红。 | W4 D3 |
| `attribute_failure.py` | 四层归因（W4 D4）：把"失败"变成"该改哪一层"。 | W4 D4 |

**测试**（`packages/agent_framework/tests/w4/`）

| 文件 | 在守什么 |
|---|---|
| `test_judge.py` | W4 D1 · Judge 与一致性系数的边界用例。 |
| `test_ragas.py` | W4 D2 · RAGAS 三指标的边界用例。 |
| `test_regression_gate.py` | W4 D3 · 回归门禁的口径用例。 |
| `test_attribute_failure.py` | W4 D4 · 四层归因的用例。 |

**复习命令**：`make judge-agreement` → 本次实跑 24 条可用 / kappa 0.3429。

### W5 · 检索栈

Recall@K / MRR / nDCG、RRF、查询改写、知识层不变量。

**脚本**（`evals/scripts/w5/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `retrieval_metrics.py` | W5 D2 · 检索质量指标：Recall@K / MRR / nDCG@K，**口径走 RetrievalPipe | W5 D2 |

**测试**（`packages/agent_framework/tests/w5/`）

| 文件 | 在守什么 |
|---|---|
| `test_knowledge_base.py` | 知识层与检索层的契约不变量（W5 D1）。 |
| `test_retrieval_metrics.py` | 检索指标脚本的自测（W5 D2 / Gate「指标可定义」）。 |
| `test_retrieval_pipeline.py` | 检索流水线与 RRF 的契约（W5 D2/D3）。 |
| `test_query_rewrite.py` | 查询改写的边界用例（W5 D4 / Gate「成本可查 + 失败降级」）。 |

**复习命令**：`uv run pytest -k "retrieval_metrics or retrieval_pipeline"` → 本次实跑 44 passed。

### W6 · 知识治理

引用溯源、增量索引、ACL、上下文组装、治理三条。

**脚本**（`evals/scripts/w6/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `citation_accuracy.py` | W6 D1 · 引用准确率抽样（对 chunk 级 gold）。 | W6 D1 |

**测试**（`packages/agent_framework/tests/w6/`）

| 文件 | 在守什么 |
|---|---|
| `test_citation.py` | 引用溯源的契约（W6 D1）。 |
| `test_citation_accuracy.py` | 引用准确率抽样脚本的单测（W6 D1 / Gate 6 #2）。 |
| `test_acl.py` | ACL 过滤的契约（W6 D3）。 |
| `test_incremental.py` | 增量索引的契约（W6 D2）。 |
| `test_context_assemble.py` | 上下文组装的契约（W6 D4）。 |
| `test_governance.py` | 知识治理的契约（W6 D5）。 |

**复习命令**：`uv run pytest -k "citation or acl"` → 本次实跑 68 passed。

### W7 · 上下文与记忆

预算分配、工作记忆、长期记忆四阶段、drift 三指标。

**脚本**（`evals/scripts/w7/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `context_cost_ab.py` | W7 · 上下文与记忆的两档对照实验（Gate 7 #7 / #11 的执行者）。 | W7 |

**测试**（`packages/agent_framework/tests/w7/`）

| 文件 | 在守什么 |
|---|---|
| `test_working_memory.py` | W7 D2 工作记忆的单测：摘要触发 / 幂等 / 20 轮不超限 / 截断可恢复。 |
| `test_long_term_memory.py` | W7 D3 长期记忆的单测：四阶段闭环 / 幂等 / 冲突 / 污染 / 遗忘传播。 |
| `test_memory_extract.py` | W7 D3 记忆提取的单测：JSON 解析容错 / 信任级标注 / 显式确认。 |
| `test_context_budget.py` | W7 D1 预算分配器的单测。 |
| `test_context_builder.py` | W7 D1/D4 组装器与退化缓解的单测。 |
| `test_context_drift.py` | W7 D4 Drift 三指标的单测。三指标各一个可触发的构造 + 纯规则（零 LLM）。 |
| `test_memory_target_design.py` | 目标态契约 16 条：三类差异化更新、scope 继承、来源优先级冲突、双游标、交互组边界、超预算红线。 |

**产品层记忆测试**（`apps/growth_agent/tests/`，生产已切目标态后新增/保留）

| 文件 | 在守什么 |
|---|---|
| `test_memory_target_runtime.py` | 新生产门面：`MemoryResult→MemoryItem` 映射、双游标会话视图、事件落地、按 predicate 删除。 |
| `test_answer_memory.py` | `/v1/answer` 记忆注入不污染 system、off 档旁路、无记忆时 W6 消息结构不变。 |
| `test_memory_isolation.py` | 记忆与知识库表级隔离（拒绝 `rag_chunks` 与非法表名）。 |
| `test_memory_pgvector_e2e.py` | 旧表数据兼容/迁移（需 `PGVECTOR_DSN`，默认跳过）。 |

**推荐入口**：`docs/w7/design/implementation-gap-analysis-13.md`（设计落地状态唯一入口，
含两处已修缺陷与剩余边界）；设计基准在 `docs/w7/design/memory*.md`。

**复习命令**：`uv run pytest -k "context or memory"`。

### W8 · 工具与沙箱

MCP 协议边界、录制回放、Skill 六层规范、执行器五道门。

**脚本**（`evals/scripts/w8/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `tool_boundary_check.py` | W8 边界与受控执行的自检脚本（Gate 8 的证据来源）。 | W8 |

**测试**（`packages/agent_framework/tests/w8/`）

| 文件 | 在守什么 |
|---|---|
| `test_mcp_boundary.py` | W8 D1：协议边界的**结构性**断言（Gate 8 #1）。 |
| `test_mcp_client.py` | W8 D1：MCP Client 的协议边界。 |
| `test_tool_replay.py` | W8 D2：录制回放。 |
| `test_skill_spec.py` | W8 D3：Skill 六层规范与 A14 参数校验。 |
| `test_skill_validator.py` | W8 D3：完成标准校验（第 6 层的执行者）。 |
| `test_skill_executor.py` | W8 D4：执行器五道门。 |
| `test_sandbox.py` | W8 D4：沙箱三道边界（路径 / 命令 / 网络）+ 超时 + 输出上限。 |
| `test_visibility.py` | W8 D4：最小模型可见面 + 注册表（动态加载 / 热重载 / 渐进式加载）。 |
| `test_action_runtime.py` | W8 D5：Action Runtime 与三个 badcase。 |

**复习命令**：`uv run pytest -k "skill or sandbox or visibility or mcp"` → 本次实跑 162 passed。

### W9 · Agent 范式

规划器、Agentic Search、多智能体、过程层评测与三方案对照。

**脚本**（`evals/scripts/w9/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `trajectory_eval.py` | Trajectory（过程）层指标（W9 D5）。 | W9 D5 |
| `agent_paradigm_ab.py` | 单 Agent vs 多 Agent 的三层对比实验（W9 D5）。 | W9 D5 |

**测试**（`packages/agent_framework/tests/w9/`）

| 文件 | 在守什么 |
|---|---|
| `test_planner.py` | W9 D1：规划器地基（状态机、三道上限、死循环、控制权矩阵）。 |
| `test_research_planner.py` | W9 D2：Agentic Search（缺口驱动 + 三个停止条件 + 证据/假设分区）。 |
| `test_multi_agent.py` | W9 D3：多智能体编排（三道守卫、环路指纹、预算累计、共享状态版本号）。 |
| `test_multi_agent_langgraph.py` | W9 D4：自研 supervisor 与 LangGraph 对照实现——同一张图，结果必须可比。 |
| `test_trajectory_eval.py` | W9 D5：Trajectory（过程）层指标的口径。 |

**复习命令**：`uv run pytest -k "planner or trajectory or multi_agent"` → 本次实跑 102 passed。

### W10 · 产品化

SEO 流水线、风格化、提示注入、四层护栏与 HITL。

**脚本**（`evals/scripts/w10/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `run_redteam.py` | 红队用例批量跑（W10 D3）：10 条注入必须全拦，6 条正常必须全放。 | W10 D3 |

**测试**（`packages/agent_framework/tests/w10/`）

| 文件 | 在守什么 |
|---|---|
| `test_injection.py` | W10 D3：注入检测与隔离的边界。 |
| `test_guardrails.py` | W10 D4：护栏四层（输入 / 输出 / 行为 / HITL）的边界。 |
| `test_guardrail_pipeline.py` | W10 D4：GuardrailPipeline —— 四层护栏的唯一入口。 |

**复习命令**：`uv run pytest -k "injection or guardrail"` → 本次实跑 95 passed。

### W11 · 稳定性与受控进化

SLO、熔断/降级、幂等续跑、Fork/Ablation、Feature Flag。

**脚本**（`evals/scripts/w11/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `chaos.py` | 混沌演练（W11 D2）：三类故障注入 + 四项自愈/边界性质。 | W11 D2 |
| `resume_drill.py` | 断点续跑 + Run Timeline 演练（W11 D3）。 | W11 D3 |
| `w11_fork_ablation.py` | W11 D4：一个消融（Ablation）+ 一个分叉对照（Fork）。 | W11 D4 |
| `cost_ab.py` | 成本三手段单变量 A/B（W11 D5 / Gate 11 #10）。 | W11 D5 |
| `kill_switch_drill.py` | Kill Switch 演练（W11 D5 / Gate 11 #9）。 | W11 D5 |

**测试**（`packages/agent_framework/tests/w11/`）

| 文件 | 在守什么 |
|---|---|
| `test_slo.py` | W11 D1：SLO、误差预算、告警边界。 |
| `test_circuit_breaker.py` | W11 D2：熔断器的边界——它**只**做"决定不再尝试"，不做重试。 |
| `test_degradation.py` | W11 D2：降级策略——**不重试**、**不伪装成功**、**必须留结构化标记**。 |
| `test_idempotency.py` | W11 D3：幂等键——同一个请求只执行一次，且"正在执行"也要挡住。 |
| `test_runtime_model.py` | W11 D3：统一执行模型——九态、非法迁移、旧枚举收敛、事件重放。 |
| `test_resume_timeline.py` | W11 D3：断点续跑 + Run Timeline——"重启"必须能真的重启一次。 |
| `test_assets.py` | 资产版本（W11 D5）。 |
| `test_bootstrap.py` | bootstrap 接线（W11 D5）。 |
| `test_difficulty_router.py` | 难度分流（W11 D5 / architecture §8）。 |
| `test_flags.py` | Feature Flag（W11 D5）。 |
| `test_semantic_cache.py` | 语义缓存（W11 D5）。 |

**复习命令**：`uv run pytest -k "breaker or idempotency or runtime_model or slo"` → 本次实跑 89 passed。

### W12 · 框架化与收官

公共 API、脚手架、覆盖率、趋势图、API 审计。

**脚本**（`evals/scripts/w12/`）

| 文件 | 职责（取自模块 docstring） | 周标 |
|---|---|---|
| `coverage_report.py` | 离线覆盖率报告（W12 D2）。 | W12 D2 |
| `plot_trends.py` | 12 周指标趋势图（W12 D3）。 | W12 D3 |
| `api_audit.py` | 公共 API 审计：谁在用框架的哪个符号。 | W12 D1 |
| `scaffold_drill.py` | 脚手架 + 打包演练（W12 D2）。 | W12 D2 |

**测试**（`packages/agent_framework/tests/w12/`）

| 文件 | 在守什么 |
|---|---|
| `test_public_api.py` | 公共 API 契约测试（W12 D1）。 |
| `test_cli.py` | agent create 脚手架的纯函数测试。 |
| `test_framework_smoke.py` | 骨架冒烟测试：保证重构后项目仍可导入、可启动。 |

**复习命令**：`uv run pytest -k "public_api or cli"` → 本次实跑 48 passed。

## 3. 跨周共用：先读这几个

| 文件 | 为什么先看 |
|---|---|
| `conftest.py`（根目录） | 共享夹具加载器与 httpx.MockTransport 工厂。；所有周次的测试都依赖它，读它比读单个用例划算 |
| `gateway_helpers.py`（根目录） | Day4 链路层测试的共用构造物。；所有周次的测试都依赖它，读它比读单个用例划算 |
| `evals/scripts/w3/run_eval.py` | W3 写的主 runner，W4/W6/W7/W8 都往里加指标；先懂它再看各周报告 |
| `evals/scripts/w4/regression_gate.py` | W4 写的门禁，W7/W8/W11 都引用；`evals/history/` 的快照靠它判红绿 |
| `evals/scripts/w4/judge_agreement.py` | W4 的一致性校验，离线档给的是**地板**不是可信度 |
| `evals/scripts/w3/classify_failures.py` | W3 的失败分类，W11 归因链复用；先分「上游中断」还是「模型答错」 |

## 4. 边界与坑

- **W10 与 W11 容易混**：W10 是产品能力（注入/护栏/SEO），W11 是稳定性（熔断/幂等/SLO）。
  `test_guardrail_pipeline.py` 的 docstring 写 W10 D4，但 `docs/w11/` 引用它——本表按 docstring 归 W10。
- **W1 文件最少被文档引用**：W1 时的记录写在 `docs/w1/w1-day4.md` / `w1-day5.md` 而不是任务书，
  所以以文件 docstring 为准；`test_types.py` 没有 docstring，按同批提交归入 W1（**这一条是推断**）。
- **W2 的 `canonical_input.py` 不是测试文件**：它是 conformance 的唯一输入真相源，被 W1 的测试引用，归 W2 只是因为文件生于 W2。
- 复习命令里的计数是 **2026-11-26 实跑**结果；别再手加 `-q`（`pyproject.toml` 的 `addopts` 已带）。
- `canonical_input.py` 归 W2，但被 W1 的 conformance 和多个评测脚本引用，迁移后仍在 `tests/w2/`；
  靠 `pyproject.toml` 的 `pythonpath` 让旧的 `from canonical_input import ...` 继续可用。
- 历史文档（`docs/w1/`…`docs/w12/`、`docs/adr/`、`evals/history/`）里的命令路径保留当时原样，
  是历史快照，不要拿它们当现在的入口。
- 完整运行手册见 `docs/w2-w3-runbook.md`；本文只做按周找文件，不重复命令细节。
