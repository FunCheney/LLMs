# 评测报告 · 2026-W48-migration（offline）

- golden：`evals/golden/golden_v1.jsonl` sha256:`7ef6235029b6`
- 生成时间：2026-11-26T21:34:40+08:00
- 总数 54：passed 50 / failed 0 / interrupted 0 / skipped 4

> **离线档声明**：本报告来自夹具回放，`success_rate` 只证明执行管道可用。
> 质量结论必须等在线档（`--live`）。未开 `--judge` 时 `judge_score` 为 `null`。

## 1. 分层指标

| 层 | 指标 | 值 | 样本数 |
|---|---|---|---|
| 任务 | success_rate | 100.00% | 50 |
| 任务 | interrupted_rate | 0.00% | 54 |
| 任务 | skip_rate | 7.41% | 54 |
| 工具 | tool_error_rate | 0.00% | 14 |
| 延迟 | latency p50 / p95 | 0.2ms / 1.8ms | 50 |
| 延迟 | first_token p50 / p95 | 0.2ms / n/a | 4 |
| 成本 | cost_per_task | 0.000000 CNY | 50 |
| 成本 | usage_estimated_ratio | 0.00% | 54 |
| 质量 | judge_score（1–5） | null（未开 judge） | 0 |
| 质量 | faithfulness | 0.00 | 9 |
| 质量 | answer_relevancy | 0.05 | 9 |
| 质量 | context_precision | 1.00 | 9 |

## 2. 难度与标签分布

| 维度 | 值 | 通过率 | 条数 |
|---|---|---|---|
| difficulty | 1 | 100.00% | 12 |
| difficulty | 2 | 100.00% | 26 |
| difficulty | 3 | 100.00% | 16 |
| tag | adversarial | n/a | 4 |
| tag | architecture | 100.00% | 2 |
| tag | auth | 100.00% | 1 |
| tag | changelog | 100.00% | 1 |
| tag | chat | 100.00% | 14 |
| tag | citation | 100.00% | 10 |
| tag | cost | 100.00% | 4 |
| tag | docs | 100.00% | 2 |
| tag | draft | 100.00% | 8 |
| tag | error | 100.00% | 7 |
| tag | eval | 100.00% | 4 |
| tag | explain | 100.00% | 1 |
| tag | fabrication | n/a | 1 |
| tag | idempotency | 100.00% | 1 |
| tag | latency | 100.00% | 1 |
| tag | mcp | 100.00% | 4 |
| tag | model | 100.00% | 1 |
| tag | multi-step | 100.00% | 4 |
| tag | observability | 100.00% | 3 |
| tag | premise | n/a | 1 |
| tag | product | 100.00% | 1 |
| tag | protocol | 100.00% | 3 |
| tag | queue | 100.00% | 1 |
| tag | ratelimit | 100.00% | 2 |
| tag | research | 100.00% | 10 |
| tag | resilience | 100.00% | 1 |
| tag | retry | 100.00% | 2 |
| tag | review | 100.00% | 1 |
| tag | security | 100.00% | 2 |
| tag | stream | 100.00% | 4 |
| tag | testing | 100.00% | 2 |
| tag | tool | 100.00% | 15 |
| tag | uncertainty | n/a | 1 |
| tag | upstream | 100.00% | 1 |
| tag | ux | 100.00% | 1 |
| tag | workflow | 100.00% | 1 |

### 按调用形态拆延迟（chat 与 stream 不是一个分布）

| kind | 条数 | latency p50 | latency p95 | 样本 |
|---|---|---|---|---|
| adversarial | 4 | n/a | n/a | 0 |
| chat | 12 | 0.1ms | 0.2ms | 12 |
| draft | 8 | 0.2ms | 0.2ms | 8 |
| error | 4 | 3.5ms | n/a | 4 |
| research | 10 | 0.1ms | 0.2ms | 10 |
| stream | 4 | 0.2ms | n/a | 4 |
| tool_call | 12 | 0.2ms | 0.2ms | 12 |

> 一条 case 有多个 tag 时会同时进各 tag 的分母，各 tag 条数之和大于总数是特性。

## 3. 趋势

2026-W45: 100.0%

## 4. 失败分类

本期无失败。

质量类失败 0 条，可靠性类 0 条。
两者分开看：前者要改 prompt/工具，后者要看厂商状态页。
