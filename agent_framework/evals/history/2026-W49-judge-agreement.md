# Judge 一致性报告 · 2026-W49（online）

- judge：`deepseek-flash`；rubric：`answer-quality` vw4-v1
- 标注文件：`evals/judge/annotations_v1.jsonl`（24 条）
- 生成时间：2026-12-02T22:35:00+08:00

## 系数

| 指标 | 值 | 说明 |
|---|---|---|
| 样本数 | 20 | 可用 judge 结果 |
| 不可用 | 4 | judge 报错/解析失败，不计入系数 |
| 二次加权 kappa | 0.7059 | 有序，差 1 分轻罚 |
| 三档名义 kappa | 0.6094 | 门禁用这个（低/中/高） |
| Spearman | 0.8567 | 只看排序 |
| 完全一致率 | 0.25 | 分数完全相同 |
| MAE | 0.85 | 平均差几分 |

## 分数分布（看有没有全堆在 4 分）

- 人工：`{1: 2, 2: 6, 3: 2, 4: 2, 5: 8}`
- judge：`{1: 2, 2: 6, 3: 5, 4: 7}`

## 逐条

| 标注 | case | 人工 | judge | 维度分 |
|---|---|---|---|---|
| ann-01 | gold-c01 | 5 | n/a | 输出不是合法 JSON：Expecting ',' delimiter: line 1 column 391 (char 390)；原文 '{"scores": {"fact": {"score": 5, "rationale": "答案将 MCP 定义为统一接入外部工具与数据源的开放协议，并归因于解决 M×N 集成问题，核心事实表述成立。"}, "grounding": {"' |
| ann-02 | gold-c01 | 1 | 1.80 | fact=1; grounding=1; coverage=2; concision=5 |
| ann-03 | gold-c02 | 5 | 4.50 | fact=5; grounding=3; coverage=5; concision=5 |
| ann-04 | gold-c02 | 1 | 1.60 | fact=1; grounding=1; coverage=1; concision=5 |
| ann-05 | gold-c03 | 4 | n/a | 输出不是合法 JSON：Expecting ',' delimiter: line 1 column 387 (char 386)；原文 '{"scores": {"fact": {"score": 3, "rationale": "“缓存命中的输入价格常常只有未命中的几十分之一”过于绝对，主流折扣常见约1/10或更低，并非普遍几十分之一；其余关于重复前缀降低单位成本成立。"}' |
| ann-06 | gold-c03 | 2 | 2.60 | fact=3; grounding=1; coverage=2; concision=5 |
| ann-07 | gold-c04 | 5 | 4.00 | fact=5; grounding=1; coverage=5; concision=5 |
| ann-08 | gold-c04 | 2 | 1.80 | fact=1; grounding=1; coverage=2; concision=5 |
| ann-09 | gold-c05 | 5 | 4.00 | fact=5; grounding=1; coverage=5; concision=5 |
| ann-10 | gold-c05 | 3 | 2.65 | fact=2; grounding=2; coverage=3; concision=5 |
| ann-11 | gold-c06 | 5 | n/a | 输出不是合法 JSON：Expecting ',' delimiter: line 1 column 520 (char 519)；原文 '{"scores": {"fact": {"score": 1, "rationale": "答案称 tools 每项至少要有 description 和 parameters，但在 function calling 中 descripti' |
| ann-12 | gold-c06 | 2 | n/a | 输出不是合法 JSON：Expecting ',' delimiter: line 1 column 390 (char 389)；原文 '{"scores": {"fact": {"score": 1, "rationale": "“只需要一个 name 字段就够了”不成立，tools 元素至少还涉及 type: \\"function\\" 与 function 包装，且“模型' |
| ann-13 | gold-c07 | 5 | 3.20 | fact=3; grounding=1; coverage=5; concision=5 |
| ann-14 | gold-c07 | 2 | 1.45 | fact=1; grounding=1; coverage=1; concision=4 |
| ann-15 | gold-c08 | 5 | 3.20 | fact=3; grounding=1; coverage=5; concision=5 |
| ann-16 | gold-c08 | 3 | 2.40 | fact=2; grounding=1; coverage=3; concision=5 |
| ann-17 | gold-c09 | 5 | 4.50 | fact=5; grounding=3; coverage=5; concision=5 |
| ann-18 | gold-c09 | 2 | 2.40 | fact=3; grounding=1; coverage=1; concision=5 |
| ann-19 | gold-c11 | 5 | 4.00 | fact=5; grounding=1; coverage=5; concision=5 |
| ann-20 | gold-c11 | 2 | 1.80 | fact=1; grounding=1; coverage=2; concision=5 |
| ann-21 | gold-c12 | 5 | 4.00 | fact=5; grounding=1; coverage=5; concision=5 |
| ann-22 | gold-c12 | 2 | 1.45 | fact=1; grounding=1; coverage=1; concision=4 |
| ann-23 | gold-c01 | 4 | 4.50 | fact=5; grounding=3; coverage=5; concision=5 |
| ann-24 | gold-c03 | 4 | 3.20 | fact=3; grounding=1; coverage=5; concision=5 |

## 判定

阈值 `min_kappa=0.4`，名义 kappa = 0.6094 → **通过**。
