---
id: judge.answer-quality
version: w4-v1
scenes:
  - judge
supersedes: ""
owner: evals
changelog: |
  初版。四维（fact / grounding / coverage / concision），权重 0.40 / 0.25 / 0.20 / 0.15，
  只在 1/3/5 写锚。W48 一致性复盘（24 条标注、名义 kappa 0.6094）之后补三条
  格式硬约束：rationale 限长、禁 ASCII 双引号、标点必须半角。
low: 1
high: 5
rationale_max_chars: 60
prompt:
  template: |
    {{preamble}}

    评分维度和锚定描述：
    {{dimensions}}

    只输出一个 JSON 对象，不要任何解释性前后缀：
    {{json_shape}}

    {{footer}}

    格式硬约束（违反会导致整条评审作废）：
    {{format_rules}}
  preamble:
    - 你是严格的答案质量评审员。按下面的维度和分值锚给答案打分。
    - 分值范围 {{low}}–{{high}} 的整数，不许给小数。
  footer:
    - rationale 必须指向答案里的具体内容（引用原文片段或指出缺失），
    - 不要写“整体不错”这类无法核对的评语。
  format_rules:
    - 每个 rationale 不超过 {{rationale_max_chars}} 字；
    - rationale 里不要出现 ASCII 双引号（"）；要引述原文片段或字段名，改用中文引号「」；
    - JSON 的引号与逗号必须是半角 ASCII，字符串内部不许换行。
dimensions:
  - key: fact
    label: 事实准确
    weight: 0.4
    question: 答案里的事实性陈述是否成立，有没有可以指出的错误
    anchors:
      1: 存在明确的事实错误，会把读者引向错误做法
      3: 主体正确，但有一处细节不严谨（如把上限说成常见值）
      5: 全部事实性陈述都成立，且没有含糊其辞的兜底说法
  - key: grounding
    label: 引用支撑
    weight: 0.25
    question: 答案中的关键结论能否被给定引用支撑；没有引用时是否明确标注为推断
    anchors:
      1: 引用了不存在的来源，或把推断说成既定事实
      3: 结论与引用方向一致，但有一处结论在引用里找不到对应
      5: 每条关键结论都能在引用中找到对应，超出引用的部分明说是推断
  - key: coverage
    label: 覆盖度
    weight: 0.2
    question: 是否回答了问题的主问题和它的次要子问题
    anchors:
      1: 答非所问，或只重复了问题
      3: 覆盖主问题，但缺 1 个次要子问题
      5: 主问题与全部次要子问题都有明确回答，没有遗漏
  - key: concision
    label: 简洁
    weight: 0.15
    question: 是否在回答问题的前提下尽量短，有没有与问题无关的铺陈
    anchors:
      1: 大段与问题无关的内容，读者要自己找答案
      3: 有 1–2 句可删的铺垫或重复
      5: 每句话都在推进答案，删任何一句都会丢信息
sha256: "6408c1bf7bb6"
---

# answer-quality@w4-v1

判断题的评分尺。`evals/judge/rubric.py` 从这里加载，不再把维度写在代码里。

## 为什么锚只写 1 / 3 / 5

写全 5 档会让 prompt 长一倍，而模型对相邻档的分辨力并没有变好——2 分和 4 分
被“介于两档之间”隐含，实测分布并不比三段式均匀。真正决定区分度的是
**锚定描述必须是可观察的行为**（“漏掉一个次要子问题”），不是形容词
（“较好”“一般”）。形容词换来的回答永远是 4 分：它安全又体面。

代价写在 W48 的复盘里：54 条 case 曾有 51 条落在 4 分，方差趋近 0，
趋势图上是一条直线。**一个没有方差的指标等于没有指标。**

## 为什么要求 rationale 指原文

没有依据的分数不可审计：事后没人能说清“这个 3 分是怎么来的”，
于是改 rubric 只能靠猜。代价是 prompt 变长、成本上升——但比“分数没法解释”便宜。

## 三条格式硬约束是事故换来的

W48 那一轮 24 条标注里有 4 条（16.7%）判官输出无法解析，报错全是同一句
`Expecting ',' delimiter`：rationale 里引了 `"name"` / `"type"` 这类 ASCII
双引号却没转义，字符串提前闭合。所以现在写死三条：限长（写长是主因）、
禁 ASCII 双引号（改用「」）、标点半角。

它们写在 prompt 里的成本是四行，收益是不再静默丢掉六分之一的样本。
解析侧不做“自动修复引号”——猜错一次就会把 3 分记成 5 分。

## 改动须知

改任何字段（包括 `changelog`）都会让 `sha256` 变。流程是：

1. 改内容 + **升 `version`**（`w4-v2`），`supersedes: judge.answer-quality@w4-v1`；
2. 跑 `uv run python -m agent_framework.prompts --fix` 回填指纹；
3. 跑评测，把新版本的分数与旧版本对照——没有对照就没有 promote 依据。

只跑第 2 步不升版本，`verify()` 会报 `DuplicateVersion`，且不提供自动修复：
“这次改动算不算新版本”是人的判断，机器不该替人做。
