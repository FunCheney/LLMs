# Rubric：把「好不好」变成可复现的分

> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`（R4 规则优先、R6 校准/验收集不混用）；**当前代码事实**以 `docs/notes/w3-w4-call-chains.md` 为唯一入口。本文是 W4 时期的 **Rubric 深入解析**，数据结构与不变量仍然成立。
> **一处现状差异**：rubric 正文与四维权重已外置为内容寻址资产 `prompts/judge/answer-quality@w4-v1.md`（由 `PromptRegistry` 校验指纹），`evals/judge/rubric.py` 改为 `Rubric.from_doc()` 加载；本文按「代码里定义」描述的地方，按上述资产理解。

> 在 Agent 与大模型评估中，Rubric（评估量规）是把开放式、复杂任务转化为**可量化、可复现、可拆解**评分的核心工具。
> 大模型和 Agent 的输出往往没有唯一标准答案（写代码、深度调研、多步工具调用），精确匹配（Exact Match）直接失效，Rubric 因此成为主流评测范式。
>
> 本文前半是通用范式，后半是**本仓库的真实实现**：`evals/judge/rubric.py`、`evals/judge/llm_judge.py`、`evals/scripts/w4/judge_agreement.py`。标了「本项目」的地方都能在代码里对上；纯理论部分会说明它在本项目里落到哪一层，或者为什么**没有**落。

---

## 一、先明确一件事：Rubric 的价值不在「更严谨」

很多文档把 Rubric 的动机写成「更客观、更可解释」。这是对的，但不是关键。

真正的关键是一个可测的事实：**不打锚的 1–5 分没有方差。**

`evals/judge/rubric.py` 的模块注释记录了这件事——不给锚定描述时，模型看到「1–5 分」会做一件很自然的事：给 4 分。它既安全又体面，于是 54 条 case 里有 51 条落在 4 分，均分 4.1，方差趋近 0。这个分数无法区分「好」和「还行」，趋势图上永远是条直线。

**一个没有方差的指标等于没有指标。** 它支撑不了任何「这次改进了」的结论，而这正是评测存在的唯一理由。

由此推出本项目的两条硬约束：

1. 每个维度必须在 **1 / 3 / 5** 上写**可观察的行为描述**，不是形容词；
2. 分值只允许 **1–5 的整数**——人工标注做不到小数点后一位，允许 4.3 分等于让一致性系数无定义。

---

## 二、三种典型用法，以及本项目落在哪一层

### 2.1 LLM-as-a-Judge 的核心依据

直接让裁判模型打「1–5 分」标准必然飘忽。工程上有两种收敛手段：

| 方式 | 做法 | 优点 | 代价 |
|---|---|---|---|
| 逐条检查（Checklist / Pointwise） | 拆成多个布尔问题（「是否引用了官方来源？」「是否含语法错误？」），每满足一条加分 | 判定简单、易复算 | 只能覆盖能写成是非题的维度 |
| 锚点分级（Anchored Scoring） | 明确规定 1 / 3 / 5 分各是什么样，要求先给理由再给分 | 能评「程度」，方差可控 | 锚写不好就退化成堆 4 分 |

**本项目选锚点分级**，理由在 §三：它需要的是「这条答案值 3 分还是 4 分」这种有量纲的判断，布尔清单表达不了。

### 2.2 过程与轨迹评估（Trajectory Evaluation）

Agent 不只看结果，还要看「思考—行动—观察」链路：工具选得对不对、参数是否合法、报错后能否自我修正、操作外部系统后状态是否真的变了。

**本项目当前没有把轨迹放进 Rubric**，这是一个刻意的边界：

- 轨迹里的大部分信号是**布尔值或计数**（工具名对不对、`arguments_error` 有没有、帧序列是否匹配），这类判断用确定性断言更便宜也更稳；
- 它们已经在 W3 的 `check()` 里覆盖（8 个断言维度，见 `docs/notes/w3-w4-call-chains.md` §3.1）；
- Rubric 留给**只能靠语义判断**的部分：事实对不对、结论有没有出处、答全没答全、啰不啰嗦。

扩展路径写在 §六。

### 2.3 合成数据与模型对齐（RLHF / RLAIF）

用 Rubric 自动筛 Chosen / Rejected 构造偏好数据，或按题生成 Instance-specific Rubric 再交叉批改。

**本项目未使用**。它是训练侧能力，与当前「离线评测 + 回归门禁」的目标不重叠。列在这里是为了说明：同样叫 Rubric，训练场景要求的是**每题定制**，评测场景要求的是**跨题可比**——后者更难，因为它必须牺牲一部分针对性。

### 2.4 大模型 vs Agent 的维度差异

| 评估对象 | 常见 Rubric 维度 | 重点考察什么 |
|---|---|---|
| 通用大模型 | 指令遵循、事实准确性、逻辑连贯、安全性 | 有没有漏格式要求、有没有幻觉、会不会拒绝危险请求 |
| 多步 Agent | 任务完成度、工具调用效率、规划合理性、边界安全 | 目标是否达成、步数是否冗余、有没有越权操作 |

本项目的默认 Rubric 落在**第一行偏第二行**的位置：它评的是最终答案质量（事实 / 出处 / 覆盖 / 简洁），任务完成度由 `check()` 的断言负责，越权与安全在 W10 单独处理。

---

## 三、本项目的实现：数据结构与不变量

**评分尺的内容不在代码里。** 维度、权重、锚、prompt 文案全部在
`prompts/judge/answer-quality@w4-v1.md` 的 front-matter 里，由
`agent_framework.prompts.PromptRegistry` 加载并校验 `sha256`。
`rubric.py` 只剩装配与解析两件事。

为什么非要外置：版本号写在代码常量里时，**改内容不会改版本号**。
`RUBRIC_VERSION = "w4-v1"` 这种写法下，两周里 `w4-v1` 可以对应六种内容，
报告上的分数变化就无法归因——而所有测试都还是绿的。

| 代码对象 | 职责 | 不负责 |
|---|---|---|
| `PromptRegistry` | 扫描目录、核验指纹、解析 pin、场景隔离 | 不认识「维度」这个概念 |
| `Rubric.from_doc()` | 把 front-matter 变成 `Dimension` 元组 | 不读文件、不校验指纹（否则就有绕过 registry 的后门） |
| `Rubric.render()` | 两遍模板替换，装配 system prompt | 不含任何评分口径文案 |
| `parse_judge_payload()` | 把模型输出解析成 `JudgeResult` | 不猜分数、不做「按已有维度重归一」 |

四个类，职责单一（`evals/judge/rubric.py`）：

| 类 | 字段 | 职责 |
|---|---|---|
| `Rubric` | `name` / `version` / `dimensions` / `low=1` / `high=5` / `template` / `blocks` / `digest` / `prompt_ref` | 一组维度 + 权重 + 渲染骨架 |
| `Dimension` | `key` / `label` / `weight` / `question` / `anchors` | 一个评分维度及其 1/3/5 锚 |
| `JudgeScore` | `key` / `score` / `rationale` | 单维度得分 + 打分依据 |
| `JudgeResult` | `scores` / `judge_alias` / `rubric_version` / `parse_error` / `latency_ms` / token / `cost` | 一次评审的完整结果 |

> `digest` 是 12 位内容指纹。报告里同时写版本号与指纹：**只有版本号时，
> 同一版本号被复用的情况无从发现。**

### 3.0 文件长什么样

```yaml
---
id: judge.answer-quality
version: w4-v1
scenes: [judge]           # 闭合枚举，不能自由发挥
supersedes: ""            # 首版为空串，但键必须在
owner: evals
changelog: |
  初版。四维，权重 0.40/0.25/0.20/0.15；W48 复盘后补三条格式硬约束。
low: 1
high: 5
rationale_max_chars: 60
prompt:
  template: |             # 双花括号占位，不与 JSON 的单花括号冲突
    {{preamble}}

    评分维度和锚定描述：
    {{dimensions}}
    ...
  preamble: [...]
  footer: [...]
  format_rules: [...]
dimensions:
  - key: fact
    label: 事实准确
    weight: 0.4
    question: 答案里的事实性陈述是否成立
    anchors: {1: ..., 3: ..., 5: ...}
sha256: "3f5e279f8445"
---
```

三个刻意的选择：

- **指纹覆盖「除 `sha256` 外的全部字段 + 正文」**。排除 `sha256` 是为了避免
  自指（写进去就变）；包含正文，是因为设计说明也是资产——它解释了分数为什么该这么给。
- **模板用 `{{}}` 双花括号**。prompt 里必然出现 `{"scores": {...}}`，
  单括号占位会被自己替换掉。
- **`json_shape` 由维度列表拼出，不写在模板里**。新增维度忘改 JSON 示例 →
  模型按旧结构答 → 解析报「缺少维度」，这个 bug 每个改 rubric 的人都会踩一次。

### 3.1 构造期就拦住四种错法

这些校验都写在 `__post_init__` 里，**不等到跑完 54 条才发现**：

| 不变量 | 违反后果 | 检查位置 |
|---|---|---|
| 每个维度的 1/3/5 锚必须齐 | 缺档的分值区间会被模型一律给 4 分 | `Dimension.__post_init__` |
| 维度 `weight > 0` | 权重为 0 的维度等于没评 | `Dimension.__post_init__` |
| 所有维度权重之和 = 1.0（误差 1e-6） | `overall` 会落到 1–5 之外，报告里看着像 bug | `Rubric.__post_init__` |
| 维度 `key` 不重复 | 解析时后写的覆盖前写的，静默丢维度 | `Rubric.__post_init__` |

`key` 还有一个隐性约束：**它是数据格式的一部分**。上一周落盘的 `{"fact": 4}` 在新版本里如果 `fact` 改名了，会直接变成「未知维度」解析失败。所以 `key` 用 ASCII 稳定标识，人读的文案放在 `label` 里——`label` 随便改，不改数据。

### 3.2 为什么只在 1/3/5 写锚

写全 5 档会让 prompt 长一倍，而模型对相邻档的分辨力并没有变好。2 分和 4 分由「介于两档之间」隐含，这个信息量已经够用。

代价是**无法区分 2 分和 4 分的细微差别**——但一致性系数本来就在三档上算（名义 kappa），这个精度损失不影响门禁。

### 3.3 默认四个维度

`DEFAULT_RUBRIC`（`answer-quality@w4-v1`）覆盖「说对了 / 有出处 / 说全了 / 说清了」：

| key | 维度 | 权重 | `question`（评什么） |
|---|---|---|---|
| `fact` | 事实准确 | 0.40 | 答案里的事实性陈述是否成立，有没有可以指出的错误 |
| `grounding` | 引用支撑 | 0.25 | 关键结论能否被给定引用支撑；没有引用时是否明确标注为推断 |
| `coverage` | 覆盖度 | 0.20 | 是否回答了主问题和它的次要子问题 |
| `concision` | 简洁 | 0.15 | 是否在回答问题的前提下尽量短 |

三档锚的实际写法（以 `fact` 为例）：

| 分 | 锚定描述 |
|---|---|
| 1 | 存在明确的事实错误，会把读者引向错误做法 |
| 3 | 主体正确，但有一处细节不严谨（如把上限说成常见值） |
| 5 | 全部事实性陈述都成立，且没有含糊其辞的兜底说法 |

注意三条锚的共同点：**都能指向答案里的具体位置**。「有明确的事实错误」可以指出是哪句；「全部陈述成立」可以逐句核对。相比之下，「较好」「一般」「优秀」无法核对，模型对形容词的回答就是给 4 分。

> 权重分配（0.40 / 0.25 / 0.20 / 0.15）是设计选择，代码只强制「和为 1」，不强制这个比例。它反映的优先级是：**事实错误最贵**（会把读者引向错误做法），**简洁最便宜**（是风格项，答对了啰嗦两句不该判不及格）。要改权重，改 `prompts/` 下那个文件并**升版本号**，历史数据的 `rubric_version` 会告诉你两次分数为什么不可比。改完不升版本，`make prompts` 会报 `DuplicateVersion`。

### 3.4 渲染出来的 prompt 长什么样

`Rubric.render()` 的产物就是 `LLMJudge` 的 system message，结构固定：

```text
你是严格的答案质量评审员。按下面的维度和分值锚给答案打分。
分值范围 1–5 的整数，不许给小数。

评分维度和锚定描述：
1. 事实准确（key=fact，权重 0.4）
   评什么：答案里的事实性陈述是否成立，有没有可以指出的错误
   1 分：存在明确的事实错误，会把读者引向错误做法
   3 分：主体正确，但有一处细节不严谨（如把上限说成常见值）
   5 分：全部事实性陈述都成立，且没有含糊其辞的兜底说法
...
只输出一个 JSON 对象，不要任何解释性前后缀：
{"scores": {"fact": {"score": <整数>, "rationale": "<一句证据>"}, ...}}

rationale 必须指向答案里的具体内容（引用原文片段或指出缺失），
不要写“整体不错”这类无法核对的评语。

格式硬约束（违反会导致整条评审作废）：
1. 每个 rationale 不超过 60 字；
2. rationale 里不要出现 ASCII 双引号（"）；要引述原文片段或字段名，改用中文引号「」；
3. JSON 的引号与逗号必须是半角 ASCII，字符串内部不许换行。
```

三个刻意设计：

- **不写「请严格评分」这类空话**。真正约束模型的是锚定描述，不是语气。
- **JSON 结构由维度列表动态拼出**，不是硬编码字符串。新增维度不会忘记改 prompt。
- **要求 rationale 指向原文**。没有依据的分数不可审计——事后没人能说清「这个 3 分是怎么来的」。

末尾那三条格式硬约束是 W48 之后加的，每一条都对应一次真实事故，不是洁癖：

| 约束 | 来自哪次事故 | 代价 |
|---|---|---|
| rationale ≤ 60 字（`RATIONALE_MAX_CHARS`） | completion 平均 1451 token/条，四个维度的 JSON 不该这么长 | 省钱，同时缩短「引号忘转义」的暴露面 |
| 禁 ASCII 双引号，改用「」 | 24 条标注里 4 条（16.7%）解析失败，报错全是 `Expecting ',' delimiter`——rationale 引了 `"name"` / `"type"` 却没转义，字符串提前闭合 | 4 行 prompt，换回六分之一样本 |
| 引号逗号必须半角、串内不许换行 | 同上，中文全角逗号当分隔符是另一种常见变体 | 无 |

限长只写进 prompt，**解析侧不做截断**：一条 200 字的 rationale 是啰嗦，不是错误，静默截断会让「可审计性」这个设计目标打折。

### 3.5 解析：该失败就失败，该宽容就宽容

`parse_judge_payload()` 的策略是**明确失败，绝不猜**。按代码注释的口径是四类失败，下表按可观测现象拆成六行：

| 情况 | 处理 |
|---|---|
| 不是 JSON 对象 | 抛 `RubricParseError` |
| 缺 `scores` 对象 | 抛错 |
| 缺某个维度 | 抛错（`missing` 列出缺哪些） |
| 出现 rubric 未定义的维度 | 抛错（通常意味着 prompt 与解析器版本错位） |
| 分数是小数 | 抛错（小数无法与人工标注对齐） |
| 分数超出 1–5 | 抛错 |

同时容忍三种真实世界里的「不听话」，因为为此丢掉整批评测不值得：

1. **被三反引号围栏（json 标记）包住** → 先剥壳再解析；
2. **JSON 前后有一句「好的，评分如下：」** → 退一步取第一个 `{` 到最后一个 `}`。**不扩大到「正则捞数字」**，那太容易捞错；
3. **压缩写法 `{"scores": {"fact": 4}}`** → 接受纯数字，`rationale` 记为空串。结构差异不影响分数解释。

**报错必须指到位置。** `json.JSONDecodeError` 带 `pos`，而早期实现只把原文截到 120 字符——W48 的四条失败都报「char 390 附近」，截断后等于什么都没说，只能靠猜。现在报错形如：

```text
输出不是合法 JSON：Expecting ',' delimiter: line 1 column 391 (char 390)；
出错位置 char 390（±40 窗口）：'...答案引了 "name" 但…'
```

±40 字符窗口足够区分三种病因：漏转义的引号、当分隔符用的全角逗号、被 `max_tokens` 截断的半个字符串。

### 3.6 `overall`：缺维度就是 `None`，不做重归一

`JudgeResult.overall(rubric)` 按权重求加权均值，`round(..., 4)`。关键在缺维度时的行为：

```python
for item in rubric.dimensions:
    value = self.score_of(item.key)
    if value is None:
        return None          # 不是"按已有维度重归一"
    total += value * item.weight
```

重归一看似更宽容，实际会让「只答了一个维度」的评审拿到 5 分，然后这条 case 在趋势图上变成一个好看的点。**宁可缺一个数据点，不要一个假的高分。**

同理，`parse_error` 非空时 `scores` 为空、`overall` 为 `None`——**绝不补一个中间分**。「评不了」和「评了 3 分」在报告里是两件事：前者说明 judge 链路坏了（该修管道），后者说明答案一般（该改 prompt）。混同会让 judge 的故障伪装成质量下降。

---

## 四、两种 Judge 实现，和一条不能破的纪律

### 4.1 `LLMJudge`：走 gateway，alias 从路由表读

```python
self._alias = alias or gateway.catalog.routes["strong"].primary
```

不写死模型名（如 `claude-sonnet-4-6`）。写死的后果不是「跑不起来」，而是换模型后评分数值整体漂移，而报告上只写着「质量下降」——你会去查答案生成，而问题在裁判。

三个细节：

| 细节 | 值 | 原因 |
|---|---|---|
| `temperature` | 恒 `0` | 同一答案重复评审要得同一个分，否则一致性校验没法做。但**不承诺确定性**——上游浮点非确定性仍在，所以门禁看「系数是否达标」而不是「两次分是否相同」 |
| `task` | `"research"` | 走路由表的任务分类，与业务调用同一套 |
| 失败处理 | 解析失败**先补救一次**（`_MAX_ATTEMPTS = 2`），仍失败才 `parse_error` + `warning` | 不抛断整批。54 条里有一条没按 JSON 答，不该毁掉整晚的评测——但它也**不能变成 3 分** |
| 网关异常 | 不重试 | 重试/降级是 gateway 的职责，judge 再包一层只会把「上游 503」变成「judge 打了两次 503」 |

**补救调用的写法**（`_REPAIR_PROMPT`）：把模型自己的坏输出作为 `assistant` 消息回灌，再追加一条 user 指令「无法解析为 JSON：{错误}；请改写成一个合法 JSON 对象，分数保持不变，不要加任何解释」。

两个刻意的限制：

- **不重述评分标准**。重述会让模型把 rationale 全部重写一遍，等于花第二次全价买同一句话，还可能顺手把分数改了——那样的「补救」是在污染数据，不是在修格式。
- **只补一次**。第二次仍拿不到合法 JSON，说明这条 case（长答案、满篇代码标识符）对这个模型就是过不去，再问一遍是线性烧钱换同样的 `None`。

补救那次的 token 与成本**照样累加**（`prompt_tokens` / `completion_tokens` / `cost` 是两次之和）。失败条目如果不记花费，就会变成「judge 越不稳定、报告越省钱」。

**防自偏好**：`strong` tier 与被评的 `cheap` tier 默认不同源；`JudgeResult.judge_alias` 落进每份报告，让读者能自己判断「这次是不是同一个模型给自己打分」。

**成本单列**：`JudgeResult` 带 `latency_ms` / `prompt_tokens` / `completion_tokens` / `cost` / `currency`，`summarize_tokens()` 汇总。W11 的成本看板要能回答「judge 吃掉了多少预算」。

### 4.2 `HeuristicJudge`：规则基线，而且不允许伪装

离线档没有 key，但一致性校验的代码路径不能一次都跑不到。所以有一个**明确的降级实现**：

| 维度 | 怎么算 | 说明 |
|---|---|---|
| `fact` | 问题关键词覆盖率 → 三档 | **代理指标，不是事实判定**，rationale 里明写 |
| `grounding` | 引用 target 的词覆盖率；无引用时固定 3 | 「无引用可核，取中位」 |
| `coverage` | 问题关键词覆盖率 | 同一信号，不同用途 |
| `concision` | 答案长度：>1200 字 → 1；>500 → 3；否则 5 | 长度是唯一可数的「啰嗦度」 |

覆盖率到档位的映射是 `_band()`：`>= 0.6 → 5`，`>= 0.3 → 3`，否则 `1`。**只落三档，不造 2/4 分**——锚只有三档。

它的 `name` 是 `heuristic-keyword`，报告里的 `judge_alias` 就写这个。**不允许规则基线冒充 LLM judge**，否则读者会把关键词匹配的分数当成模型评审的结论。

### 4.3 `build_judge()`：在线档缺 gateway 直接报错

```python
if not live:
    return HeuristicJudge(rubric)
if gateway is None:
    raise ValueError("在线档必须有 gateway（judge 走 gateway，不准裸 HTTP）")
return LLMJudge(gateway, rubric, alias=alias)
```

**不静默退化成 heuristic**。静默退化会让 `make eval --live` 打出一份「有 judge_score」的报告，而那个分数来自关键词匹配——比报错危险得多。

---

## 五、Rubric 在评测主链路里的位置

```mermaid
flowchart TD
    A["run_eval.py --judge"] --> B{"--live ?"}
    B -->|否| C["build_judge(live=False)<br/>→ HeuristicJudge"]
    B -->|是| D["build_judge(live=True, gateway)<br/>→ LLMJudge(alias=strong.primary)"]
    C --> E["逐条 _judge(case, answer, judge)"]
    D --> E
    E --> F["JudgeCase(id, question, answer,<br/>references=引用正文或 target, tags)"]
    F --> G["judge.score()<br/>system=rubric.render()<br/>user=问题+答案+允许引用"]
    G --> H["parse_judge_payload()"]
    H -->|成功| I["JudgeResult(scores, judge_alias,<br/>rubric_version, cost...)"]
    H -->|失败| J["JudgeResult(parse_error=...)<br/>overall → None"]
    I --> K["mean_overall(judged, DEFAULT_RUBRIC)"]
    J --> K
    K --> L["metrics.judge_score / judge_samples"]
    L --> M["snapshot.judge：alias、samples、score、<br/>rubric = answer-quality@w4-v1"]
```

三个容易忽略的点：

1. **`JudgeCase` 刻意不带 `expect`**。把断言里的关键词给 judge 看，等于让它照着考官答案打分——一致性会很好看而毫无意义。
2. **两个入口传给 `references` 的东西不一样，这是个真实的差异，不是笔误**：
   - `run_eval._judge()` 传的是 `_contexts(case)`，即**引用正文**（`kind=repo` 读文件并截断到 6000 字符，`kind=url` 丢弃）——因为 `grounding` 要判「结论能不能在这些来源里找到」，不给正文就没法判；
   - `judge_agreement.case_from_payload()` 传的是 `target` 字符串（URL / 路径）——标注文件里只有答案和人工分，没有正文。

   后果是：同一个 rubric 在两条链路上的 `grounding` 严格程度不同。看一致性报告里的 `grounding` 偏低时，先确认它走的是哪条入口，再判断是锚的问题还是输入的问题。
3. **`judge_samples` 必须落盘**。均分只对「评成了」的样本求均值，不写样本数就无法判断这个均分覆盖了多少条——3 条均分 4.2 和 54 条均分 4.2 是两回事。

---

## 六、Rubric 好不好，由一致性判定，不由感觉判定

这是本项目最反直觉的一条：**Rubric 的产出不是分数，是一致性系数。**

`judge_agreement.py` 拿 24 条人工标注（`evals/judge/annotations_v1.jsonl`）与 judge 的打分对照，算四个数：

| 指标 | 含义 | 用途 |
|---|---|---|
| 二次加权 kappa | 有序，差 1 分轻罚 | 看整体吻合度 |
| **三档名义 kappa** | 低/中/高三分档 | **门禁用这个**（比加权更严，不被「相邻档宽容」救回来） |
| Spearman | 只看排序 | 判断「排序对不对」 |
| MAE | 平均差几分 | 看系统性偏移方向 |

默认阈值 `DEFAULT_MIN_KAPPA = 0.40`；标注少于 20 条直接 `exit 2`——样本不足的 kappa 会给出一个误导性的数字，拦住比给数字更负责。

### 6.1 规则基线的地板：0.343 / 0.200

离线档跑的是 `HeuristicJudge`，24 条标注的实测结果：

| 指标 | 值 |
|---|---|
| 二次加权 kappa | 0.343 |
| 三档名义 kappa | 0.200 |
| Spearman | 0.437 |
| MAE | 1.167 |

**结论是负面的，这恰恰是它的价值**：

1. 名义 kappa 0.20 ≈ 略好于随机。规则基线**从不给出 1–2 分**——「事实错误」在词面上往往比正确答案更「像」一个答案（`MCP 是一种模型压缩方法` 里 MCP 这个词出现得好好的）。**关键词匹配判不了事实，这是结构性的，不是调参能救的。**
2. 第一版用中文二元切片，二次加权 kappa 只有 **0.075**（纯随机）。改成「去停用字后的单字集合」才到 **0.34 左右**——改写后的答案几乎不会复用问题里连续两个字，二元覆盖率恒低，分数退化成「答案长度分」。这条弯路记在代码注释里，避免下次再走。
3. 所以：**任何 LLM judge 的二次加权 kappa 必须显著高于 0.34、名义 kappa 高于 0.20，否则不如直接用规则。** 这条地板现在有了具体数字，门禁判定不再靠感觉。

### 6.2 不达标时的处置顺序（不是调温度）

报告里写死了三步，顺序不能换：

1. **看分布** → judge 挤在单一分值，说明锚定描述没有区分度 → **改锚**；
2. **看逐条** → 差异集中在某一维度，说明该维度问得不清楚 → **改 `question`**；
3. **看标注** → 两条人工分本身互相矛盾 → **先复核标注，别改 Rubric**。

**为什么不是调温度**：温度只会让分数更随机，不会让它更对。

---

## 七、失败模式对照表

| 现象 | 根因 | 本项目的处理 |
|---|---|---|
| 分数全堆在 4 分，趋势图一条直线 | 没有锚，或锚是形容词 | 构造期强制 1/3/5 锚；锚必须可观察 |
| `overall` 落到 1–5 之外 | 权重和 ≠ 1 | `Rubric.__post_init__` 抛错 |
| 报告说「质量下降」，但答案没变 | judge 换模型 / 换 alias | alias 从 `routes["strong"].primary` 读，不写死；`judge_alias` 落盘 |
| judge 崩了，被当成「答案一般」 | 解析失败补了中间分 | `parse_error` + `overall=None`，**绝不补分** |
| judge 给自己家模型的答案打分偏高 | self-preference bias | strong / cheap 不同源；`judge_alias` 可查 |
| kappa 低，团队去调温度 | 归因方向错 | 报告写死「改锚 → 改 question → 复核标注」 |
| 一条 case 没按 JSON 答，整批失败 | 解析抛异常穿透批处理 | 降级为 `parse_error` + warning，其余照跑；先补救一次再放弃 |
| 16.7% 的样本静默消失，报告只写「通过」 | 系数只在评成了的样本上算 | 解析失败率 ≤ 10% 才许通过（`MAX_PARSE_FAILURE_RATE`），并落进报告 |
| 用 18 条标注算出 kappa 0.62 | 样本不足，系数不可信 | `MIN_ANNOTATIONS = 20`，不足 `exit 2`；**校验的是可用条数**，不是文件行数 |
| judge 成本恒被低估 | 只累加解析成功的 token | `summarize_tokens` 按全部送审条数累加，失败分支也补 `cost` |

---

## 八、动手验证

```bash
# 0. prompt 资产体检（指纹 / 版本唯一 / 场景枚举）。改过 prompt 先跑这条
make prompts

# 1. 离线档跑一遍（含规则基线 judge）
make run-eval-judge

# 2. 看 rubric 与 judge 是否进了快照
jq '.judge' evals/history/$(date +%G-W%V)-eval.json

# 3. 一致性校验（规则基线，零成本）
make judge-agreement

# 4. 在线档真 LLM judge（需要 .env.local 的 key）
uv run python evals/scripts/w4/judge_agreement.py --live
```

对应的测试（`packages/agent_framework/tests/w4/test_judge.py`）覆盖了本文的每条约束：

| 测试 | 验证什么 |
|---|---|
| `test_rubric_requires_anchors_on_1_3_5` | 缺锚在构造期就报错 |
| `test_rubric_weights_must_sum_to_one` | 权重和不为 1 报错 |
| `test_render_contains_every_anchor_and_the_json_shape` | 渲染不漏锚、JSON 结构正确 |
| `test_parse_ok` / `test_parse_accepts_fenced_and_prefixed_output` | 正常解析 + 两种宽容 |
| `test_parse_rejects_missing_dimension` / `test_parse_rejects_unknown_dimension` | 维度不匹配明确失败 |
| `test_parse_rejects_decimal_and_out_of_range` | 小数与越界拒绝 |
| `test_unavailable_result_has_no_overall` / `test_missing_dimension_makes_overall_none` | 不可用即 `None`，不重归一 |
| `test_llm_judge_uses_strong_route_and_temperature_zero` | alias 来源 + 温度 0 |
| `test_llm_judge_degrades_after_one_retry` | 两次都不合法才放弃；两次 token 都记账 |
| `test_llm_judge_retry_repairs_format_without_regrading` | 补救轮只改格式，回灌的是模型自己的输出，system prompt 不重复 |
| `test_llm_judge_does_not_retry_gateway_errors` | 网关异常不重试（那是网关的职责） |
| `test_parse_error_points_at_the_offending_position` | 报错带 `pos` ±40 窗口 |
| `test_render_states_the_three_format_constraints` | 限长 + 禁 ASCII 引号写进了 prompt |
| `test_gate_*`（4 条） | 三道闸门：kappa、可用样本数、解析失败率 |
| `test_heuristic_judge_never_claims_to_be_a_llm` | 规则基线不冒充 |
| `test_build_judge_live_requires_gateway` | 在线档缺 gateway 报错 |
| `test_default_rubric_comes_from_a_versioned_file` | 版本号与指纹来自文件，不是代码常量 |
| `test_rendered_prompt_has_no_unfilled_placeholders` | 模板变量全部替换，不漏 `{{x}}` |
| `test_render_reports_undefined_variables_instead_of_half_rendering` | 变量名写错直接报错，不半渲染 |
| `test_load_rubric_honours_prompt_pins` / `..._correct_pin_matches_default` | `PROMPT_PINS` 生效；指错必炸 |

---

## 九、已知缺口

诚实列出来，避免下一版重复踩：

1. **LLM judge 的一致性系数还没测过**（需要 key）。目前 0.343 / 0.200 是规则基线的地板，不是 LLM judge 的成绩。
2. **24 条标注的 `labeler` 是 `impl-draft`**，即实现者自标。自评自标的 kappa 只能证明「流程通」，不能证明「judge 准」——这一条必须由项目负责人逐条复核后改成 `human`。
3. **`JudgeResult.as_dict()` 的 `overall` 恒为 `None`**（源码注释写着「由调用方带 rubric 填充」），当前没有调用方填它。落盘用的是聚合后的 `metrics.judge_score`，单条 `overall` 只存在于内存中的 `mean_overall()` 计算里。
4. **Rubric 只评最终答案，不评轨迹**。过程指标（工具选型、参数合法性、死循环、状态变更）走 W3 的确定性断言，语义层的轨迹评分要等 W8/W9 的 `FailureCategory` 与 `Signals` 扩展。
5. **维度权重没有数据支撑**。0.40 / 0.25 / 0.20 / 0.15 是设计判断，不是拟合结果。等在线档有足够样本后，可以用「哪个维度的分数与实际返工率最相关」来倒推权重——现在没有这个数据。
6. **prompt 资产的 release 台账与 promote 流程还没做**。现在能做到「内容变版本必变」「pin 可秒级回滚」「场景隔离」，但没有 `prompts/releases/*.yaml` 那层清单，也没有「必须带 baseline 对照和 evidence 四键才能 promote」的闸门。当前只有一份 prompt，等出现第二份、或同一 id 出现第二个版本时，这一层才是必需的。
7. **`growth_agent` 的三段模板仍拼在代码里**。`prompt_versions()` 里它们以 `module:` 前缀出现，指纹覆盖 prompt + 周围逻辑，回答不了「这次只改了 prompt 吗」。外置它们是同一套流程，缺的是场景与 golden tag 的映射。

---

**相关**：RAGAS 三指标的实现与离线实测见 `02_ragas.md`（口径规格是 `../metric-spec-ragas-03.md`）；门禁阈值依据见 `../../adr/adr-w4-gate-threshold-04.md`；四层归因见 `../root-cause-playbook-05.md`；调用链路见 `../../notes/w3-w4-call-chains.md`。
