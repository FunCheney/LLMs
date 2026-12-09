# RAGAS 三指标：给「答得对不对」补一个可复算的分

> **层级与现状**（路径均为仓库根相对）：上位约束 `desgin/Observability & Eval.md`；**当前代码事实**以 `docs/notes/w3-w4-call-chains.md` 为唯一入口。本文是 W4 时期的 **RAGAS 深入解析**（实现、实测数字、失败模式），与 `docs/w4/metric-spec-ragas-03.md` 的速查口径互补；离线档三个数字是夹具指纹、不能用于判断质量，这一结论至今有效。

> Rubric（`01_rubric.md`）回答「这条答案值几分」，但它的分数来自模型判断，**不可复算**：
> 换一次模型、换一个温度，同一个答案可能得 4 分也可能得 3 分。所以它必须靠人工标注算 kappa 来背书。
>
> RAGAS 三指标补的是另一半：**同样的输入，任何人跑都得到同一个数**。代价是它只能回答三个很窄的问题——
> 有没有编（`faithfulness`）、有没有答偏（`answer_relevancy`）、给的料有没有灌水（`context_precision`）。
>
> 本文前半讲这三个指标的口径与取舍，后半是**本仓库的真实实现**：`evals/judge/ragas_metrics.py`、
> `evals/judge/text.py`、`evals/metrics.py`、`evals/scripts/w3/run_eval.py`。标了「本项目」的地方都能在代码里对上，
> 实测数字全部来自 `evals/history/2026-W53-eval.json`，可以自己复算。

---

## 一、为什么不用 `ragas` 这个库

`ragas` 是这三个指标的原版实现，按理应该直接用。本项目没有用，理由写在 `ragas_metrics.py` 的模块注释里，共三条：

| 理由 | 具体后果 |
|---|---|
| 依赖重 | `datasets` + `pyarrow` 一串，安装体积上百 MB |
| 黑箱 | prompt 与模型调用被包在库内部，看不到它到底问了模型什么 |
| 口径随版本漂移 | 指标定义埋在版本号里，升级一次历史数字就不再可比 |

对**还没接检索**的三个指标来说，这个代价换来的是一层看不懂的抽象；而这一层最需要的恰恰是「口径能被复核」。

所以本项目的做法是：**只实现定义，接口留好，等真需要时再换库**。`ClaimSupport` 协议就是为这件事准备的——
判定实现是 `LexicalSupport`（词面）还是 `LLMSupport`（模型），对调用方完全透明（见 §3.5）。

> 这条也符合仓库纪律「只写被用到的」：三个指标里 `context_recall` 至今没实现，因为它需要 golden 里没有的
> `key_facts` 字段（见 §十一）。

---

## 二、三个指标各自在防什么

| 指标 | 公式 | 一句话 | 它在防什么 |
|---|---|---|---|
| `faithfulness` | 被支撑的陈述数 / 陈述总数 | 答案里的话，有多少能在这堆资料里找到 | **编造（幻觉）** |
| `answer_relevancy` | 问题实词被答案覆盖的比例 | 答案有没有落在问题关心的内容上 | **答非所问** |
| `context_precision` | 相关 context 条数 / context 总数 | 给的资料里有多少是真相关的 | **检索噪声**（W5 接检索后才有意义） |

三者**互相正交**，必须一起看：

- `faithfulness` 高 + `context_precision` 低 → 没编，但召回的料不对 → **问题在检索层，不在提示词**；
- 两者都高但 `answer_relevancy` 低 → 说的都是真话，但没回答问题 → **问题在指令，不在事实**；
- `faithfulness` 低而 `answer_relevancy` 高 → 答得很切题但内容是编的 → **最危险的一种**。

### 2.1 与原版 RAGAS 的三处偏离

| 指标 | 原版做法 | 本项目做法 | 为什么 |
|---|---|---|---|
| `faithfulness` | 先用 LLM 抽取「原子陈述」，再逐条判蕴含 | 按标点切句，再判支撑 | 抽陈述要多一次调用，且抽错会让分母整体失真 |
| `answer_relevancy` | 用答案**反生成问题**，再算与原问题的相似度 | 算问题实词被答案覆盖的比例 | 方向一致（答案是否落在问题关心的内容上），成本为 0，可复算 |
| `context_precision` | 需要「哪个 chunk 真被用到了」的标注 | 问题实词覆盖 ≥50% 即算相关 | 没有重排、没有检索时，只能做噪声度量 |

三处偏离的方向是一致的：**用可复算的代理，换掉不可复算的判定**。代价写进 §十一，不藏。

### 2.2 没实现的第四个指标

`context_recall` 没做。它要「标准答案里包含哪些事实、这些事实有多少出现在 context 里」，
即 golden 每条 case 需要一个 `key_facts` 数组。现在 golden 只有 `expect` 断言（文本包含、finish_reason），
没有事实清单——硬算是把断言关键词当事实，那算出来的不是 recall，是「断言词有没有被引用」。
补它要先改 golden schema，属 W5 的事。

---

## 三、实现：一个协议、三个函数、一套共享词元

```mermaid
flowchart LR
    A["run_eval._ragas(case, answer)"] --> B["_contexts(case)<br/>references → 正文"]
    B -->|"空"| C["直接返回 None<br/>不进 ragas_samples"]
    B --> D["score_case(question, answer, references)"]
    D --> E["faithfulness(answer, contexts)<br/>→ (值, 陈述数)"]
    D --> F["answer_relevancy(answer, question)"]
    D --> G["context_precision(question, contexts)"]
    E --> H["RagasScores(faithfulness, relevancy,<br/>precision, method, claims, contexts)"]
    F --> H
    G --> H
    H --> I["aggregate(): 逐字段取均值<br/>跳过 None"]
    I --> J["snapshot.ragas：samples + 三个均值"]
```

### 3.1 词元只有一份（`evals/judge/text.py`）

`llm_judge.HeuristicJudge` 和 `ragas_metrics` 共用同一套词元。抽出来的理由不是「代码复用」，而是：

> 两份实现漂移的后果不是报错，而是**两个指标对同一段文本给出不一致的判断**，而报告上两者并排显示，
> 读者会以为「faithfulness 和覆盖度矛盾」。

切分规则两条：

```python
content_tokens(text) = {ASCII 词（长度 ≥2）} ∪ {去停用字后的 CJK 单字}
```

- **Latin 按空格切**，长度 <2 的丢掉（`a` / `is` 这类没有区分度）；
- **CJK 按单字切，并且去停用字**（`STOP_CHARS` 收着「的了吗呢」这类高频虚词）。

为什么中文必须按字切而不是按「2 字以上的连续串」：`"幂等键需要在重试之间保持不变"` 会整个变成一个 token，
它与任何改写过的话都不相等，覆盖率恒为 0，指标退化成「是否原句照抄」。

为什么必须去停用字：不去的话，「任何一个通顺的中文句子」都能命中一大半问题词，覆盖率几乎恒在 0.8 以上，
指标失去区分度（实测过）。

### 3.2 `split_claims`：切句与 8 字门槛

```python
_SENTENCE = re.compile(r"[^。！？；\n]+[。！？；]?")
_MIN_CLAIM_CHARS = 8
```

两个细节都是踩过坑的：

1. **英文句点不算分隔符**。否则 `"退避系数取 0.5 是常见做法。"` 会被切成 `"退避系数取 0"` 和 `"5 是常见做法"`，
   两条垃圾陈述进分母。单测 `test_split_claims_keeps_decimal_numbers_together` 锁住这条。
2. **长度 <8 字的片段丢弃**。`"是的。"`、`"如下："` 不构成可核对的陈述，留着只会稀释指标——
   一句正确答案后面跟一句「以上就是全部内容。」，分母就凭空多一条。
   单测 `test_split_claims_drops_short_fragments`。

`split_claims("")` 返回 `[]` 而不是 `[""]`。这个细节决定了空答案走「分母为 0」而不是「一条空陈述」分支。

### 3.3 `LexicalSupport`：为什么是二元组，为什么阈值 0.6

```python
def supported(claim, contexts) -> bool:
    return bigram_coverage(claim, "\n".join(contexts)) >= 0.6
```

`bigram_coverage` 算的是：claim 的**连续二字**有多大比例出现在 context 里。

**这里有一个实测过的教训，是本文最重要的一条工程细节**：

> 第一版用单字口径（跟 `overlap_ratio` 一样）。结果一次 `make run-eval` 把 9 条样本的 `faithfulness` 全顶成了 **1.0**。
> 原因是：context 一旦变长（`docs/architecture.md` 截断后仍有 6000 字符），**任何中文句子都能凑够单字重合**。
> 指标看起来完美，实际什么都没测。

换成二元组后，对「是否原文支撑」精确得多。代价是**改写过的正确结论会被判无支撑**：

```
claim:   "幂等键需要在重试之间保持不变。"
context: "客户端每次请求带一个幂等键，重试时必须复用同一个幂等键。"
→ 覆盖率 0.0，判无支撑（单测 test_lexical_support_misses_paraphrase）
```

所以 `method=lexical` 的数字是**下界，不是估计**。它只能横向比（同一批 case 之间谁高谁低），
不能对外宣称「faithfulness 0.72」这种绝对结论。

阈值 0.6 的取向：调高 → 漏判增加（正确结论被判无支撑）；调低 → 误判增加（无关文本命中）。
0.6 是「claim 的多数二字序列要能在原文里连上」的直译。

### 3.4 `LLMSupport`：逐条判定，判不了就显式失败

```python
class LLMSupport:
    gateway: LLMGateway
    alias: str | None = None          # None 时取 routes["strong"].primary

    async def supported(self, claim, contexts) -> bool:
        ...  # 一问一答：SUPPORTED / UNSUPPORTED
```

四个设计点：

| 点 | 做法 | 原因 |
|---|---|---|
| 走哪个模型 | `gateway.catalog.routes["strong"].primary` | 不写死模型名；换模型时自动跟着走 |
| 是否批量 | **一次调用判一条 claim** | 批量会让「某一条判错」污染整批；这里最需要逐条可审计 |
| `temperature` | `0` | 同一 claim 重复判要判出同一个结果 |
| 失败处理 | `raise RuntimeError` | **判不了不能当「不支撑」**——上游抖一下，faithfulness 就会掉一截，看起来像模型开始编了 |

最后一条是整个文件里最反直觉的：失败要**向上抛**，由 `faithfulness()` 捕获后把整条置 `None`。
「部分失败产出半截数字」比「没有数字」危险得多（见 §四）。

### 3.5 context 从哪来：`_contexts` 与两处丢弃

`run_eval._ragas()` 不会把 `references` 直接喂给指标，先过一层 `_contexts()`：

```python
for item in case.references:
    text = _reference_text(item)      # 解析成正文
    if text:
        contexts.append(text)
```

`_reference_text()` 的规则与两处刻意的丢弃：

| 情况 | 处理 | 原因 |
|---|---|---|
| `text` 字段有正文 | 直接返回 | golden 可以内联一段摘录 |
| `kind == "repo"` | 读文件，**截断到 6000 字符** | 整篇进词面判定会把 faithfulness 顶满（context 越大越容易命中） |
| `kind == "url"` | **返回 None，直接丢弃** | 离线档不联网；拿 URL 字符串冒充 context 会让 faithfulness **恒为 0**，而读者会以为「模型在编造」 |

最后一行在注释里写得很直白：`"https://modelcontextprotocol.io/specification"` 的实词是
`https` / `modelcontextprotocol` / `io` / `specification`，任何中文答案都不会命中。
**用错的 context 比没有 context 更糟**，因为它会产出一个看起来正常的 0 分。

---

## 四、`None` 不是 `0.0`：一张边界表

这是本文件最容易被「顺手优化」改坏的一条，所以单独成节。

| 输入 | 返回 | 为什么不是 0 |
|---|---|---|
| 无 context（或全是空白串） | `(None, 0)` | 算不了。记 0 会让均值随「数据集里有多少条带引用」漂移 |
| 有 context 但切不出陈述（空答案 / 全是短句） | `(None, 0)` | 分母为 0，指标无定义 |
| 判定过程抛 `RuntimeError` | `(None, 实际陈述数)` | 0.5 会看起来像「一半有支撑」，实际是判了一半就断了 |
| 陈述全部无支撑 | `(0.0, n)` | **这是真的 0**，要进均值 |
| 问题或答案为空 / 问题无实词 | `answer_relevancy = None` | 没有可比的东西 |
| 没有 context | `context_precision = None` | 分母为 0 |
| 答案空**且**无 references | `score_case` 返回 `None` | 这条 case 根本没进 RAG 场景，不该出现在样本里 |

代码里对应的三段：

```python
if not contexts or not any(item.strip() for item in contexts):
    return None, 0
if not claims:
    return None, 0
except RuntimeError:
    return None, len(claims)
```

**把「算不了」当 0 的后果是可预测的**：均值下降 → 读者看到「faithfulness 掉了」→ 去改 prompt →
而真正的问题是数据集缺引用。指标的价值不在于数字好看，而在于**数字变化能被正确归因**。

`RagasScores` 的字段注释把这件事写成了两级：`None` 不进均值，`0.0` 进均值。

---

## 五、入口到落盘：三道过滤，一道聚合

一条 case 的 RAGAS 要过三道关才会进 `ragas_samples`：

```mermaid
flowchart TD
    A["_ragas(case, answer)"] --> B{"_contexts() 为空？"}
    B -->|是| Z1["返回 None<br/>（url-only 的 case 在这里被筛掉）"]
    B -->|否| C["score_case()"]
    C --> D{"返回 None？<br/>（答案空且无引用）"}
    D -->|是| Z2["返回 None"]
    D -->|否| E{"has_any 为假？<br/>（三项全 None）"}
    E -->|是| Z3["返回 None"]
    E -->|否| F["EvalResult.ragas = scores"]
    F --> G["aggregate(): 只收 has_any 为真的行"]
    G --> H["_mean_of() 逐字段求均值<br/>跳过 None，全 None 返回 None"]
    H --> I["TaskMetrics.faithfulness /<br/>answer_relevancy / context_precision<br/>ragas_samples"]
```

`aggregate()` 里的关键两行：

```python
if item.ragas is not None and item.ragas.has_any:
    ragas_rows.append(item.ragas)
...
metrics.ragas_samples = len(ragas_rows)
metrics.faithfulness = _mean_of(ragas_rows, "faithfulness")
```

两个必须理解的后果：

1. **`ragas_samples` 不是「有 references 的条数」**，而是「至少算出一项的条数」。离线档 54 条里 11 条带
   references，其中 2 条是 url-only → 9 条进样本。差的这 2 条不是丢了，是被 §3.5 的规则筛掉的。
2. **三个指标的分母可能不同**。`_mean_of` 是按字段跳 None 的，所以理论上
   `faithfulness` 的样本数可以小于 `ragas_samples`。报告里三个指标共用 `ragas_samples` 这一列，
   是个近似——离线档三者恰好都是 9 条，所以看不出差别。

---

## 六、离线档实测：`0.0` / `0.0543` / `1.0` 分别意味着什么

`evals/history/2026-W53-eval.json` 的 `ragas` 块：

```json
{"samples": 9, "faithfulness": 0.0, "answer_relevancy": 0.0543, "context_precision": 1.0}
```

W50/W51/W52/W53 四期完全一致。三个数字看着一个比一个奇怪，逐个拆开都是可解释的。
下面每个数字都按 §3 的规则在本地重算过，与快照**逐位一致**（复核命令见 §十）。

### 6.1 `faithfulness = 0.0`：夹具答案是固定的一句话

离线档的「模型回答」来自夹具回放，`qwen/text_basic/response.json` 里写死的是：

> `MCP 协议最新进展：新增了工具注解与异步任务支持。`

而 9 条 case 的 context 是 `docs/architecture.md`、`docs/w3/metric-spec-02.md`、
`docs/adr/adr-w2-session-boundary-01.md` ——没有一份在讲「MCP 最新进展」。以 gold-r01 为例复算：

```text
bigram_coverage("MCP 协议最新进展：新增了工具注解与异步任务支持。", architecture.md[:6000])
= 0.2273  <  0.6   →  判无支撑  →  0.0
```

9 条全部落在 0.0（每条都只有 1 条陈述，且都没过 0.6）。

所以这个 0.0 **不是「模型在编」，而是「夹具答案与 golden 的引用本来就不是一对」**。
离线档的 `quality` 块因此固定写 `status: pending-online`（见 `../../notes/w3-w4-call-chains.md` §1）。

### 6.2 `answer_relevancy = 0.0543`：所有 case 共用同一句答案

这条更微妙，得逐条看。9 条样本的实际值：

| case | 问题在问什么 | `answer_relevancy` |
|---|---|---|
| gold-r01 | 调研 MCP 协议采纳情况 | 0.1765 |
| gold-r02 | 对比三家流式协议差异 | 0.2000 |
| gold-r03 | 梳理网关重试语义 | **0.0** |
| gold-r04 | session 存储与编排职责边界 | **0.0** |
| gold-r05 | 汇总主流评测方法 | **0.0** |
| gold-r06 | 第三方 trace 的成本与隐私 | 0.0476 |
| gold-r07 | LLM 成本优化清单 | **0.0** |
| gold-r10 | SSE 移动网络断线重连 | **0.0** |
| gold-d07 | 评测报告摘要 | 0.0645 |

均值 = 0.0543。**9 条里有 5 条恰好是 0.0**，因为夹具的答案是固定的一句话：

> `MCP 协议最新进展：新增了工具注解与异步任务支持。`

四个 provider 的 `text_basic/response.json` 里这句话**一字不差**。夹具是**按 provider + 场景**回放的，
不按 case——所以「问题问的是 SSE 重连，答案是 MCP 进展」，问题实词一个都不出现，覆盖率就是 0。

两条只有 0.18/0.20 的，是因为问题里恰好含「MCP」「协议」这两个词。

> 有个反差值得注意：唯一「切题」的是 gold-c01（问题就是「MCP 是什么？」，覆盖率 0.78），
> 而它**恰好因为 references 是 url-only 被排除在样本外**（§3.5）。所以这个 0.0543 里连那条正常样本都没有。

结论：这个数字测的是**「这批问题里有多少条恰好与夹具答案同题」**，与答案质量无关。

### 6.3 `context_precision = 1.0`：这个 1.0 是分母退化的产物

9 条 case 每条只有 1 个 context（`gold-r01` 是 url+repo，url 被丢弃后也剩 1 个），
判定规则是 `overlap_ratio(问题, context) >= 0.5`。实测的 9 个覆盖率：

| case | context | overlap(问题, 正文) | ≥0.5 ? |
|---|---|---|---|
| gold-r01 | `docs/architecture.md` | 0.706 | ✓ |
| gold-r02 | `docs/architecture.md` | 0.933 | ✓ |
| gold-r03 | `docs/architecture.md` | 0.632 | ✓ |
| gold-r04 | `docs/adr/adr-w2-session-boundary-01.md` | 0.944 | ✓ |
| gold-r05 | `docs/w3/metric-spec-02.md` | 0.733 | ✓ |
| gold-r06 | `docs/architecture.md` | 0.571 | ✓ |
| gold-r07 | `docs/architecture.md` | **0.529** | ✓ |
| gold-r10 | `docs/architecture.md` | 0.684 | ✓ |
| gold-d07 | `docs/w3/metric-spec-02.md` | 0.903 | ✓ |

两条结论：

1. **分母恒为 1**，所以这个指标在离线下只能取 0 或 1，没有中间值；
2. **阈值 0.5 太松**。最低的 gold-r07 是 0.529，只比阈值高 0.029。原因是 `overlap_ratio` 用的是**单字**口径，
   而 6000 字符的长文档几乎必然覆盖问题的单字集合。「相关」在这里实际测的是
   **「这份文档够不够长」**，不是「这份文档切不切题」。

所以 **`context_precision = 1.0` 不能说「引用精准」**，只能说「9 条都没触发阈值」。
W5 接上检索、context 变成 top-k 个 chunk（每个只有几百字）之后，这个指标才会开始有区分度——
届时数字大概率**下降**，那不是退化，是它终于开始测量了。

### 6.4 结论：离线档这三个数字不能用于判断质量

| 指标 | 离线值 | 能说明什么 | 不能说明什么 |
|---|---|---|---|
| `faithfulness` | 0.0 | 夹具答案与引用不匹配（预期内） | 模型会不会编 |
| `answer_relevancy` | 0.0543 | 夹具答案与问题不同题（预期内） | 答案切不切题 |
| `context_precision` | 1.0 | 9 条都没触发 0.5 阈值 | 引用质量好不好 |

它们唯一证明的是：**这条管道跑通了，三个指标都能算出数并落盘**。和 `success_rate = 100%` 一样，
是「执行管道可用」的证据，不是「质量达标」的证据。

---

## 七、门禁里有一条 `faithfulness` 规则，而它永远不会触发

`regression_gate.DEFAULT_RULES` 有这一行：

```python
GateRule("faithfulness", HIGHER, 0.10, required=False),
```

意思是「`faithfulness` 相对基线下降超过 10% 就判红」。但 `evaluate()` 里有一条更早的短路：

```python
if base == 0:
    verdict.skipped.append(rule.metric)   # 基线为 0 → 不判，记进 skipped
    continue
```

离线档基线恒为 `0.0`（§6.1），所以**这条规则每次都进 `skipped`，一次都没判过**。

代码这么写是对的：基线为 0 时，任何「从 0 到有」都既不是劣化也不是改进，硬判会产生一个 100% 的假劣化。
但读报告的人必须知道：`GateVerdict.skipped` 里出现 `faithfulness` **不代表这条指标没问题**，
只代表**它没被比较过**。`passed=True` 且 `compared=[]` 的情况同理（见 `../../notes/w3-w4-call-chains.md` §4.2）。

要让这条规则真正生效，需要先有一次在线档评测把基线写成非 0。

---

## 八、切到 `llm` 档：改一个参数，成本换精度

| 方式 | 额外调用 | 延迟 | 适用 |
|---|---|---|---|
| `lexical`（默认） | 0 | 0 | CI、离线档、大批量趋势 |
| `llm` | **每条陈述 1 次**（strong tier） | +0.5–1.5s/条 | 需要「同义改写也能判支撑」时 |

切换方式：`score_case(..., support=LLMSupport(gateway))`。接口不变，`RagasScores.method` 会自动变成 `"llm"`。

三个必须知道的点：

1. **成本是 O(陈述数)**，不是 O(case)。一条 200 字的答案切出 8 条陈述就是 8 次调用。
   `RagasScores.claims` 落盘，就是让读者能算这笔账。
2. **`method` 必须落盘**。同一个 0.72，`lexical` 判定和 `llm` 判定的可信度差一个档；报告里不带这个字段，
   读者无法判断这个数字值多少。当前 `snapshot.ragas` 块**没有**把 `method` 写进去（只写三个均值 + samples），
   这是缺口（见 §十一）。
3. **失败会拖垮整条的 `faithfulness`**：`LLMSupport` 抛错 → `faithfulness()` 捕获 → `(None, n)`。
   9 条里挂 1 条，均值就少一个样本，但不会是错的数。

---

## 九、失败模式对照表

| 现象 | 根因 | 本项目的处理 |
|---|---|---|
| `faithfulness` 恒为 1.0 | context 太长，单字口径下任何句子都能凑够重合 | 支撑判定改**二元组**（0.6）；context 截断到 6000 字符 |
| `faithfulness` 恒为 0 | 拿 URL 字符串当 context | `kind=url` 直接丢弃，宁可不计 |
| 改写的正确结论被判无支撑 | 词面判定认不出同义 | 明确接受：`lexical` 是**下界**；单测锁住这个行为 |
| 均值随数据集漂移 | 把「算不了」记成 0 | 一律 `None`，`_mean_of` 跳过 |
| `0.5` 看起来像「一半有支撑」，实际是判了一半断了 | 判定失败返回部分结果 | 失败返回 `(None, n)`，不产出半截数字 |
| `context_precision` 离线恒 1.0 | 分母恒为 1 + 阈值对长文档太松 | 文档写明「它测的是引用噪声，不是检索质量」（§6.3） |
| `ragas_samples` 比「带引用的条数」少 | url-only case 被 `_contexts` 筛掉 | 报告里 samples 与 total 并列显示；差额可解释 |
| `faithfulness` 掉了一截，团队去改 prompt | 判定失败被当成 0 | 失败置 `None`；`method` 记录判定方式 |

---

## 十、动手验证

```bash
# 1. 离线档跑一遍（含 RAGAS，零成本）
make run-eval-judge

# 2. 看 RAGAS 块
jq '.ragas' evals/history/$(date +%G-W%V)-eval.json

# 3. 只跑 ragas 的边界用例（20 条，秒级）
.venv/bin/python -m pytest packages/agent_framework/tests/w4/test_ragas.py -q
```

§6 的三个数可以离线复算，不需要 key。这段脚本就是「按 §3 的规则重放一遍夹具」：

```bash
PYTHONPATH=. .venv/bin/python - <<'PY'
import json
from pathlib import Path
from evals.judge.ragas_metrics import context_precision, split_claims
from evals.judge.text import bigram_coverage, overlap_ratio

rows = [json.loads(l) for l in Path("evals/golden/golden_v1.jsonl").read_text("utf-8").splitlines()
        if l.strip() and not l.startswith("//")]
rel, faith, prec = [], [], []
for case in rows:
    fixture = (case.get("offline") or {}).get("fixture") or {}
    if not case.get("references") or not fixture:
        continue
    contexts = [Path(r["target"]).read_text("utf-8", errors="ignore")[:6000]
                for r in case["references"]
                if r.get("kind") == "repo" and Path(r["target"]).is_file()]
    if not contexts:                      # url-only → §3.5 直接丢弃
        continue
    question = " ".join(m["content"] for m in case["messages"] if m["role"] == "user")
    raw = json.loads(Path(f"packages/agent_framework/tests/fixtures/{fixture['provider']}/text_basic/response.json").read_text("utf-8"))
    answer = raw["choices"][0]["message"]["content"] if "choices" in raw else "".join(b.get("text", "") for b in raw["content"])
    claims = split_claims(answer)
    faith.append(round(sum(1 for c in claims if bigram_coverage(c, "\n".join(contexts)) >= 0.6) / len(claims), 4))
    rel.append(overlap_ratio(question, answer))
    prec.append(context_precision(question, contexts))

mean = lambda xs: round(sum(xs) / len(xs), 4)
print(f"samples={len(rel)} faithfulness={mean(faith)} relevancy={mean(rel)} precision={mean(prec)}")
PY
# → samples=9 faithfulness=0.0 relevancy=0.0543 precision=1.0
```

对应的测试（`packages/agent_framework/tests/w4/test_ragas.py`）覆盖了本文的每条约束：

| 测试 | 验证什么 |
|---|---|
| `test_split_claims_drops_short_fragments` | 8 字门槛：`"是的。"` 不进分母 |
| `test_split_claims_handles_empty_answer` | 空答案返回 `[]`，不是 `[""]` |
| `test_split_claims_keeps_decimal_numbers_together` | 英文句点不切分，`0.5` 不被切成两句 |
| `test_faithfulness_without_context_returns_none` | 无 context → `None`（不是 0） |
| `test_faithfulness_with_blank_context_returns_none` | 空白串 context 同样算「没有」 |
| `test_faithfulness_near_verbatim_claim_is_supported` | 近似原文能判支撑（能力上限） |
| `test_lexical_support_misses_paraphrase` | **同义改写被判无支撑**，锁住这个已知缺陷 |
| `test_faithfulness_partially_supported` | 两条支撑一条 → 0.5，不是全有或全无 |
| `test_dangling_reference_scores_much_lower_than_grounded_one` | 反向验证：引用无关时明显掉下来 |
| `test_faithfulness_failed_judgement_returns_none_not_partial` | 判定失败不产出半截数字 |
| `test_relevancy_is_none_on_empty_answer_or_question` | 空答案/空问题 → `None` |
| `test_relevancy_prefers_on_topic_answer` | 切题答案 > 跑题答案 |
| `test_context_precision_counts_relevant_only` | 2 条 context 里 1 条相关 → 0.5 |
| `test_context_precision_without_contexts_is_none` | 无 context → `None` |
| `test_score_case_without_references_has_no_faithfulness` | 无引用时只有 `relevancy` 有值 |
| `test_score_case_returns_none_when_nothing_to_score` | 无答案且无引用 → 整体 `None` |
| `test_score_case_records_method_and_counts` | `method` / `claims` / `contexts` 落盘 |
| `test_aggregate_skips_none_ragas_values` | 0.0 + 1.0 + None → 均值 0.5，分母 2 |
| `test_aggregate_ragas_all_none_is_none_not_zero` | 全 None → `None`，不是 0 |
| `test_aggregate_without_any_ragas_reports_none` | 一条都没有 → `samples=0` |

---

## 十一、已知缺口

1. **`lexical` 判不出同义改写**，所以它的数字是**下界**，只能横向比，不能宣称绝对值。
   这是设计选择，不是 bug——修它的正确方式是换 `LLMSupport`，而不是调低阈值。
2. **`context_precision` 在 W5 前不是「检索质量」**，只是「引用噪声」；分母恒为 1 时它只能取 0 或 1。
   接检索后数字会变，那是口径变了，不是质量退化了。
3. **`snapshot.ragas` 块不落 `method`**。`RagasScores.method` 有值，但 `run_eval` 拼快照时只写了
   `samples` + 三个均值。离线/在线、词面/模型判定的数字混在同一个字段名下，跨期对比时会误读。
4. **三个指标共用一个 `ragas_samples`**。`_mean_of` 是按字段跳 None 的，理论上三者分母可以不同
   （例如有答案无引用时 `relevancy` 有值、`faithfulness` 为 None），但报告只显示一个样本数。
5. **陈述切分按标点**。一句里塞三个事实的中文长句会被当成一条，只要有一个二元组命中就算整条被支撑，
   指标偏乐观。要修得引入子句级切分或 LLM 抽陈述。
6. **`context_recall` 没有实现**，缺 golden 的 `key_facts` 字段（§2.2）。
7. **离线档三个数字全部不可用于判断质量**（§6.4）。这是夹具回放的必然结果，不是实现缺陷，
   但报告里如果不标 `status: pending-online`，很容易被误读成「质量很差」。

---

**相关**：Rubric 与 LLM judge 一致性见 `01_rubric.md`；三指标口径规格见 `../metric-spec-ragas-03.md`；
门禁阈值依据见 `../../adr/adr-w4-gate-threshold-04.md`；评测调用链路见 `../../notes/w3-w4-call-chains.md`。
