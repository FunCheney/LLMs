# Prompt 发布闸门与血缘台账（W12 D3/D4）

> 一句话：**版本号只是标签，内容指纹才是证据**。三个诉求（回滚点 / 适用场景 / 评测结果）
> 是同一张表的三个列，主键是 `id@version#digest`，不是 `version`。

这份文档回答四个问题：

1. 改 prompt 之后，凭什么说这一版可以上线？（发布闸门）
2. 上线之后出问题，几秒钟退回去？（回滚点）
3. 三个月后有人问"这条 trace 用的是哪版"，怎么查？（回溯链）
4. 哪一版在跑、哪一版评估过、哪一版没有任何证据？（血缘台账）

---

## 一、为什么版本号必须绑内容

W4 的 `RUBRIC_VERSION = "w4-v1"` 是常量。它有一个安静到几乎无害的失效方式：
**改内容不会改版本号**。两周里 `w4-v1` 可能对应六种不同内容，报告上分数从 3.8 掉到 3.2，
所有断言仍然是绿的，而没人能说清这次下滑是"模型变了"还是"尺子变了"。

所以这一版把版本号从常量搬到文件里，并让工具重算指纹：

```yaml
# prompts/judge/answer-quality@w4-v1.md
---
id: judge.answer-quality
version: w4-v1
sha256: "6408c1bf7bb6"    # 由工具回填，不是手写
scenes: [judge]
supersedes: ""
owner: evals
changelog: |
  初版。四维（fact / grounding / coverage / concision），权重 0.40 / 0.25 / 0.20 / 0.15。
---
```

`fingerprint()` 覆盖「除 `sha256` 外的全部字段 + 正文」：排除它是为避免自指，
包含正文是因为**设计说明也是资产**——它解释了分数为什么该这么给。

两条 CI 规则，违反即失败：

| 规则 | 违反时 | 能否自动修 |
|---|---|---|
| 内容变了指纹必须变 | `PromptDigestMismatch` | 能，`--fix` 回填 |
| 指纹不变内容不许变（同 `id@version` 两种内容） | `DuplicateVersion` | **不能**，升版本是人做的判断 |

这个不对称是刻意的：回填指纹是机械劳动；"这次改动算不算新版本"必须由人决定。
让机器替人决定，等于让"悄悄改一行"自动变成一次合规发布。

---

## 二、回滚：三级，且必须不重启、不改代码

| 级别 | 粒度 | 载体 | 生效方式 | RTO |
|---|---|---|---|---|
| L1 单 prompt | 一个 `id@version` | `PROMPT_PINS` | 环境变量 | 秒级 |
| L2 prompt set | 一组版本清单 | `prompts/releases/<week>-<id>.yaml` | 切指针 | 分钟级 |
| L3 全资产 | 代码+模型+prompt+检索 | `assets.capture()` 的 digest | 回退镜像 tag | 小时级 |

L1 的实现在 `packages/agent_framework/src/agent_framework/prompts/registry.py::PromptRegistry.resolve`：

```bash
PROMPT_PINS=judge.answer-quality@w4-v0 make run-eval-judge
```

三条硬要求，每条都对应一种"回滚工具看起来有、实际没有"的失效：

1. **fail-closed**。pin 指错（版本不存在、指纹前缀对不上）直接抛 `PromptPinError`，
   **绝不回落到最新版**。静默回落会让运维以为退了版、实际跑的还是新版——比没有回滚工具更危险。
2. **pin 进日志**。`registry.pin_map()` 走的是 pin 而不是"最高版本"。
   只取最高版的实现在平时看不出错，回滚之后日志会写 `w4-v1` 而实际跑 `w4-v0`，
   复盘时这份日志把人带向错误方向，且看起来完全正常。
3. **回滚点不等于版本号**。它等于四元组 `(release 清单, 当时的 eval snapshot, 时间, 原因)`。
   只存清单，退回去之后说不清"这版当时为什么被接受"；只存指标，复现不出当时的题和裁判。

> 一条反模式：拿 git tag 当回滚点。它只是 1/6——代码回来了，模型快照、prompt、
> 检索索引、知识库版本都还是新的（详见 `docs/w11/asset-versions-05.md` §1 那笔账）。

---

## 三、适用场景：宣称必须能被验证

`scenes` 是闭合枚举（`registry.py::PROMPT_SCENES`：`chat` / `tool_use` / `citation` /
`rewrite` / `rerank` / `summarize` / `compaction` / `judge`），写在代码里，文件里写不出新场景。

为什么不用自由文本：三个月后一定长出 `chat` / `Chat` / `chat-v2` / `chat_新` 四种拼写，
然后"改 citation 规则不该影响 chat"这个隔离承诺就再也无法验证。

发布时对场景做两道检查（`prompt_promote.py::structural_gates`）：

- **scenes 未静默扩张**：候选版与 baseline 的场景集合必须一致。扩张不是禁止，是必须
  `--allow-scene-change` 显式确认——改个措辞顺手让它在 `chat` 生效，是最典型的一次事故。
- **每个声明场景都有 golden 支撑**。`judge` 是特例：裁判对**全部** 54 条 case 生效，
  给它套 tag 过滤会造出"场景内 3 条"的假严谨，实际什么都没测。

---

## 四、评测结果：一条带外键的记录，不是一段散文

`prompts/releases/2026-W49-judge.answer-quality.yaml`：

```yaml
week: 2026-W49
prompt: judge.answer-quality
from: judge.answer-quality@w4-v1              # 回滚目标
to: judge.answer-quality@w4-v2#9a2e3a6c098f   # 这次发的是哪份内容
verdict: inconclusive                          # pass / fail / inconclusive / initial
evidence:
  golden:  {path: evals/golden/golden_v1.jsonl, sha256: e7cb711a9d32, cases: 54}
  judge:   {measured: false, alias: null, samples: null}
  rubric:  {ref: judge.answer-quality@w4-v2, digest: 9a2e3a6c098f}
  arms:    {}
  gates:   [{name: registry.verify(), passed: true, detail: 目录关系一致}, ...]
```

**四个外键缺一不可**：换题（golden）、换模型（judge alias）、换尺（rubric）、换样本量
（cases），任何一个变了数字就不可比。W48 那轮 `kappa 0.6094` 之所以不能当结论用，
就是因为它缺了"可用样本 20/24"和"grounding 无引用可核"这两条限定——数字对，结论不成立。

`from` 必须单独存，不能只靠资产文件里的 `supersedes`：后者描述的是"我替代了谁"，
而 `from` 描述的是"这次上线对照的是谁"。中间跳版时两者不同，**能退回去的是 `from`**。

---

## 五、最重要的一条：规则基线测不出 prompt 差异

离线档 `--judge` 用的是 `HeuristicJudge`（alias `heuristic-keyword`），它按关键词与长度打分，
**根本不读 rubric**。在离线档做 A/B，两臂的 `judge_score` 必然完全相同。

这个"没有差异"不是"改动无害"，而是"这台仪器量不到"。所以 `comparison_gates()` 会专门
加一道闸门并判 `inconclusive`：

```
✗ judge 能分辨 rubric 差异：judge=heuristic-keyword 是规则基线，按关键词/长度打分，
  不读 rubric；两臂数字必然相同，A/B 无意义。要拿证据请用 --live
```

三种结论的处置方向完全不同，混为一谈就会改错东西：

| 结论 | 含义 | 该做什么 |
|---|---|---|
| `pass` | 结构与对照都过 | 发布 |
| `fail` | 方案不行（指标退化 / 样本量不一致 / 结构不过） | 改 prompt |
| `inconclusive` | **仪器不行**（规则基线 / 没跑对照 / 两臂跑挂） | 换 `--live`，或显式接受风险 |
| `initial` | 首版，无 baseline 可对照 | 发布，但结论只覆盖结构一致性 |

`inconclusive` 默认**拒绝发布**。要用它得加 `--allow-inconclusive`，而台账里会永久留着
`verdict: inconclusive`：三个月后有人问"这版凭什么上线"，答案就是这一行，而不是一段回忆。

---

## 六、实现四件套

| 文件 | 职责 | 关键约束 |
|---|---|---|
| `prompts/*.md` | 资产本体 | 七项必填 front-matter；正文也是资产 |
| `agent_framework/prompts/registry.py` | 扫描 / 校验 / 解析 pin | 构造即扫描，错误在进程启动时暴露 |
| `evals/scripts/w12/prompt_promote.py` | 发布闸门 | 默认不落盘，`--write` 才写 |
| `evals/scripts/w12/prompt_lineage.py` | 生成台账 | 只读数据，`--check` 供 CI |

### 6.1 资产版本进日志

`RequestLog` 加了第 22 个字段 `prompt_versions`（`observability.py`），值形如
`judge.answer-quality@w4-v1#6408c1bf7bb6`。

- 由 `emit()` 统一补，不让 6 处调用点各自填：少填一处，那条 trace 就再也反查不到——
  而它恰好可能是出问题的那条。
- 进程级注册（`bind_observability()` 在 `create_app` 里调），不是 contextvar：
  prompt 版本在启动时由 pin 定死，做成 contextvar 会诱使有人"按请求切 prompt"，
  那样一致性校验与成本归因全部失效。
- 空字典原样保留，不伪装成 `"-"`：**"没注册"本身就是要被看见的信号**。

### 6.2 报告里带 prompt 快照

`evals/history/<week>-eval.json` 新增 `prompts` 段：

```json
"prompts": {
  "digest": "109a7f8452c4",
  "active": {"judge.answer-quality": "judge.answer-quality@w4-v1#6408c1bf7bb6"},
  "pinned": [],
  "scenes": {"judge": ["judge.answer-quality@w4-v1"]}
}
```

`digest` 是对 `id@version#digest` 全串求的合成指纹：版本号组合做不到这件事——
`w4-v1` 被复用（改内容没升版）时版本串一模一样，而内容已经不同。

`pinned` 只列"pin 到了非最高版"的 id。把"pin 到最高版"也记进来，每期报告都会长着
一行回滚标记，真正的回滚反而看不出来。报告开头会写：

```
- ⚠️ 本期内有 prompt 处于 pin 回滚状态：['judge.answer-quality']
```

不写这行，下一期对比就会得出"prompt 变差了"的相反结论。

### 6.3 台账

`prompts/LINEAGE.md` 由 `prompt_lineage.py` 生成，四个小节：当前生效 / 回滚怎么按 /
版本历史 / 台账与资产的一致性。

三条设计：

- **生成而不是手写**。手写的台账一定会过期，而过期的台账比没有台账更糟：
  它让人以为自己知道现状。
- **`--check` 忽略生成时间**。只比内容主体，否则 CI 每跑一次都是红的，
  然后所有人学会忽略红叉。
- **"无发布记录"不阻断 CI**。它是治理待办，不是"台账过期"。把它算进退出码，
  CI 会因为一条待办永远红着。

最后一条边界写在文档里（§5）：

> 不回答「哪一版更好」。它只记「谁在跑、谁评估过、退到哪」。

---

## 七、动手验证

```bash
# 1. 资产体检（指纹 / 版本唯一 / 场景枚举 / 台账是否过期）
make prompts

# 2. 故意改坏内容、不升版本
uv run python -m agent_framework.prompts --fix     # 报"内容指纹不符"，退出码 1

# 3. 首版发布（只跑结构闸门）
make prompt-promote ID=judge.answer-quality VERSION=w4-v1

# 4. 有 baseline 但没 --live：判 inconclusive 并拒绝
make prompt-promote ID=judge.answer-quality VERSION=w4-v2 BASELINE=w4-v1

# 5. 在线 A/B（需要 key），通过后写入台账
make prompt-promote ID=judge.answer-quality VERSION=w4-v2 BASELINE=w4-v1 LIVE=1 WRITE=1

# 6. 重生成台账
make prompt-lineage
```

当前仓库状态（v4-v1 已上线但未走闸门）：

```
提示（不阻断）：
  · judge.answer-quality@w4-v1: 没有 release 记录——它要么是首版
    （跑一次 make prompt-promote 补上），要么是绕过闸门直接提交的
```

这句话是这套体系的诚实之处：它不假装首版"本来就是合规的"。跑一次
`make prompt-promote ID=judge.answer-quality VERSION=w4-v1 WRITE=1` 就补上了。

---

## 八、已知缺口

1. **`growth_agent` 的三段 prompt 还拼在代码里**（`answer` / `pipeline.seo` /
   `pipeline.style`）。`assets.prompt_versions()` 用 `module:` 前缀如实区分，
   但它们答不了"这次只改了 prompt 还是也改了逻辑"。
2. **A/B 只在 `--live` 下有效**。CI 没有 key，所以 CI 里只能跑结构闸门。
   这意味着"每周自动验证 prompt 没退化"目前做不到——诚实地说，它还是人触发的。
3. **L2 的 release 清单还没被任何运行时读取**。`PROMPT_PINS` 一次只能指一个版本，
   切换到"整组版本"目前等于把这几个 pin 一起写上。等出现第二份 prompt 才值得做。
4. **台账的"上次评测"对 W12 之前的报告为空**。`prompts` 段是这周才加的，
   更早的报告一律显示 `—`；用版本号去反推会在"同版本号两种内容"时给出错答案，所以不猜。
5. **`scenes` 与 golden tag 的映射还不是自动的**。`judge` 走全量、其余按 tag 匹配，
   写在 `scene_cases()` 里。新增场景要同时改 `PROMPT_SCENES` 与这里，两边不同步时
   只会表现为"场景内 case 不足 3 条"，而不会报错。

---

> **阅读顺序 3/7** · Prompt 发布闸门与血缘台账（W12 D3/D4）
> **为什么排在这里**：它是 D1 公共接口之后的第一个"治理"落地件；读它需要先知道
> `PromptRegistry` 的 API（`framework-api-02.md`），而它给出的 `RequestLog` 新字段
> 又是后面「面试提纲」里必讲的一条。
> **阅读链**：上一篇 `framework-api-02.md` → 下一篇 `frontier-notes-04.md`
