# prompts/ —— Prompt 资产

每份 prompt 一个 `.md` 文件，文件名是 `{id}@{version}.md`，**版本号同时写在
front-matter 里**（两边不一致时以 front-matter 为准，但文件名不一致会让
`ls` 的结果骗人，所以约定两边同名）。

```
prompts/
├── README.md                  # 本文件（说明，不是资产）
├── LINEAGE.md                 # 血缘台账（生成物，不是资产）
├── releases/                  # 发布台账：<week>-<id>.yaml
└── judge/answer-quality@w4-v1.md
```

`README.md` 与 `LINEAGE.md` 在扫描时被跳过（`registry.is_asset()`）——
它们长得像 prompt，但一个字节都不该进指纹。

## 为什么是文件而不是代码常量

`RUBRIC_VERSION = "w4-v1"` 这种写法有一个致命缺陷：**改内容不会改版本号**。
两周里 `w4-v1` 可能对应六种不同内容，报告上的分数变化无法归因。
外置成文件后，内容与指纹一一对应，改一个字指纹就变。

## front-matter 七项必填

| 字段 | 作用 | 缺了会怎样 |
|---|---|---|
| `id` | 稳定标识（`judge.answer-quality`） | 无法跨版本引用 |
| `version` | 人给的版本标签（`w4-v1`） | 回滚点没有落点 |
| `sha256` | 内容指纹，由工具回填 | 无法判断“内容是否变过” |
| `scenes` | 生效场景，闭合枚举 | 默认全场景生效，爆炸半径等于全局 |
| `supersedes` | 上一版（首版为空串） | 不知道退回哪一版 |
| `owner` | 谁负责改它 | 出问题找不到人 |
| `changelog` | 这一版改了什么、为什么 | 复盘时说不清动机 |

`scenes` 的合法值写在 `agent_framework/prompts/registry.py::PROMPT_SCENES`，
不能在文件里自由发挥——否则三个月后一定长出 `chat` / `Chat` / `chat-v2` 三种拼写。

## 命令

```bash
# 体检：指纹、必填字段、场景枚举、supersedes 可达性
uv run python -m agent_framework.prompts --verify

# 改完内容后回填指纹（**不会**替你升版本号）
uv run python -m agent_framework.prompts --fix

# 看当前生效版本
uv run python -m agent_framework.prompts --list
```

## 回滚

L1 单条回滚不改代码、不重启进程之外的动作，只切环境变量：

```bash
PROMPT_PINS=judge.answer-quality@w4-v0
```

pin 指错（版本不存在、指纹前缀对不上）时**直接报错，不回落到最新版**：
回滚工具静默失效，比没有回滚工具更危险。

退回到哪一版由 `LINEAGE.md` 的「回滚目标」列给出，取值来自
`releases/<week>-<id>.yaml` 的 `from` 字段——不是 `supersedes`。
`supersedes` 描述"我替代了谁"，`from` 描述"这次上线对照的是谁"，
中间跳版时两者不同，**能退回去的是 `from`**。

## 发布

```bash
# 1. 结构闸门（不落盘）：supersedes / scenes / golden 支撑
make prompt-promote ID=judge.answer-quality VERSION=w4-v2 BASELINE=w4-v1

# 2. 在线 A/B（需要 key）：真 judge 跑两臂
make prompt-promote ID=judge.answer-quality VERSION=w4-v2 BASELINE=w4-v1 LIVE=1

# 3. 通过后写台账
make prompt-promote ... WRITE=1

# 4. 重生成血缘（改了 prompt 就必须做，否则 `make prompts` 会红）
make prompt-lineage
```

三种结论的处理方向完全不同：

| verdict | 含义 | 处置 |
|---|---|---|
| `pass` | 结构与对照都过 | 发布 |
| `fail` | 方案不行（指标退化 / 样本量不一致 / 结构不过） | 改 prompt |
| `inconclusive` | **仪器不行**（规则基线 / 没跑对照） | 换 `--live`，或 `--allow-inconclusive` 显式担责 |
| `initial` | 首版，无 baseline | 发布，结论只覆盖结构一致性 |

**不加 `--live` 一定是 `inconclusive`**：离线 judge 是 `heuristic-keyword`，
按关键词与长度打分，不读 rubric。两臂数字必然相同——那不是"改动无害"，
是"这台仪器量不到"。默认拒绝发布。

## 哪个版本正在跑

每条 `RequestLog` 都带 `prompt_versions`（`id → id@version#digest`），
在 `create_app` 里由 `bind_observability()` 注册。反查路径：

```
一条 trace → RequestLog.prompt_versions → 版本号 → LINEAGE.md → 当时的评测报告
```

四跳到底，不需要问人。
