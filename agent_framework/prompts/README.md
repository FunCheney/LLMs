# prompts/ —— Prompt 资产

每份 prompt 一个 `.md` 文件，文件名是 `{id}@{version}.md`，**版本号同时写在
front-matter 里**（两边不一致时以 front-matter 为准，但文件名不一致会让
`ls` 的结果骗人，所以约定两边同名）。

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
