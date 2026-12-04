"""Prompt 血缘台账（W12 D4）：生成 `prompts/LINEAGE.md`。

它回答四个问题，四个都得能用一眼看完
----------------------------------
1. **现在生效的是哪版**（含 pin 回滚状态）；
2. **这版上次评测是哪一期、多少分**；
3. **要回滚就退到哪一版**（含可直接粘贴的命令）；
4. **哪一版上线时没有证据**（有文件、无 release 记录）。

为什么要生成而不是手写
--------------------
手写的台账一定会过期，而过期的台账比没有台账更糟：它让人以为自己知道现状。
所以这里的规则是「只读数据、不读记忆」——版本来自 `PromptRegistry`（内容指纹
校验过），发布记录来自 `prompts/releases/*.yaml`，评测来自 `evals/history/*.json`。
`--check` 让 CI 能在台账过期时变红。

一条刻意的限制
------------
「上次评测」只对 **W12 之后落的报告** 有效：`evals/history/<week>-eval.json`
的 `prompts` 段是这一周才加的。更早的报告没有这个字段，台账会显示 `—`，
而不是拿版本号去猜——猜错一次，整张表就没人信了。

用法
----
    uv run python evals/scripts/w12/prompt_lineage.py           # 生成 prompts/LINEAGE.md
    uv run python evals/scripts/w12/prompt_lineage.py --check   # CI：台账过期则退出 1
    uv run python evals/scripts/w12/prompt_lineage.py --stdout  # 只打印

退出码：0 一致 / 1 过期或有问题 / 2 环境错误。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402
from agent_framework.prompts import (  # noqa: E402
    PromptDoc,
    PromptError,
    PromptRegistry,
    env_pins,
)

PROMPTS_DIR = REPO / "prompts"
RELEASES_DIR = PROMPTS_DIR / "releases"
HISTORY_DIR = REPO / "evals" / "history"
LEDGER = PROMPTS_DIR / "LINEAGE.md"


@dataclass(frozen=True, slots=True)
class Release:
    """一条发布记录。只取台账要用的字段，不复制整份证据。"""

    week: str
    prompt: str
    from_ref: str | None
    to_ref: str
    verdict: str

    @property
    def to_ref_short(self) -> str:
        return self.to_ref.split("#")[0]


def load_releases(root: Path = RELEASES_DIR) -> list[Release]:
    """读台账目录。读不懂的文件跳过并留 warning——一条坏 yaml 不该让整张表消失。"""

    if not root.is_dir():
        return []

    releases: list[Release] = []

    for path in sorted(root.glob("*.yaml")):
        try:
            data = yaml.safe_load(path.read_text("utf-8")) or {}
        except yaml.YAMLError as exc:
            print(f"warning: 跳过读不懂的台账 {path.name}：{exc}", file=sys.stderr)
            continue

        releases.append(
            Release(
                week=str(data.get("week") or path.name.split("-")[0]),
                prompt=str(data.get("prompt") or ""),
                from_ref=data.get("from") or None,
                to_ref=str(data.get("to") or ""),
                verdict=str(data.get("verdict") or "unknown"),
            )
        )

    return releases


def eval_index(history: Path = HISTORY_DIR) -> dict[str, tuple[str, float | None]]:
    """`生效 ref → (最近一次评测周, judge_score)`。

    只认报告里 `prompts.active` 明确登记过的 ref。没有这个字段的早期报告直接
    跳过——用文件名或版本号去反推，会在「同版本号两种内容」时给出错答案。
    """

    index: dict[str, tuple[str, float | None]] = {}

    for path in sorted(history.glob("*-eval.json")):
        week = path.name[: -len("-eval.json")]

        try:
            payload = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            continue

        active = ((payload.get("prompts") or {}).get("active")) or {}
        score = (payload.get("judge") or {}).get("score")

        for ref in active.values():
            known = index.get(ref)

            if known is None or week > known[0]:
                index[ref] = (week, score)

    return index


def rollback_target(prompt_id: str, current: PromptDoc, releases: list[Release]) -> str:
    """回滚目标：优先取最近一条 release 的 `from`，否则用资产文件里的 `supersedes`。

    顺序不能反。`supersedes` 描述的是"我替代了谁"，而 release 的 `from` 描述的
    是"这次上线时对照的是谁"——后者才是真正的回滚点（中间可能跳过一版）。
    """

    mine = [item for item in releases if item.prompt == prompt_id]
    latest = max(mine, key=lambda item: item.week, default=None)

    if latest is not None and latest.from_ref:
        return latest.from_ref

    return current.supersedes or ""


def status_of(doc: PromptDoc, active: PromptDoc, promoted: set[str]) -> str:
    if doc.ref == active.ref:
        return "**active**"

    if doc.ref in promoted:
        return "superseded"

    return "superseded（无发布记录）"


def collect_problems(
    registry: PromptRegistry,
    releases: list[Release],
    active: dict[str, PromptDoc],
) -> list[str]:
    """**硬问题**：会让台账本身说谎的那些。CI 该红。

    「某版本没有发布记录」刻意不在这里——那是治理待办，不是「台账过期」。
    把它算进退出码，CI 会因为一条待办永远红着，然后所有人学会忽略红叉。
    """

    problems = registry.verify()
    known_refs = {doc.pinned_ref for doc in registry.docs()}
    known_short = {doc.ref for doc in registry.docs()}

    for item in releases:
        if item.to_ref not in known_refs and item.to_ref_short not in known_short:
            problems.append(
                f"{item.week} 的台账指向 {item.to_ref}，但资产目录里没有这个版本"
                "（prompt 只能 retire 不能删：删了历史 trace 就再也反查不到）"
            )

    return problems


def collect_untracked(registry: PromptRegistry, releases: list[Release]) -> list[str]:
    """**软问题**：有文件、没有发布记录。台账里要看得见，但不阻断 CI。"""

    promoted = {item.to_ref for item in releases} | {item.to_ref_short for item in releases}

    return [
        f"{doc.ref}: 没有 release 记录——它要么是首版（跑一次 `make prompt-promote` "
        "补上），要么是绕过闸门直接提交的"
        for doc in registry.docs()
        if doc.ref not in promoted
    ]


def render(
    registry: PromptRegistry,
    releases: list[Release],
    index: dict[str, tuple[str, float | None]],
) -> str:
    pins = env_pins()
    active = {
        prompt_id: registry.get(prompt_id, pins.get(prompt_id)) for prompt_id in registry.ids()
    }

    promoted = {item.to_ref for item in releases} | {item.to_ref_short for item in releases}
    generated = datetime.now(UTC).astimezone().isoformat(timespec="seconds")

    lines: list[str] = [
        "# Prompt 血缘台账",
        "",
        f"> 由 `evals/scripts/w12/prompt_lineage.py` 生成于 {generated}，**不要手改**。",
        "> 手改的台账一定会过期，而过期的台账比没有台账更糟：它让人以为自己知道现状。",
        "",
        "## 1. 当前生效",
        "",
        "| prompt | 生效版本 | 指纹 | 场景 | pin | 上次评测 | 回滚目标 |",
        "|---|---|---|---|---|---|---|",
    ]

    for prompt_id, doc in sorted(active.items()):
        pinned = "⚠️ 回滚中" if registry.pinned(prompt_id) else "—"
        last = index.get(doc.pinned_ref)
        last_text = f"{last[0]} · {last[1]}" if last else "—（无登记报告）"
        target = rollback_target(prompt_id, doc, releases)

        lines.append(
            f"| `{prompt_id}` | `{doc.version}` | `{doc.digest}` | "
            f"{', '.join(doc.scenes)} | {pinned} | {last_text} | "
            f"{f'`{target}`' if target else '—（首版）'} |"
        )

    lines += ["", "## 2. 回滚怎么按", ""]

    for prompt_id, doc in sorted(active.items()):
        target = rollback_target(prompt_id, doc, releases)

        if not target:
            lines.append(f"- `{prompt_id}`：没有更早的版本可退（首版）。")
            continue

        version = target.split("@")[-1]
        lines += [
            f"- `{prompt_id}` → `{target}`：",
            "",
            "  ```bash",
            f"  PROMPT_PINS={prompt_id}@{version} make run-eval-judge",
            "  ```",
            "",
        ]

    # 最后一个分支可能是 continue 出来的（没有尾随空行），blockquote 会贴上去。
    if lines[-1] != "":
        lines.append("")

    lines += [
        "> pin 是**秒级**回滚：不用改代码、不用重启。指错会直接报错（fail-closed），",
        "> 不会静默回落到最新版——回滚工具静默失效比没有回滚工具更危险。",
        "",
        "## 3. 版本历史",
        "",
    ]

    for prompt_id in registry.ids():
        docs = sorted(
            (doc for doc in registry.docs() if doc.id == prompt_id),
            key=lambda doc: doc.version,
        )
        lines += [
            f"### `{prompt_id}`",
            "",
            "| 版本 | 指纹 | 状态 | 发布周 | 结论 | 变更说明 |",
            "|---|---|---|---|---|---|",
        ]

        for doc in docs:
            record = max(
                (
                    item
                    for item in releases
                    if item.prompt == prompt_id and item.to_ref_short == doc.ref
                ),
                key=lambda item: item.week,
                default=None,
            )
            # changelog 可能是多行，表格里必须压成一行，否则整张表在渲染时错位
            flat = " ".join(doc.changelog.split())
            changelog = (flat[:80] + "…") if len(flat) > 80 else (flat or "—")
            status = status_of(doc, active[prompt_id], promoted)
            week_cell = record.week if record else "—"
            verdict_cell = record.verdict if record else "—"
            lines.append(
                f"| `{doc.version}` | `{doc.digest}` | {status} | "
                f"{week_cell} | {verdict_cell} | {changelog} |"
            )

        lines.append("")

    problems = collect_problems(registry, releases, active)
    untracked = collect_untracked(registry, releases)

    lines += ["## 4. 台账与资产的一致性", "", "### 4.1 需要处理", ""]

    if problems:
        lines += [f"- {item}" for item in problems]
    else:
        lines.append("- 无。台账指向的版本都在资产目录里。")

    lines += ["", "### 4.2 未纳入台账（不阻断 CI）", ""]

    if untracked:
        lines += [f"- {item}" for item in untracked]
    else:
        lines.append("- 无。每个版本都有发布记录。")

    lines += [
        "",
        "## 5. 这张表不回答什么",
        "",
        "- **不回答「哪一版更好」**。它只记「谁在跑、谁评估过、退到哪」。",
        "  好坏看 `evals/history/<week>-judge-agreement.md` 与 eval 报告，且必须同时看",
        "  可用样本数与解析失败率——只看一个数字的结论每年都会错一次。",
        "- **不回答「这个版本被谁调用」**。要看调用方，去 `RequestLog.prompt_versions`",
        "  反查 trace：日志 → 版本 → 本表 → 当时评测，四跳到底。",
        "- **早期报告没有「上次评测」**。`prompts` 段是 W12 才加的，之前的历史",
        "  一律显示 `—`；用版本号去猜会猜错，所以不猜。",
        "",
    ]

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成 prompt 血缘台账")
    parser.add_argument("--out", default=str(LEDGER), help="输出路径")
    parser.add_argument("--check", action="store_true", help="只比对，过期则退出 1")
    parser.add_argument("--stdout", action="store_true", help="只打印，不写文件")
    args = parser.parse_args(argv)

    try:
        registry = PromptRegistry()
    except PromptError as exc:
        print(f"✗ 读不到 prompt 资产：{exc}", file=sys.stderr)
        return 2

    releases = load_releases()
    text = render(registry, releases, eval_index())
    out = Path(args.out)

    if args.stdout:
        print(text)
        return 0

    if args.check:
        current = out.read_text("utf-8") if out.is_file() else ""
        # 只比内容主体：生成时间每次都变，拿它当差异会让 CI 永远红。
        if _body(current) != _body(text):
            print(f"✗ {out.name} 已过期，跑 `make prompt-lineage` 重新生成", file=sys.stderr)
            return 1

        print(f"✓ {out.name} 与资产一致")
    else:
        out.write_text(text, "utf-8")
        print(f"✓ 已写入 {out.relative_to(REPO) if out.is_relative_to(REPO) else out}")

    # `--check` 之外也报问题：台账能生成不代表资产没问题。
    active = {prompt_id: registry.get(prompt_id) for prompt_id in registry.ids()}
    problems = collect_problems(registry, releases, active)
    untracked = collect_untracked(registry, releases)

    if untracked:
        print("\n提示（不阻断）：")

        for item in untracked:
            print(f"  · {item}")

    if problems:
        print("\n✗ 需要处理：")

        for problem in problems:
            print(f"  · {problem}")

        return 1

    return 0


def _body(text: str) -> str:
    """去掉生成时间那一行。它每次都不一样，用整篇比对会让 --check 永远失败。"""

    return "\n".join(
        line for line in text.splitlines() if not line.startswith("> 由 `evals/scripts/w12")
    )


if __name__ == "__main__":
    raise SystemExit(main())
