"""Prompt 发布闸门（W12 D3）：没有证据的版本不许 promote。

三个动作，缺一个就不算发布
--------------------------
1. **结构闸门**：candidate 过得了 `registry.verify()`、`supersedes` 接得上、
   scenes 与 baseline 一致、golden 里有该场景的 case。
2. **对照证据**：candidate 与 baseline 在同一套题、同一个裁判下各跑一遍。
3. **落台账**：`prompts/releases/<week>-<id>.yaml`，四项外键齐全。

最重要的一条：规则基线 judge 测不出 prompt 差异
----------------------------------------------
离线档 `--judge` 用的是 `HeuristicJudge`（alias `heuristic-keyword`），它按关键词
与长度打分，**根本不读 rubric**。所以在离线档做 A/B，两臂的 `judge_score` 必然
完全相同——这个"没有差异"不是"改动无害"，而是"这台仪器量不到"。

结论必须如实写成 `inconclusive`，并**默认拒绝 promote**。要用它得显式
`--allow-inconclusive`，而 release 文件里会永久留下 `verdict: inconclusive`：
三个月后有人问"这版凭什么上线"，答案就是这一行，而不是一段回忆。

为什么 release 文件必须带四个外键
--------------------------------
换题、换模型、换 rubric、换样本量，任何一个变了数字就不可比。只写"这版比上版好
0.2 分"的台账，在第四次对比时会变成一句无法验证的断言。

用法
----
    # 结构体检 + 证据盘点（不落盘）
    uv run python evals/scripts/w12/prompt_promote.py \
        --id judge.answer-quality --version w4-v2 --baseline w4-v1 --dry-run

    # 在线 A/B（需要 .env.local 的 key，judge 走 strong tier）
    uv run python evals/scripts/w12/prompt_promote.py \
        --id judge.answer-quality --version w4-v2 --baseline w4-v1 --live --write

    # 首版：没有 baseline，只要求结构闸门全过
    uv run python evals/scripts/w12/prompt_promote.py \
        --id judge.answer-quality --version w4-v1 --write

退出码：0 可发布 / 1 不可发布 / 2 用法或环境错误。
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

import yaml  # noqa: E402
from agent_framework.prompts import (  # noqa: E402
    PIN_ENV,
    PromptDoc,
    PromptError,
    PromptRegistry,
)

GOLDEN_PATH = REPO / "evals" / "golden" / "golden_v1.jsonl"
RUN_EVAL = REPO / "evals" / "scripts" / "w3" / "run_eval.py"
RELEASES_DIR = REPO / "prompts" / "releases"

# 规则基线的 alias。它出现时，A/B 的数字没有意义（见模块文档）。
HEURISTIC_ALIAS = "heuristic-keyword"

# judge_score 是 1–5 分制。0.2 分以内视为噪声：54 条样本下，一条从 4 分变 3 分
# 只让均分动 0.018，而"整体低 0.2"已经是值得回退的幅度。
JUDGE_SCORE_TOLERANCE = 0.2

# 54 条里差 1 条 = 1.85%。取 2% 是"至少差 2 条才算退化"。
SUCCESS_RATE_TOLERANCE = 0.02

# 场景内至少要有这么多 case，否则"适用场景"只是文件里的一行宣称。
MIN_SCENE_CASES = 3

# "judge 能不能分辨 rubric 差异"这道闸门。它不通过时结论是 `inconclusive`
# （仪器不行），而不是 `fail`（方案不行）——两者的处置方向完全相反。
MEASURABLE_GATE = "judge 能分辨 rubric 差异"


@dataclass(frozen=True, slots=True)
class Gate:
    """一道闸门。`detail` 必须能让人不动代码就判断该做什么。"""

    name: str
    passed: bool
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(slots=True)
class Verdict:
    kind: str  # pass / fail / inconclusive / initial
    gates: list[Gate] = field(default_factory=list)
    arms: dict[str, dict[str, Any]] = field(default_factory=dict)
    reason: str = ""

    @property
    def publishable(self) -> bool:
        return self.kind in {"pass", "initial"}


# --------------------------------------------------------------------------- #
# 场景 → golden 子集
# --------------------------------------------------------------------------- #


def load_cases(path: Path = GOLDEN_PATH) -> list[dict[str, Any]]:
    """读 golden。只取 `id` / `tags`，不构造完整 case——这里不需要跑它。"""

    cases: list[dict[str, Any]] = []

    for line in path.read_text("utf-8").splitlines():
        text = line.strip()

        if not text or text.startswith("//"):
            continue

        payload = json.loads(text)
        cases.append({"id": str(payload["id"]), "tags": list(payload.get("tags") or [])})

    return cases


def scene_cases(cases: list[dict[str, Any]], scene: str) -> list[dict[str, Any]]:
    """一个场景对应的 golden 子集。

    `judge` 是特例：裁判对**全部** case 生效，不存在"judge 子集"。给它套 tag
    过滤会让"场景内 3 条"这种数字看起来很严谨，实际什么都没测。
    """

    if scene == "judge":
        return list(cases)

    return [case for case in cases if scene in case["tags"]]


# --------------------------------------------------------------------------- #
# 结构闸门（不需要 API key，永远能跑）
# --------------------------------------------------------------------------- #


def structural_gates(
    registry: PromptRegistry,
    candidate: PromptDoc,
    baseline: PromptDoc | None,
    cases: list[dict[str, Any]],
) -> list[Gate]:
    gates: list[Gate] = []

    problems = registry.verify()
    gates.append(
        Gate(
            "registry.verify()",
            not problems,
            "目录关系一致" if not problems else "；".join(problems),
        )
    )

    if baseline is None:
        # 首版没有 baseline。此时 supersedes 必须是空的：写了却指不到任何东西，
        # 说明这份文件是从别处复制来的，版本号改了一半。
        gates.append(
            Gate(
                "supersedes 与 baseline 一致",
                candidate.supersedes is None,
                "首版，supersedes 为空"
                if candidate.supersedes is None
                else f"首版不该声明 supersedes，实际 {candidate.supersedes}",
            )
        )
        return gates

    gates.append(
        Gate(
            "supersedes 接得上 baseline",
            candidate.supersedes == baseline.ref,
            f"声明 {candidate.supersedes or '<空>'}，baseline 是 {baseline.ref}",
        )
    )

    # 场景扩张是另一类风险：改 citation 的措辞不该让它开始在 chat 生效。
    # 允许，但必须显式 `--allow-scene-change`，不能顺手带过去。
    same_scenes = set(candidate.scenes) == set(baseline.scenes)
    gates.append(
        Gate(
            "scenes 未静默扩张",
            same_scenes,
            f"candidate {list(candidate.scenes)} / baseline {list(baseline.scenes)}",
        )
    )

    missing = [scene for scene in candidate.scenes if not scene_cases(cases, scene)]
    gates.append(
        Gate(
            "每个声明场景都有 golden 支撑",
            not missing,
            f"缺 case 的场景：{missing}" if missing else "全部场景都有 case",
        )
    )

    return gates


# --------------------------------------------------------------------------- #
# 对照证据（需要真 judge）
# --------------------------------------------------------------------------- #


def run_arm(
    prompt_ref: str,
    *,
    live: bool,
    week: str,
    out_dir: Path,
    golden: Path = GOLDEN_PATH,
) -> dict[str, Any]:
    """在一根 pin 下跑一遍完整评测，读回那一臂的数字。

    用子进程而不是进程内调用：`PROMPT_PINS` 是进程级环境变量，
    进程内切两次会把 `DEFAULT_RUBRIC`（模块级单例）留在第一次的值上——
    那样两臂测的是同一份 rubric，A/B 变成自欺。
    """

    env = dict(os.environ)
    env[PIN_ENV] = prompt_ref
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(RUN_EVAL),
        "--week",
        week,
        "--judge",
        "--golden",
        str(golden),
        "--out-dir",
        str(out_dir),
    ]

    if live:
        cmd.append("--live")

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    payload_path = out_dir / f"{week}-eval.json"

    if not payload_path.is_file():
        return {
            "ok": False,
            "stderr": (proc.stderr or proc.stdout or "")[-800:],
            "exit_code": proc.returncode,
        }

    payload = json.loads(payload_path.read_text("utf-8"))
    quality = payload.get("quality") or {}

    return {
        "ok": True,
        "judge_score": (payload.get("judge") or {}).get("score"),
        "judge_alias": (payload.get("judge") or {}).get("alias"),
        "judge_samples": (payload.get("judge") or {}).get("samples"),
        "success_rate": quality.get("success_rate"),
        "cases": (payload.get("golden") or {}).get("total"),
        "prompts_digest": (payload.get("prompts") or {}).get("digest"),
        "report": str(payload_path),
    }


def comparison_gates(arms: dict[str, dict[str, Any]]) -> list[Gate]:
    """两臂对照。任何一条不成立，结论就不是 pass。"""

    candidate = arms.get("candidate") or {}
    baseline = arms.get("baseline") or {}

    if not candidate.get("ok") or not baseline.get("ok"):
        broken = [name for name, arm in arms.items() if not arm.get("ok")]
        return [Gate("两臂都跑通", False, f"失败的一臂：{broken}")]

    gates: list[Gate] = []

    # 样本量不一致就不可比。这条最容易漏：`--only` 或 golden 改动会让两臂
    # 在不同题数上算均值，数字看起来正常，结论完全无效。
    same_cases = candidate.get("cases") == baseline.get("cases")
    gates.append(
        Gate(
            "两臂样本量一致",
            same_cases,
            f"candidate {candidate.get('cases')} 条 / baseline {baseline.get('cases')} 条",
        )
    )

    alias = candidate.get("judge_alias")

    if alias == HEURISTIC_ALIAS:
        # 规则基线不读 rubric：数字相同不代表"没影响"，只代表"测不到"。
        # 放在这里而不是提前 return，是为了让报告同时展示"结构过了、证据没拿到"。
        gates.append(
            Gate(
                MEASURABLE_GATE,
                False,
                f"judge={alias} 是规则基线，按关键词/长度打分，不读 rubric；"
                "两臂数字必然相同，A/B 无意义。要拿证据请用 --live",
            )
        )
        return gates

    cand_score = candidate.get("judge_score")
    base_score = baseline.get("judge_score")

    if cand_score is None or base_score is None:
        gates.append(
            Gate(
                "judge 均分可读",
                False,
                f"candidate {cand_score} / baseline {base_score}（某臂没评成，"
                "先看解析失败率，别急着调阈值）",
            )
        )
    else:
        delta = float(cand_score) - float(base_score)
        gates.append(
            Gate(
                f"judge_score 未退化（容差 {JUDGE_SCORE_TOLERANCE}）",
                delta >= -JUDGE_SCORE_TOLERANCE,
                f"{float(base_score):.3f} → {float(cand_score):.3f}（Δ{delta:+.3f}）",
            )
        )

    cand_rate = candidate.get("success_rate")
    base_rate = baseline.get("success_rate")

    if cand_rate is not None and base_rate is not None:
        delta_rate = float(cand_rate) - float(base_rate)
        gates.append(
            Gate(
                f"success_rate 未退化（容差 {SUCCESS_RATE_TOLERANCE:.0%}）",
                delta_rate >= -SUCCESS_RATE_TOLERANCE,
                f"{float(base_rate):.2%} → {float(cand_rate):.2%}（Δ{delta_rate:+.2%}）",
            )
        )

    return gates


def decide(structural: list[Gate], comparison: list[Gate], *, has_baseline: bool) -> Verdict:
    """把闸门结果翻成结论。四种结论，各自的处置完全不同。"""

    gates = structural + comparison

    if not all(gate.passed for gate in structural):
        return Verdict(kind="fail", gates=gates, reason="结构闸门未过，A/B 数字不用看")

    if not has_baseline:
        return Verdict(
            kind="initial",
            gates=gates,
            reason="首版：无 baseline 可对照，结论只覆盖结构一致性",
        )

    if not comparison:
        return Verdict(kind="inconclusive", gates=gates, reason="没跑对照（缺 --live）")

    if not all(gate.passed for gate in comparison):
        # 区分"证伪"与"证不出来"：前者该改 prompt，后者该换仪器。
        unmet = [gate for gate in comparison if not gate.passed]
        measurable = not any(gate.name == MEASURABLE_GATE for gate in unmet)
        return Verdict(
            kind="fail" if measurable else "inconclusive",
            gates=gates,
            reason="；".join(gate.name for gate in unmet),
        )

    return Verdict(kind="pass", gates=gates, reason="结构与对照均通过")


# --------------------------------------------------------------------------- #
# 台账
# --------------------------------------------------------------------------- #


def release_path(prompt_id: str, week: str, root: Path | None = None) -> Path:
    return (root or RELEASES_DIR) / f"{week}-{prompt_id}.yaml"


def build_release(
    *,
    week: str,
    candidate: PromptDoc,
    baseline: PromptDoc | None,
    verdict: Verdict,
    golden: Path,
    golden_digest: str,
    scene_count: int,
) -> dict[str, Any]:
    """一条带外键的记录，不是一段散文。

    四个外键（golden / judge / rubric / cases）缺任何一个，这些数字就只能
    跟"想起来的那次"比，而不是跟一份可复现的报告比。
    """

    arms = verdict.arms

    return {
        "week": week,
        "promoted_at": datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
        "prompt": candidate.id,
        # 回滚目标。没有这个字段，`supersedes` 就是回滚时唯一的线索，
        # 而它写在资产文件里——台账要能独立回答"退回哪一版"。
        "from": baseline.ref if baseline else None,
        "to": candidate.pinned_ref,
        "scenes": list(candidate.scenes),
        "verdict": verdict.kind,
        "reason": verdict.reason,
        "evidence": {
            "golden": {
                "path": _rel(golden),
                "sha256": golden_digest,
                "cases": scene_count,
            },
            "judge": {
                # 首版与"没跑对照"两种情况 alias 都是 None。`measured` 把
                # "没测" 与 "测了但裁判是规则基线" 分开——后者不该出现在这里，
                # 但万一出现了，读者要能一眼看出。
                "measured": bool(arms),
                "alias": (arms.get("candidate") or {}).get("judge_alias"),
                "samples": (arms.get("candidate") or {}).get("judge_samples"),
            },
            "rubric": {"ref": candidate.ref, "digest": candidate.digest},
            "arms": {
                name: {
                    key: arm.get(key)
                    for key in ("judge_score", "success_rate", "cases", "prompts_digest")
                }
                for name, arm in arms.items()
            },
            "gates": [gate.as_dict() for gate in verdict.gates],
        },
    }


def write_release(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# 由 evals/scripts/w12/prompt_promote.py 生成，不要手改。\n"
        "# 回滚时连同本文件一起看：只回退 version 而不知道当时为什么接受，\n"
        "# 等于把同一个坑再踩一次。\n"
    )
    path.write_text(
        header + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        "utf-8",
    )


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #


def _digest(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _rel(path: Path) -> str:
    """台账里写相对路径，仓库外写绝对路径（`--golden` 可能指到别处）。"""

    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def _current_week() -> str:
    today = datetime.now(UTC).astimezone().isocalendar()

    return f"{today.year}-W{today.week:02d}"


def _print_gates(title: str, gates: list[Gate]) -> None:
    print(f"\n{title}")

    for gate in gates or [Gate("（无）", True, "没有可执行的闸门")]:
        mark = "✓" if gate.passed else "✗"
        print(f"  {mark} {gate.name}：{gate.detail}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="prompt 发布闸门（结构 + 对照 + 台账）")
    parser.add_argument("--id", required=True, help="prompt id，如 judge.answer-quality")
    parser.add_argument("--version", required=True, help="候选版本号，如 w4-v2")
    parser.add_argument("--baseline", default=None, help="对照版本号（省略=首版）")
    parser.add_argument("--week", default=None, help="台账期号，默认当前 ISO 周")
    parser.add_argument("--golden", default=str(GOLDEN_PATH))
    parser.add_argument("--live", action="store_true", help="跑在线 A/B（需 key）")
    parser.add_argument(
        "--write",
        action="store_true",
        help="落盘台账。默认不写：发布是有副作用的动作，必须显式",
    )
    parser.add_argument("--dry-run", action="store_true", help="只体检（默认行为，保留以示意）")
    parser.add_argument(
        "--releases-dir",
        default=None,
        help="台账目录（默认 prompts/releases）。演练时指到临时目录，别污染真台账",
    )
    parser.add_argument(
        "--allow-inconclusive",
        action="store_true",
        help="允许在'证据不足以判定'时发布（台账会永久标注 inconclusive）",
    )
    parser.add_argument(
        "--allow-scene-change",
        action="store_true",
        help="允许候选版扩张/收缩 scenes（默认视为风险）",
    )
    args = parser.parse_args(argv)

    week = args.week or _current_week()
    golden = Path(args.golden)
    cases = load_cases(golden)

    try:
        registry = PromptRegistry()
    except PromptError as exc:
        print(f"✗ 读不到 prompt 资产：{exc}", file=sys.stderr)
        return 2

    try:
        candidate = registry.get(args.id, args.version)
    except PromptError as exc:
        print(f"✗ 候选版本不存在：{exc}", file=sys.stderr)
        return 2

    baseline: PromptDoc | None = None

    if args.baseline:
        try:
            baseline = registry.get(args.id, args.baseline)
        except PromptError as exc:
            print(f"✗ baseline 不存在：{exc}", file=sys.stderr)
            return 2

    print(f"candidate：{candidate.pinned_ref}")
    print(f"baseline ：{baseline.pinned_ref if baseline else '（首版，无对照）'}")

    structural = structural_gates(registry, candidate, baseline, cases)

    if args.allow_scene_change:
        # 显式放行也要留痕：台账里会写着"当时是有人同意过的"，
        # 而不是三个月后看不出这次扩张是不是手滑。
        structural = [
            Gate(gate.name, True, f"{gate.detail}（已显式允许）")
            if gate.name == "scenes 未静默扩张"
            else gate
            for gate in structural
        ]

    scene_count = min((len(scene_cases(cases, scene)) for scene in candidate.scenes), default=0)
    enough = scene_count >= MIN_SCENE_CASES
    structural.append(
        Gate(
            f"场景内 case ≥ {MIN_SCENE_CASES}",
            enough,
            f"最少的场景有 {scene_count} 条",
        )
    )

    verdict = decide(structural, [], has_baseline=baseline is not None)
    arms: dict[str, dict[str, Any]] = {}
    comparison: list[Gate] = []

    # 结构不过就不浪费 token 跑 A/B：数字再好也发布不了。
    if verdict.kind != "fail" and baseline is not None:
        if not args.live:
            print("\n未加 --live：跳过对照。离线 judge 是规则基线，A/B 无意义。")
        else:
            print("\n运行对照（子进程 + PROMPT_PINS，两臂各一遍）…")
            workdir = REPO / ".prompt-ab" / week
            arms["candidate"] = run_arm(
                candidate.ref, live=True, week=f"{week}-cand", out_dir=workdir
            )
            arms["baseline"] = run_arm(
                baseline.ref, live=True, week=f"{week}-base", out_dir=workdir
            )
            comparison = comparison_gates(arms)
            verdict = decide(structural, comparison, has_baseline=True)

    verdict.arms = arms or verdict.arms
    _print_gates("结构闸门", structural)
    _print_gates("对照证据", comparison)

    print(f"\n结论：{verdict.kind}（{verdict.reason}）")

    if verdict.kind == "inconclusive" and not args.allow_inconclusive:
        print(
            "\n✗ 证据不足以判定，拒绝发布。加法：\n"
            "  · 用 --live 跑真 judge（规则基线量不到 rubric 差异）；\n"
            "  · 或者确认这次只是格式/文案改动，加 --allow-inconclusive 并在台账留痕。"
        )
        return 1

    if not verdict.publishable and verdict.kind != "inconclusive":
        return 1

    payload = build_release(
        week=week,
        candidate=candidate,
        baseline=baseline,
        verdict=verdict,
        golden=golden,
        golden_digest=_digest(golden),
        scene_count=scene_count,
    )

    if args.dry_run or not args.write:
        print("\n（未加 --write：只打印，不写台账）")
        print(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False)[:1200])
        return 0

    path = release_path(candidate.id, week, Path(args.releases_dir) if args.releases_dir else None)
    write_release(payload, path)
    print(f"\n已写入 {_rel(path)}")
    print(
        "下一步：撤掉该版本的 pin（不设 PROMPT_PINS 即生效最高版），"
        "再跑 make prompt-lineage 重生成台账。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
