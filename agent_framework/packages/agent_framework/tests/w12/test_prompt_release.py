"""Prompt 发布闸门（W12 D3）：结构、对照、结论三分。

这组测试守的核心是一条：**"测不出差异"不等于"改动无害"**。

离线 judge 是规则基线（关键词 + 长度），它不读 rubric。如果 A/B 在这种仪器下
报"两臂分数相同 → 通过"，整个发布流程就变成了一道形式主义的手续：
每次都能过，每次都什么也没验证。所以下面用 `heuristic-keyword` 明确断言
`inconclusive`，而不是 `pass`。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from agent_framework.prompts import PromptDoc  # noqa: E402

from evals.scripts.w12.prompt_promote import (  # noqa: E402
    Gate,
    build_release,
    comparison_gates,
    decide,
    release_path,
    scene_cases,
)

CASES: list[dict[str, Any]] = [
    {"id": "gold-c01", "tags": ["chat", "mcp"]},
    {"id": "gold-c02", "tags": ["chat"]},
    {"id": "gold-c03", "tags": ["cost"]},
]


def _doc(version: str = "w4-v1", **overrides: Any) -> PromptDoc:
    fields: dict[str, Any] = {
        "id": "judge.answer-quality",
        "version": version,
        "scenes": ("judge",),
        "owner": "evals",
        "changelog": "",
        "supersedes": None,
        "path": Path("prompts/judge/x.md"),
        "digest": "0123456789ab",
        "spec": {},
        "body": "",
    }
    fields.update(overrides)
    return PromptDoc(**fields)


def _arm(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": True,
        "judge_score": 4.0,
        "judge_alias": "deepseek-flash",
        "judge_samples": 54,
        "success_rate": 0.94,
        "cases": 54,
        "prompts_digest": "aaaaaaaaaaaa",
    }
    payload.update(overrides)
    return payload


# --------------------------------------------------------------------------- #
# 场景 → golden 子集
# --------------------------------------------------------------------------- #


def test_judge_scene_uses_the_whole_golden_set() -> None:
    """裁判对全部 case 生效。给它套 tag 过滤会造出"3 条子集"的假严谨。"""

    assert len(scene_cases(CASES, "judge")) == 3


def test_other_scenes_select_by_tag() -> None:
    assert [case["id"] for case in scene_cases(CASES, "chat")] == ["gold-c01", "gold-c02"]
    assert scene_cases(CASES, "citation") == []


# --------------------------------------------------------------------------- #
# 对照：三种"看起来通过"的失效
# --------------------------------------------------------------------------- #


def test_rule_based_judge_makes_the_comparison_inconclusive() -> None:
    """规则基线两臂分数必然相同——这不是"没影响"，是"量不到"。"""

    gates = comparison_gates(
        {
            "candidate": _arm(judge_score=3.42, judge_alias="heuristic-keyword"),
            "baseline": _arm(judge_score=3.42, judge_alias="heuristic-keyword"),
        }
    )

    assert not all(gate.passed for gate in gates)
    assert any("规则基线" in gate.detail for gate in gates)


def test_inconclusive_is_not_reported_as_fail() -> None:
    """仪器不行 → 换仪器；方案不行 → 改方案。两者混为一谈会让人改错东西。"""

    comparison = comparison_gates(
        {
            "candidate": _arm(judge_alias="heuristic-keyword"),
            "baseline": _arm(judge_alias="heuristic-keyword"),
        }
    )

    verdict = decide([Gate("registry.verify()", True, "ok")], comparison, has_baseline=True)

    assert verdict.kind == "inconclusive"
    assert verdict.publishable is False


def test_sample_size_mismatch_voids_the_comparison() -> None:
    """两臂跑在不同题数上，均值不可比——而数字本身看起来完全正常。"""

    gates = comparison_gates({"candidate": _arm(cases=54), "baseline": _arm(cases=12)})

    assert any("样本量" in gate.name and not gate.passed for gate in gates)


def test_judge_score_regression_beyond_tolerance_fails() -> None:
    gates = comparison_gates(
        {"candidate": _arm(judge_score=3.5), "baseline": _arm(judge_score=4.1)}
    )

    assert any("judge_score" in gate.name and not gate.passed for gate in gates)


def test_small_judge_score_noise_passes() -> None:
    """54 条样本下 0.1 分的抖动是噪声，不该让发布卡在门口。"""

    gates = comparison_gates(
        {"candidate": _arm(judge_score=3.95), "baseline": _arm(judge_score=4.0)}
    )

    assert all(gate.passed for gate in gates)


# --------------------------------------------------------------------------- #
# 结论与台账
# --------------------------------------------------------------------------- #


def test_first_release_needs_no_baseline() -> None:
    verdict = decide([Gate("registry.verify()", True, "ok")], [], has_baseline=False)

    assert verdict.kind == "initial"
    assert verdict.publishable is True


def test_structural_failure_short_circuits_before_any_tokens_are_spent() -> None:
    verdict = decide(
        [Gate("supersedes 接得上 baseline", False, "声明为空")],
        [],
        has_baseline=True,
    )

    assert verdict.kind == "fail"
    assert verdict.publishable is False


def test_release_path_is_week_prefixed() -> None:
    assert release_path("judge.answer-quality", "2026-W49").name == (
        "2026-W49-judge.answer-quality.yaml"
    )


def test_release_carries_four_foreign_keys() -> None:
    """换题/换模型/换 rubric/换样本量，任一变了数字就不可比。"""

    verdict = decide([Gate("registry.verify()", True, "ok")], [], has_baseline=False)
    payload = build_release(
        week="2026-W49",
        candidate=_doc("w4-v2", supersedes="judge.answer-quality@w4-v1"),
        baseline=_doc("w4-v1"),
        verdict=verdict,
        golden=REPO / "evals" / "golden" / "golden_v1.jsonl",
        golden_digest="e7cb711a9d32",
        scene_count=54,
    )
    evidence = payload["evidence"]

    assert evidence["golden"]["sha256"] == "e7cb711a9d32"
    assert evidence["judge"]["measured"] is False
    assert evidence["rubric"]["digest"] == "0123456789ab"
    assert evidence["golden"]["cases"] == 54
    # 回滚目标必须在台账里，不能只靠资产文件的 supersedes
    assert payload["from"] == "judge.answer-quality@w4-v1"
    assert payload["to"] == "judge.answer-quality@w4-v2#0123456789ab"
