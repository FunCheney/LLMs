"""批量 runner 的行为测试（W3 D3 / Gate 3、4、5）。

三条必须证明的事，缺一条整套评测就不可信：

1. **一条失败不中断整批**（Gate 5）——反例是"一条 502 毁掉整晚评测"；
2. **温度钉死 0**（Gate 4）——反例是"两次跑出两个数，无法复现"；
3. **离线结果不写进 quality**（ADR-W3-01 D2）——反例是"夹具回放的 100% 被当成质量结论"。

进程内测 `evaluate`/`snapshot`，子进程测退出码（退出码才是 CI 的判据）。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_framework.llm.client import ChatOutcome
from agent_framework.llm.types import FinishReason, LLMResponse, Message, Usage

REPO_ROOT = Path(__file__).resolve().parents[4]
SCRIPTS = REPO_ROOT / "evals" / "scripts"


from evals.metrics import CaseStatus  # noqa: E402
from evals.scripts.w1.bench_baseline import LogCapture  # noqa: E402
from evals.scripts.w3 import run_eval  # noqa: E402

GOLDEN = REPO_ROOT / "evals" / "golden" / "golden_v1.jsonl"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "evals/scripts/w3/run_eval.py", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=300,
    )


# --------------------------------------------------------------------------- #
# 子进程：退出码
# --------------------------------------------------------------------------- #


def test_offline_eval_exits_zero() -> None:
    result = _run("--no-write")

    assert result.returncode == 0, result.stderr
    assert "success_rate 100.0%" in result.stdout


def test_single_failure_does_not_abort_batch() -> None:
    """改坏一条判据：它必须红，其余照跑，退出码非 0。"""

    result = _run("--no-write", "--break-case", "gold-c03")

    assert result.returncode == 1
    assert "gold-c03" in result.stdout
    # 数据集 54 条，默认跑 50 条 regression（4 条 holdout 隔离）。
    # 总数仍是 50 说明没有在第一条失败处退出。
    assert "50 条" in result.stdout
    # 不写死 passed 的条数：数据集构成一变（4 条 adversarial 恒 skipped）
    # 具体数字就会变，而本测试要证明的只是"一条失败、其余照跑"。
    assert "failed 1" in result.stdout


def test_only_filter_runs_selected_case() -> None:
    result = _run("--no-write", "--only", "gold-t01")

    assert result.returncode == 0
    assert "1 条" in result.stdout


def test_unknown_only_id_exits_two() -> None:
    """输入问题用 2（环境/参数），不要和"评测失败"的 1 混起来。"""

    assert _run("--no-write", "--only", "gold-不存在").returncode == 2


# --------------------------------------------------------------------------- #
# 进程内：温度钉死与观测
# --------------------------------------------------------------------------- #


class _RecordingGateway:
    """只记录 call 并返回固定响应的假网关。"""

    def __init__(self) -> None:
        self.calls: list[object] = []

    async def chat(self, call: object) -> ChatOutcome:
        self.calls.append(call)
        return ChatOutcome(
            response=LLMResponse(
                message=Message(role="assistant", content="MCP 相关回答"),
                finish_reason=FinishReason.STOP,
                usage=Usage(input_tokens=5, output_tokens=2),
            ),
            alias="fixture",
        )


async def test_temperature_is_forced_to_zero() -> None:
    """case 里没写温度时也必须注入 0，否则默认值漂移没人发现。"""

    case = run_eval._build_case(
        {
            "id": "gold-c01",
            "kind": "chat",
            "difficulty": 1,
            "tags": ["chat"],
            "task": "chat",
            "messages": [{"role": "user", "content": "hi"}],
            "expect": {"finish_reason": "stop"},
        }
    )
    gateway = _RecordingGateway()
    capture = LogCapture()

    await run_eval.evaluate(case, gateway, capture, case.expect, alias="fixture")

    call = gateway.calls[0]
    assert call.opts == {"temperature": 0}
    assert call.model == "fixture"


async def test_passed_case_has_no_failure_categories() -> None:
    case = run_eval._build_case(
        {
            "id": "gold-c01",
            "kind": "chat",
            "difficulty": 1,
            "tags": ["chat"],
            "messages": [{"role": "user", "content": "hi"}],
            "expect": {"text_contains": ["MCP"]},
        }
    )
    gateway = _RecordingGateway()

    # W4 起 `evaluate` 返回 (EvalResult, JudgeResult|None)：judge 结果与指标分开走
    result, judged = await run_eval.evaluate(
        case, gateway, LogCapture(), case.expect, alias="fixture"
    )

    assert judged is None
    assert result.status is CaseStatus.PASSED
    assert result.categories == ()


# --------------------------------------------------------------------------- #
# 落盘结构
# --------------------------------------------------------------------------- #


def _results() -> list:
    return [
        _eval_result("a", CaseStatus.PASSED, latency=100.0, cost=0.002),
        _eval_result("b", CaseStatus.FAILED, latency=200.0, cost=0.004, categories=("format",)),
        _eval_result("c", CaseStatus.SKIPPED),
    ]


def _eval_result(
    case_id: str,
    status: CaseStatus,
    *,
    latency: float | None = None,
    cost: float | None = None,
    categories: tuple[str, ...] = (),
) -> object:
    from evals.metrics import CaseMetrics, EvalResult

    return EvalResult(
        case_id=case_id,
        status=status,
        tags=("tag",),
        metrics=CaseMetrics(latency_ms=latency, cost=cost, currency="CNY"),
        categories=categories,
    )


def test_offline_snapshot_keeps_quality_null() -> None:
    """离线跑通 ≠ 系统好：quality 必须是 null，数字进 pipeline。"""

    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
    )

    assert payload["quality"]["success_rate"] is None
    assert payload["quality"]["judge_score"] is None
    assert payload["quality"]["status"] == "pending-online"
    assert payload["pipeline"]["total"] == 3
    assert payload["pipeline"]["skipped"] == 1


def test_online_snapshot_writes_quality_block() -> None:
    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="online",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
    )

    assert payload["quality"]["success_rate"] == pytest.approx(0.5)
    assert "pipeline" not in payload


def test_snapshot_keeps_failure_categories() -> None:
    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
    )

    assert payload["failures"] == {"format": 1}
    assert payload["cases"][1]["categories"] == ["format"]


def test_snapshot_metrics_are_json_serializable() -> None:
    """slots dataclass 不是 dict，直接用 `__dict__` 会在落盘时炸。"""

    import json

    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
    )

    json.dumps(payload, ensure_ascii=False)


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #


def test_markdown_has_four_blocks_and_offline_disclaimer() -> None:
    from evals.metrics import aggregate

    results = _results()
    text = run_eval.render_markdown(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_digest="deadbeef",
    )

    for heading in ("## 1. 分层指标", "## 2. 难度与标签分布", "## 3. 趋势", "## 4. 失败分类"):
        assert heading in text

    assert "离线档声明" in text
    assert "judge_score（1–5）" in text
    assert "null（未开 judge）" in text
    assert "faithfulness" in text


# --------------------------------------------------------------------------- #
# prompt 资产入报告（W12）：一期数字必须能回答"测的是哪版模板"
# --------------------------------------------------------------------------- #


def test_snapshot_records_which_prompt_assets_were_under_test() -> None:
    from evals.metrics import aggregate

    results = _results()
    prompts = {
        "digest": "109a7f8452c4",
        "active": {"judge.answer-quality": "judge.answer-quality@w4-v1#6408c1bf7bb6"},
        "pinned": [],
        "scenes": {"judge": ["judge.answer-quality@w4-v1"]},
    }
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
        prompts=prompts,
    )

    assert payload["prompts"]["active"]["judge.answer-quality"].endswith("#6408c1bf7bb6")


def test_missing_assets_are_null_not_an_empty_table() -> None:
    """`{}` 会被读成"确实没有 prompt"，`null` 才是"这份报告没登记"。

    两者在排查时指向完全不同的方向：前者要查"资产怎么没了"，
    后者要查"这个部署有没有装资产"。
    """

    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
        prompts=None,
    )

    assert payload["prompts"] is None


def test_markdown_flags_a_pinned_rollback() -> None:
    """回滚期间的低分是"按了回滚键"，不是"prompt 变差"。报告必须写出来。"""

    from evals.metrics import aggregate

    results = _results()
    prompts = {
        "digest": "deadbeefcafe",
        "active": {"judge.answer-quality": "judge.answer-quality@w4-v0#1111111111"},
        "pinned": ["judge.answer-quality"],
        "scenes": {"judge": ["judge.answer-quality@w4-v0"]},
    }
    text = run_eval.render_markdown(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_digest="deadbeef",
        prompts=prompts,
    )

    assert "pin 回滚状态" in text
    assert "deadbeefcafe" in text


def test_prompt_digest_changes_when_a_version_is_republished_with_new_content() -> None:
    """版本号相同、指纹不同，也必须算出不同的合成指纹。

    否则"同一版本被复用"这件事在趋势图上完全看不出来——而它正是
    两周分数不可比的典型原因。
    """

    first = run_eval.prompt_digest({"p": "p@v1#aaaaaaaaaaaa"})
    second = run_eval.prompt_digest({"p": "p@v1#bbbbbbbbbbbb"})

    assert first != second


# --------------------------------------------------------------------------- #
# P0 · run manifest 与 holdout 隔离
# --------------------------------------------------------------------------- #


def _p0_manifest(
    *,
    golden_digest: str = "deadbeef",
    prompts: dict[str, Any] | None = None,
    include_holdout: bool = False,
) -> dict[str, Any]:
    cases = run_eval.load_cases(GOLDEN)
    selected = [case for case in cases if include_holdout or case.split != "holdout"]

    return run_eval.build_manifest(
        golden_path=GOLDEN,
        golden_digest=golden_digest,
        all_cases=cases,
        cases=selected,
        mode="offline",
        judged_alias=None,
        prompts=prompts,
        include_holdout=include_holdout,
    )


def test_snapshot_without_manifest_stays_readable() -> None:
    """旧报告与旧调用不传 manifest 时不能崩——P0 的向后兼容红线。"""

    from evals.metrics import aggregate

    results = _results()
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
    )

    assert payload["manifest"] is None
    assert payload["golden"]["total"] == len(results)


def test_snapshot_records_manifest_as_first_class_field() -> None:
    from evals.metrics import aggregate

    results = _results()
    manifest = {"schema": "run-manifest/v1", "fingerprint": "abc123"}
    payload = run_eval.snapshot(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_path=GOLDEN,
        golden_digest="deadbeef",
        manifest=manifest,
    )

    assert payload["manifest"] == manifest


def test_build_manifest_is_byte_stable_across_calls() -> None:
    """同一套输入两次运行，manifest 必须逐字节相同；里面绝不能有时间戳。"""

    first = _p0_manifest()
    second = _p0_manifest()

    assert first == second
    assert first["dataset"]["total"] == 54
    assert first["dataset"]["evaluated"] == 50
    assert first["dataset"]["holdout_excluded"] == 4
    assert first["schema"] == "run-manifest/v1"


def test_manifest_fingerprint_tracks_dataset_and_prompts() -> None:
    """数据集或 prompt 换了，指纹必须换——否则两期分数还是会被当成可比。"""

    base = _p0_manifest()

    assert _p0_manifest(golden_digest="cafebabe")["fingerprint"] != base["fingerprint"]

    prompts = {"digest": "aaaaaaaaaaaa", "active": {}, "pinned": [], "scenes": {}}

    assert _p0_manifest(prompts=prompts)["fingerprint"] != base["fingerprint"]


def test_case_without_split_defaults_to_regression(tmp_path: Path) -> None:
    """旧数据集不补 split 也能跑，缺省不能是 holdout（否则整批被静默排除）。"""

    path = tmp_path / "legacy.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "gold-c01",
                "kind": "chat",
                "difficulty": 1,
                "tags": ["chat"],
                "source": "handwritten",
                "task": "chat",
                "model": "fixture",
                "online_model": "qwen3.8-flash",
                "messages": [{"role": "user", "content": "MCP 是什么？"}],
                "expect": {"text_contains": ["MCP"]},
            },
            ensure_ascii=False,
        ),
        "utf-8",
    )

    cases = run_eval.load_cases(path)

    assert len(cases) == 1
    assert cases[0].split == "regression"


def test_default_run_excludes_holdout(tmp_path: Path) -> None:
    """验收：holdout 在 make eval 的默认路径里不出现。"""

    out = tmp_path / "default"
    result = _run("--week", "2026-W50-P0", "--out-dir", str(out))

    assert result.returncode == 0, result.stdout + result.stderr

    manifest = json.loads((out / "2026-W50-P0-manifest.json").read_text("utf-8"))

    assert manifest["dataset"]["evaluated"] == 50
    assert manifest["dataset"]["holdout_excluded"] == 4
    assert manifest["config"]["include_holdout"] is False


def test_include_holdout_runs_full_dataset(tmp_path: Path) -> None:
    out = tmp_path / "all"
    result = _run("--week", "2026-W50-P0", "--out-dir", str(out), "--include-holdout")

    assert result.returncode == 0, result.stdout + result.stderr

    manifest = json.loads((out / "2026-W50-P0-manifest.json").read_text("utf-8"))

    assert manifest["dataset"]["evaluated"] == 54
    assert manifest["dataset"]["holdout_excluded"] == 0
    assert manifest["config"]["include_holdout"] is True


def test_markdown_shows_manifest_fingerprint() -> None:
    from evals.metrics import aggregate

    results = _results()
    manifest = _p0_manifest()
    text = run_eval.render_markdown(
        results,
        aggregate(results),
        mode="offline",
        week="2026-W46",
        golden_digest="deadbeef",
        manifest=manifest,
    )

    assert "run manifest" in text
    assert manifest["fingerprint"] in text
    assert "holdout 排除 4 条" in text
