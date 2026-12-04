"""Prompt 血缘台账（W12 D4）：只读数据，不读记忆。

三条断言对应三种"台账看起来对、实际上骗人"的失效：

1. 回滚目标退回到错误的版本（跳版、或把 supersedes 当成回滚点）；
2. 台账指向的版本文件已被删（历史 trace 再也反查不到）；
3. `--check` 因为生成时间每次都变而永远红，于是没人再信它。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from agent_framework.prompts import PromptRegistry, fingerprint  # noqa: E402

from evals.scripts.w12.prompt_lineage import (  # noqa: E402
    Release,
    _body,
    collect_problems,
    collect_untracked,
    render,
    rollback_target,
)


def _write(root: Path, name: str, **overrides: Any) -> Path:
    meta: dict[str, Any] = {
        "id": "judge.answer-quality",
        "version": "w4-v1",
        "scenes": ["judge"],
        "supersedes": "",
        "owner": "evals",
        "changelog": "初版",
    }
    meta.update(overrides)
    body = "正文"
    meta["sha256"] = fingerprint(meta, body)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + "---\n" + body,
        "utf-8",
    )
    return path


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    (tmp_path / "README.md").write_text("# prompts\n", "utf-8")
    return tmp_path


def _release(**overrides: Any) -> Release:
    payload: dict[str, Any] = {
        "week": "2026-W49",
        "prompt": "judge.answer-quality",
        "from_ref": "judge.answer-quality@w4-v1",
        "to_ref": "judge.answer-quality@w4-v2#abc123",
        "verdict": "pass",
    }
    payload.update(overrides)
    return Release(**payload)


# --------------------------------------------------------------------------- #
# 回滚目标
# --------------------------------------------------------------------------- #


def test_release_from_wins_over_supersedes(root: Path) -> None:
    """release 的 `from` 才是真的回滚点：`supersedes` 可能跳过中间版。"""

    _write(
        root / "a",
        "judge.answer-quality@v3.md",
        version="v3",
        supersedes="judge.answer-quality@v1",
    )
    doc = PromptRegistry(root).get("judge.answer-quality")

    target = rollback_target(
        "judge.answer-quality",
        doc,
        [_release(prompt="judge.answer-quality", from_ref="judge.answer-quality@v2")],
    )

    assert target == "judge.answer-quality@v2"


def test_supersedes_is_the_fallback_when_no_release_exists(root: Path) -> None:
    _write(
        root / "a",
        "judge.answer-quality@v2.md",
        version="v2",
        supersedes="judge.answer-quality@v1",
    )
    doc = PromptRegistry(root).get("judge.answer-quality")

    assert rollback_target("judge.answer-quality", doc, []) == "judge.answer-quality@v1"


def test_first_release_has_no_rollback_target(root: Path) -> None:
    _write(root / "a", "judge.answer-quality@v1.md")
    doc = PromptRegistry(root).get("judge.answer-quality")

    assert rollback_target("judge.answer-quality", doc, []) == ""


# --------------------------------------------------------------------------- #
# 台账内容
# --------------------------------------------------------------------------- #


def test_render_shows_version_digest_and_rollback_command(root: Path) -> None:
    _write(root / "a", "judge.answer-quality@v1.md", version="v1")
    _write(
        root / "a",
        "judge.answer-quality@v2.md",
        version="v2",
        supersedes="judge.answer-quality@v1",
    )
    registry = PromptRegistry(root)
    doc = registry.get("judge.answer-quality")

    text = render(
        registry,
        [_release(from_ref="judge.answer-quality@v1", to_ref=f"{doc.ref}#{doc.digest}")],
        {},
    )

    assert "`v2`" in text
    assert doc.digest in text
    # 回滚命令要能直接粘贴，而不是"参见文档第 3 节"
    assert "PROMPT_PINS=judge.answer-quality@v1 make run-eval-judge" in text


def test_render_flags_a_pinned_rollback(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(root / "a", "judge.answer-quality@v1.md", version="v1")
    _write(
        root / "a",
        "judge.answer-quality@v2.md",
        version="v2",
        supersedes="judge.answer-quality@v1",
    )
    monkeypatch.setenv("PROMPT_PINS", "judge.answer-quality@v1")

    text = render(PromptRegistry(root), [], {})

    assert "回滚中" in text


# --------------------------------------------------------------------------- #
# 一致性问题
# --------------------------------------------------------------------------- #


def test_release_pointing_at_a_deleted_version_is_an_error(root: Path) -> None:
    """prompt 只能 retire，不能删。删了之后三个月前那条 trace 就反查不到。"""

    _write(root / "a", "judge.answer-quality@v1.md")
    registry = PromptRegistry(root)

    problems = collect_problems(registry, [_release(to_ref="judge.answer-quality@v9#deadbeef")], {})

    assert problems
    assert "没有这个版本" in problems[0]


def test_versions_without_a_release_record_are_reported_but_soft(root: Path) -> None:
    _write(root / "a", "judge.answer-quality@v1.md")
    registry = PromptRegistry(root)

    untracked = collect_untracked(registry, [])

    assert untracked
    assert "没有 release 记录" in untracked[0]


def test_tracked_version_is_not_reported(root: Path) -> None:
    _write(root / "a", "judge.answer-quality@v1.md")
    registry = PromptRegistry(root)
    doc = registry.get("judge.answer-quality")

    assert collect_untracked(registry, [_release(to_ref=f"{doc.ref}#{doc.digest}")]) == []


# --------------------------------------------------------------------------- #
# --check
# --------------------------------------------------------------------------- #


def test_check_ignores_the_generated_at_line() -> None:
    """生成时间每次都变。把它算进差异，CI 会永远红，然后所有人学会忽略红叉。"""

    first = "> 由 `evals/scripts/w12/prompt_lineage.py` 生成于 2026-12-01\n正文"
    second = "> 由 `evals/scripts/w12/prompt_lineage.py` 生成于 2026-12-09\n正文"

    assert _body(first) == _body(second)


def test_check_still_detects_real_drift() -> None:
    first = "> 由 `evals/scripts/w12/prompt_lineage.py` 生成于 2026-12-01\n| v1 |"
    second = "> 由 `evals/scripts/w12/prompt_lineage.py` 生成于 2026-12-01\n| v2 |"

    assert _body(first) != _body(second)


def test_repo_ledger_is_up_to_date() -> None:
    """仓库里的 LINEAGE.md 必须与当前资产一致——否则它就是在骗人。"""

    from evals.scripts.w12.prompt_lineage import (
        LEDGER,
        eval_index,
        load_releases,
    )

    assert LEDGER.is_file()
    generated = render(PromptRegistry(), load_releases(), eval_index())

    assert _body(LEDGER.read_text("utf-8")) == _body(generated)
