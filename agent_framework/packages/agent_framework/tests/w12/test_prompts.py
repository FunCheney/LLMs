"""Prompt 版本治理（W12）：内容寻址、指纹校验、pin 回滚。

这组测试守的是三条规则，每条都对应一次"看起来没问题"的失效：

1. 内容改了版本必须变（同一 `id@version` 只能对应一种内容）；
2. pin 指错必须报错，不能静默回落到最新版；
3. 场景是闭合枚举，文件里写不出新场景。
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_framework.prompts import (
    PROMPT_SCENES,
    DuplicateVersion,
    PromptDigestMismatch,
    PromptFormatError,
    PromptPinError,
    PromptRegistry,
    env_pins,
    fingerprint,
)


def _meta(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": "demo.answer",
        "version": "v1",
        "scenes": ["chat"],
        "supersedes": "",
        "owner": "evals",
        "changelog": "初版",
    }
    meta.update(overrides)
    return meta


def _write(
    root: Path,
    filename: str,
    meta: dict[str, Any] | None = None,
    body: str = "正文",
    *,
    digest: str | None = None,
) -> Path:
    """写一份**指纹正确**的 prompt。指纹是算出来的，不是手填的——手填的一定会错。"""

    payload = dict(meta or _meta())
    payload["sha256"] = digest if digest is not None else fingerprint(payload, body)
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "---\n" + yaml.safe_dump(payload, allow_unicode=True, sort_keys=False) + "---\n" + body,
        "utf-8",
    )
    return path


@pytest.fixture()
def root(tmp_path: Path) -> Path:
    """一个最小的 prompt 资产目录。README.md 是根标记，见 `discover_root`。"""

    (tmp_path / "README.md").write_text("# prompts\n", "utf-8")
    return tmp_path


# --------------------------------------------------------------------------- #
# 加载与校验
# --------------------------------------------------------------------------- #


def test_registry_reads_version_and_digest_from_front_matter(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")

    doc = PromptRegistry(root).get("demo.answer")

    assert doc.version == "v1"
    assert doc.ref == "demo.answer@v1"
    assert doc.pinned_ref.startswith("demo.answer@v1#")
    # 指纹长度固定，日志里做前缀匹配要用它
    assert len(doc.digest) == 12
    assert doc.body == "正文"


def test_tampering_without_bumping_version_is_detected(root: Path) -> None:
    """改了内容却留着旧 sha256 —— 这就是"就地改一行、版本号不动"。"""

    _write(root / "chat", "demo.answer@v1.md")
    path = root / "chat" / "demo.answer@v1.md"
    path.write_text(path.read_text("utf-8").replace("正文", "改过的正文"), "utf-8")

    with pytest.raises(PromptDigestMismatch, match="内容指纹不符"):
        PromptRegistry(root)


def test_same_version_two_contents_is_refused(root: Path) -> None:
    """同一版本号两份文件：复制粘贴时忘了改版本号，历史分数从此不可比。"""

    _write(root / "a", "demo.answer@v1.md", body="第一份")
    _write(root / "b", "demo.answer-copy@v1.md", body="第二份")

    with pytest.raises(DuplicateVersion, match="同一版本号只能对应一种内容"):
        PromptRegistry(root)


def test_missing_front_matter_is_an_explicit_error(root: Path) -> None:
    (root / "裸文件.md").write_text("# 没有 front-matter\n", "utf-8")

    with pytest.raises(PromptFormatError, match="缺少 front-matter"):
        PromptRegistry(root)


@pytest.mark.parametrize("field", ["id", "version", "scenes", "supersedes", "owner"])
def test_every_required_field_is_enforced(root: Path, field: str) -> None:
    meta = _meta()
    meta.pop(field)
    _write(root / "chat", "demo.answer@v1.md", meta)

    with pytest.raises(PromptFormatError, match="缺必填字段"):
        PromptRegistry(root)


def test_missing_sha256_is_a_missing_field_not_a_mismatch(root: Path) -> None:
    """键不存在 ≠ 值对不上：前者是"没写"，后者是"写错了"，处置方式不同。"""

    path = root / "chat" / "demo.answer@v1.md"
    path.parent.mkdir(parents=True)
    path.write_text(
        "---\n" + yaml.safe_dump(_meta(), allow_unicode=True, sort_keys=False) + "---\n正文",
        "utf-8",
    )

    with pytest.raises(PromptFormatError, match="缺必填字段"):
        PromptRegistry(root)


def test_unknown_scene_is_rejected(root: Path) -> None:
    """场景不能自由发挥，否则三个月后长出 `Chat` / `chat-v2` 三种拼写。"""

    _write(root / "chat", "demo.answer@v1.md", _meta(scenes=["chat", "chat_v2"]))

    with pytest.raises(PromptFormatError, match="未登记的场景"):
        PromptRegistry(root)


def test_all_registered_scenes_are_stable() -> None:
    """枚举一旦改名，历史 prompt 文件的 scenes 会集体失效。这条测试是改名提醒。"""

    assert "judge" in PROMPT_SCENES
    assert "chat" in PROMPT_SCENES
    assert len(PROMPT_SCENES) == len(set(PROMPT_SCENES))


# --------------------------------------------------------------------------- #
# 版本排序与 pin
# --------------------------------------------------------------------------- #


def test_latest_version_wins_and_sorts_numerically(root: Path) -> None:
    """`w12` 必须排在 `w4` 之后。字符串比较会把 w12 排前面，那是错的。"""

    for version in ("w4-v1", "w12-v1", "w4-v2"):
        _write(root / "chat", f"demo.answer@{version}.md", _meta(version=version))

    assert PromptRegistry(root).get("demo.answer").version == "w12-v1"


def test_pin_with_matching_digest_resolves(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")
    registry = PromptRegistry(root)
    digest = registry.get("demo.answer").digest

    doc = registry.resolve(f"demo.answer@v1#{digest[:6]}")

    assert doc.ref == "demo.answer@v1"


def test_pin_with_wrong_digest_fails_closed(root: Path) -> None:
    """pin 里的指纹对不上时必须报错——静默回滚等于没有回滚。"""

    _write(root / "chat", "demo.answer@v1.md")

    with pytest.raises(PromptPinError, match="指纹对不上"):
        PromptRegistry(root).resolve("demo.answer@v1#deadbeef")


def test_missing_version_does_not_fall_back_to_latest(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")

    with pytest.raises(PromptPinError, match="不存在"):
        PromptRegistry(root).get("demo.answer", "v0")


def test_unknown_id_lists_what_is_registered(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")

    with pytest.raises(PromptPinError, match="未登记的 prompt id"):
        PromptRegistry(root).get("nope")


def test_env_pins_parses_comma_separated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMPT_PINS", " judge.answer-quality@w4-v0 , other@v2#abc ")

    assert env_pins() == {"judge.answer-quality": "w4-v0", "other": "v2#abc"}


def test_env_pins_empty_is_empty_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PROMPT_PINS", raising=False)

    assert env_pins() == {}


def test_pin_map_carries_fingerprint_for_traceability(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")
    registry = PromptRegistry(root)

    pins = registry.pin_map()

    assert pins["demo.answer"] == registry.get("demo.answer").pinned_ref
    assert "#" in pins["demo.answer"]


# --------------------------------------------------------------------------- #
# 场景隔离与关系校验
# --------------------------------------------------------------------------- #


def test_by_scene_only_exposes_declared_scenes(root: Path) -> None:
    _write(root / "a", "demo.answer@v1.md", _meta(scenes=["chat"]))
    _write(root / "b", "judge.rubric@v1.md", _meta(id="judge.rubric", scenes=["judge"]))

    grouped = PromptRegistry(root).by_scene()

    assert [doc.id for doc in grouped["chat"]] == ["demo.answer"]
    assert [doc.id for doc in grouped["judge"]] == ["judge.rubric"]
    # 未声明的场景必须是空的：默认全场景生效会把爆炸半径设成全局
    assert grouped["citation"] == ()


def test_dangling_supersedes_is_reported_by_verify(root: Path) -> None:
    _write(root / "chat", "demo.answer@v2.md", _meta(version="v2", supersedes="demo.answer@v1"))

    problems = PromptRegistry(root).verify()

    assert problems
    assert "supersedes" in problems[0]


def test_verify_passes_on_a_consistent_directory(root: Path) -> None:
    _write(root / "chat", "demo.answer@v1.md")
    _write(root / "chat", "demo.answer@v2.md", _meta(version="v2", supersedes="demo.answer@v1"))

    assert PromptRegistry(root).verify() == []


def test_empty_directory_is_an_error_not_an_empty_snapshot(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("# prompts\n", "utf-8")

    with pytest.raises(Exception, match="没有任何 prompt 资产"):
        PromptRegistry(tmp_path)


# --------------------------------------------------------------------------- #
# 仓库里的真实资产
# --------------------------------------------------------------------------- #


def test_repo_assets_are_consistent() -> None:
    """真资产必须能通过体检。这条测试挂了说明有人改了 prompt 没回填指纹。"""

    registry = PromptRegistry()

    assert "judge.answer-quality" in registry.ids()
    assert registry.verify() == []


# --------------------------------------------------------------------------- #
# 版本进日志：一条 trace 要能反查到"当时跑的是哪版 prompt"
# --------------------------------------------------------------------------- #


@pytest.fixture(autouse=True)
def _reset_prompt_versions() -> Any:
    """进程级注册表是全局状态，测试之间必须清——否则上一个用例的 pin 会漏到下一个。"""

    from agent_framework.observability import register_prompt_versions

    register_prompt_versions({})
    yield
    register_prompt_versions({})


def test_pin_map_reports_the_pinned_version_not_the_latest(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回滚期间日志必须说实话。

    只取"最高版本"的实现在平时看不出错，但回滚之后日志会写 `v2` 而实际跑 `v1`：
    事故复盘时这份日志把人带向错误方向，且看起来完全正常。
    """

    _write(root / "chat", "demo.answer@v1.md")
    _write(root / "chat", "demo.answer@v2.md", _meta(version="v2", supersedes="demo.answer@v1"))
    monkeypatch.setenv("PROMPT_PINS", "demo.answer@v1")

    registry = PromptRegistry(root)

    assert registry.pin_map()["demo.answer"].startswith("demo.answer@v1#")
    assert registry.pinned("demo.answer") is True


def test_pinning_the_latest_version_is_not_a_rollback(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """pin 到最高版与"没 pin"等价。报告不该给这种情况打回滚标记。"""

    _write(root / "chat", "demo.answer@v1.md")
    monkeypatch.setenv("PROMPT_PINS", "demo.answer@v1")

    assert PromptRegistry(root).pinned("demo.answer") is False


def test_bind_observability_stamps_every_request_log(root: Path) -> None:
    from agent_framework.observability import RequestLog, emit
    from agent_framework.prompts import bind_observability

    _write(root / "chat", "demo.answer@v1.md")

    versions = bind_observability(PromptRegistry(root))
    record = RequestLog(task="chat")
    emit(record, logger=logging.getLogger("test.prompts"))

    assert versions["demo.answer"].startswith("demo.answer@v1#")
    assert record.prompt_versions == versions


def test_request_log_payload_sorts_versions_for_stable_diffs() -> None:
    """同一套资产两次跑出的日志要逐字节可比，否则 diff 全是键序噪声。"""

    from agent_framework.observability import RequestLog

    record = RequestLog(
        prompt_versions={"b.prompt": "b.prompt@v1#22", "a.prompt": "a.prompt@v1#11"}
    )

    assert list(record.as_dict()["prompt_versions"]) == ["a.prompt", "b.prompt"]


def test_missing_assets_degrade_with_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """装框架包但没装资产是合法部署：启动不该失败，但不能一声不响。"""

    from agent_framework.prompts import bind_observability

    monkeypatch.setenv("PROMPTS_DIR", str(tmp_path / "nope"))

    with caplog.at_level(logging.WARNING, logger="agent_framework.prompts"):
        assert bind_observability() == {}

    assert "prompt 资产未注册" in caplog.text


def test_generated_ledger_is_not_parsed_as_an_asset(root: Path) -> None:
    """LINEAGE.md 是生成物，被当成资产会让台账一生成 `--verify` 就红。"""

    _write(root / "chat", "demo.answer@v1.md")
    (root / "LINEAGE.md").write_text("# 台账\n\n没有 front-matter 的一大段表格\n", "utf-8")

    assert PromptRegistry(root).ids() == ("demo.answer",)
