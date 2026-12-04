"""Prompt 版本治理（W12）：内容寻址 + 回滚 pin + 场景隔离。

## 为什么版本号必须与内容绑定

prompt 最常见的破坏是**就地改一行、版本号不动**。只要版本号是人手填的自增序号，
这件事就一定发生，而且发生之后没有任何痕迹——报告里写着 `answer-quality@w4-v1`，
但两周里 `w4-v1` 有六个不同内容，趋势图上的分数变化无法归因。

所以这里做两件事：

1. **内容寻址**：每份 prompt 的 `sha256` 写在 front-matter 里，由
   `fingerprint()` 对「除 sha256 外的全部字段 + 正文」重算并比对。
2. **版本唯一**：同一 `id@version` 只允许对应一个指纹。想改内容就必须升版本，
   `verify()` 会把「同版本不同内容」直接判为错误，且**不提供自动修复**——
   版本号是人做的判断，机器不该替人决定这次改动算不算新版本。
   （sha 不一致可以 `--fix` 回填，那是机械劳动。）

## 为什么 pin 必须 fail-closed

`PROMPT_PINS=judge.answer-quality@w4-v0` 是 L1 回滚点。它指错时有两种处理：
回落到最新版，或者直接报错。前者会让「回滚」在无人察觉的情况下失效——
运维切了 pin、以为退了版，实际跑的还是新版。**回滚工具静默失效比没有回滚工具更危险。**

## 场景是闭合枚举，不是自由文本

自由文本的 scene 三个月后一定长出 `chat` / `Chat` / `chat-v2` / `chat_新` 四种拼写，
然后「改 citation 规则不该影响 chat」这个隔离承诺就再也无法验证。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "DEFAULT_ROOT_ENV",
    "PROMPT_SCENES",
    "PIN_ENV",
    "DuplicateVersion",
    "PromptDigestMismatch",
    "PromptDoc",
    "PromptError",
    "PromptFormatError",
    "PromptPinError",
    "NON_ASSET_NAMES",
    "PromptRegistry",
    "bind_observability",
    "discover_root",
    "env_pins",
    "fingerprint",
    "is_asset",
]

# 只在代码里改，不允许出现在 prompt 文件里当自由文本。
# 新增场景要同时改这里和 golden 的 tag 映射，否则「场景隔离」无从验证。
PROMPT_SCENES: tuple[str, ...] = (
    "chat",
    "tool_use",
    "citation",
    "rewrite",
    "rerank",
    "summarize",
    "compaction",
    "judge",
)

# 目录覆盖：测试与多环境部署都要能指到别处。
DEFAULT_ROOT_ENV = "PROMPTS_DIR"

# L1 回滚点。支持逗号分隔多条，值为 `id@version[#digest]`。
PIN_ENV = "PROMPT_PINS"

# 版本号排序用：`w4-v2` 与 `w12-v1` 要能正确比大小，字符串比较会把 w12 排在 w4 前。
_NUM = re.compile(r"\d+")

_FRONT_MATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)

# front-matter 必填项。`supersedes` 首版可以为空串，但键必须在——
# 键在而值为空，与「忘了写这个字段」在审计上是两件事。
REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "version",
    "sha256",
    "scenes",
    "supersedes",
    "owner",
    "changelog",
)

DIGEST_LENGTH = 12

# 资产目录里允许存在的非资产文件。
#
# 它们长得跟 prompt 一样（`.md`），但一个字节都不该进指纹：README 是给人看的
# 说明、LINEAGE 是生成出来的台账。把它们当资产解析的后果是——生成台账的那一刻
# `--verify` 就红，然后有人开始给台账写 front-matter，治理体系从这里开始烂。
NON_ASSET_NAMES: frozenset[str] = frozenset({"README.md", "LINEAGE.md"})


def is_asset(path: Path) -> bool:
    """判断一个 `.md` 是不是 prompt 资产。扫描与 `--fix` 必须用同一个判据。"""

    return path.suffix == ".md" and path.name not in NON_ASSET_NAMES


class PromptError(ValueError):
    """prompt 资产的任何结构性问题。调用方一律当配置错误处理，不做降级。"""


class PromptFormatError(PromptError):
    """front-matter 缺字段、scene 不在枚举内、锚定不全等。"""


class PromptDigestMismatch(PromptError):
    """文件内容与声明的 sha256 不符。

    单独一个类型，是因为它**可以被机械修复**（`--fix` 回填），
    而 `DuplicateVersion` 不能。
    """


class DuplicateVersion(PromptError):
    """同一个 `id@version` 对应了两种不同内容。

    这是治理体系里最严重的一类错误：它让所有历史分数失去可比性。
    不提供自动修复——升版本号必须是人做的判断。
    """


class PromptPinError(PromptError):
    """pin 指向不存在的 `id@version`，或指纹前缀对不上。

    **fail-closed**：pin 出错时绝不回落到最新版。
    """


@dataclass(frozen=True, slots=True)
class PromptDoc:
    """一份 prompt 资产。`ref` 进报告，`pinned_ref` 进日志。"""

    id: str
    version: str
    scenes: tuple[str, ...]
    owner: str
    changelog: str
    supersedes: str | None
    path: Path
    # 由 fingerprint() 重算得到，**不是** front-matter 里写的那个值。
    # 声明值不一致时构造阶段就抛 PromptDigestMismatch，能走到这里的都是核验过的。
    digest: str
    # front-matter 原样保留：不同 prompt 可以有自己的字段（如 rubric 的 dimensions）。
    spec: Mapping[str, Any]
    # front-matter 之后的正文。人读的设计说明，不参与 prompt 渲染。
    body: str

    @property
    def ref(self) -> str:
        """报告与快照里用的人类可读标识：`judge.answer-quality@w4-v1`。"""
        return f"{self.id}@{self.version}"

    @property
    def pinned_ref(self) -> str:
        """日志里用的可反查标识：`judge.answer-quality@w4-v1#9bea11a2f0c3`。

        带指纹是必需的：三个月后某个版本号可能被复用（升版本时改错），
        只有指纹能唯一确定"当时跑的是哪份内容"。
        """
        return f"{self.ref}#{self.digest}"

    def scene_ok(self, scene: str) -> bool:
        return scene in self.scenes


def fingerprint(spec: Mapping[str, Any], body: str) -> str:
    """算内容指纹。

    覆盖范围刻意选择「除 sha256 外的全部字段 + 正文」：
    - 排除 sha256 是为了避免自指（写进去就变，永远对不上）；
    - 包含正文，是因为设计说明也是资产的一部分——它解释了分数为什么该这么给。

    `sort_keys` 必须有：YAML 里换个键顺序不算改版。
    """

    payload = {key: value for key, value in spec.items() if key != "sha256"}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(f"{text}\n--\n{body.strip()}".encode()).hexdigest()[:DIGEST_LENGTH]


def _version_key(version: str) -> tuple[int, ...]:
    """`w4-v2` → `(4, 2)`。没有数字的版本号退化为 `(0,)`，永远排最低。"""

    numbers = tuple(int(item) for item in _NUM.findall(version))
    return numbers or (0,)


def _split(text: str, path: Path) -> tuple[dict[str, Any], str]:
    match = _FRONT_MATTER.match(text)

    if match is None:
        raise PromptFormatError(
            f"{path.name}: 缺少 front-matter。prompt 文件必须以 `---` 开头，"
            "版本号写在 front-matter 里，而不是文件名里"
        )

    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise PromptFormatError(f"{path.name}: front-matter 不是合法 YAML：{exc}") from exc

    if not isinstance(meta, dict):
        raise PromptFormatError(f"{path.name}: front-matter 必须是映射，实际 {type(meta)}")

    return meta, text[match.end() :]


def _coerce_doc(path: Path, meta: dict[str, Any], body: str) -> PromptDoc:
    missing = [key for key in REQUIRED_FIELDS if key not in meta]

    if missing:
        # 少一个字段就得少一条回滚路径：`supersedes` 缺了不知退回哪版，
        # `scenes` 缺了就默认全场景生效（爆炸半径等于全局）。
        raise PromptFormatError(f"{path.name}: front-matter 缺必填字段 {missing}")

    scenes = meta["scenes"]
    if isinstance(scenes, str):
        scenes = [scenes]
    if not isinstance(scenes, list) or not scenes:
        raise PromptFormatError(f"{path.name}: scenes 必须是非空列表")

    unknown = [scene for scene in scenes if scene not in PROMPT_SCENES]
    if unknown:
        raise PromptFormatError(
            f"{path.name}: scenes 含未登记的场景 {unknown}；"
            f"已登记的是 {list(PROMPT_SCENES)}。新增场景要改代码，不能写在文件里"
        )

    digest = fingerprint(meta, body)
    declared = str(meta["sha256"] or "").strip()

    if declared != digest:
        raise PromptDigestMismatch(
            f"{path.name}: 内容指纹不符。声明 {declared or '<空>'}，实际 {digest}。"
            "改了内容就必须重算 sha256（`python -m agent_framework.prompts --fix`）；"
            "如果连版本号也没升，先想清楚这次改动算不算新版"
        )

    supersedes = meta["supersedes"]
    return PromptDoc(
        id=str(meta["id"]),
        version=str(meta["version"]),
        scenes=tuple(str(scene) for scene in scenes),
        owner=str(meta["owner"]),
        changelog=str(meta["changelog"] or "").strip(),
        supersedes=str(supersedes) if supersedes else None,
        path=path,
        digest=digest,
        spec=meta,
        body=body.strip(),
    )


def discover_root(start: Path | str | None = None) -> Path | None:
    """找 prompt 资产目录。

    顺序：环境变量 → 从 `start`（默认 cwd）向上找 → 从本模块所在位置向上找。
    向上找的判据是 `README.md` 存在——不用「有没有 .md」是因为任何一个目录都可能有。

    找不到返回 `None` 而不是抛错：装框架包但没装资产的场景是合法的，
    由调用方决定是降级还是失败（`prompt_versions()` 降级留痕，`Rubric` 直接失败）。
    """

    env = os.environ.get(DEFAULT_ROOT_ENV)
    if env:
        candidate = Path(env).expanduser()
        return candidate.resolve() if candidate.is_dir() else None

    anchors: list[Path] = []

    if start is not None:
        anchors.append(Path(start).expanduser().resolve())
    else:
        anchors.append(Path.cwd().resolve())

    anchors.append(Path(__file__).resolve())

    for anchor in anchors:
        for base in (anchor, *anchor.parents):
            candidate = base / "prompts"
            if (candidate / "README.md").is_file():
                return candidate

    return None


class PromptRegistry:
    """扫描目录、校验指纹、解析 pin。**构造即扫描**，出错尽早暴露。"""

    def __init__(self, root: Path | str | None = None) -> None:
        resolved = Path(root).expanduser().resolve() if root else discover_root()

        if resolved is None or not resolved.is_dir():
            raise PromptError(
                "找不到 prompt 资产目录。设置 PROMPTS_DIR，或确认仓库根有 prompts/README.md"
            )

        self.root = resolved
        self._docs: dict[tuple[str, str], PromptDoc] | None = None
        # 构造即扫描：指纹不符、版本重复这类错误必须在进程启动时暴露，
        # 而不是等到第一次评审请求打到 judge 才发现。
        self._scan()

    # -- 扫描 ------------------------------------------------------------- #

    def reload(self) -> None:
        self._docs = None

    def _scan(self) -> dict[tuple[str, str], PromptDoc]:
        if self._docs is not None:
            return self._docs

        docs: dict[tuple[str, str], PromptDoc] = {}

        for path in sorted(self.root.rglob("*.md")):
            if not is_asset(path):
                # README 是「这里是什么」的说明，LINEAGE 是生成出来的台账。
                continue

            meta, body = _split(path.read_text("utf-8"), path)
            doc = _coerce_doc(path, meta, body)
            key = (doc.id, doc.version)

            previous = docs.get(key)

            if previous is not None:
                # 同一 id@version 两份文件：几乎一定是复制粘贴时忘了改版本号。
                raise DuplicateVersion(
                    f"{doc.id}@{doc.version} 同时出现在 "
                    f"{previous.path.name} 与 {path.name}；"
                    "同一版本号只能对应一种内容"
                )

            docs[key] = doc

        if not docs:
            raise PromptError(f"{self.root} 下没有任何 prompt 资产（*.md）")

        self._docs = docs
        return docs

    # -- 查询 ------------------------------------------------------------- #

    def docs(self) -> tuple[PromptDoc, ...]:
        return tuple(self._scan().values())

    def ids(self) -> tuple[str, ...]:
        return tuple(sorted({doc.id for doc in self.docs()}))

    def get(self, prompt_id: str, version: str | None = None) -> PromptDoc:
        """按 id 取版本；不给 version 时取最高版本。"""

        candidates = [doc for doc in self.docs() if doc.id == prompt_id]

        if not candidates:
            raise PromptPinError(f"未登记的 prompt id：{prompt_id!r}；已登记 {self.ids()}")

        if version is None:
            return max(candidates, key=lambda doc: _version_key(doc.version))

        for doc in candidates:
            if doc.version == version:
                return doc

        raise PromptPinError(
            f"{prompt_id}@{version} 不存在；"
            f"可选版本 {sorted((doc.version for doc in candidates), key=_version_key)}"
        )

    def resolve(self, spec: str) -> PromptDoc:
        """解析 `id` / `id@version` / `id@version#digest`。

        带指纹时按前缀校验——指纹是「内容到底是什么」的唯一证据，
        pin 里写了就必须对得上，不做「大致相近就放行」。
        """

        text = spec.strip()

        if not text:
            raise PromptPinError("pin 为空字符串")

        digest = None

        if "#" in text:
            text, _, digest = text.partition("#")
            digest = digest.strip() or None

        prompt_id, _, version = text.partition("@")
        doc = self.get(prompt_id.strip(), version.strip() or None)

        if digest and not doc.digest.startswith(digest):
            raise PromptPinError(
                f"{spec} 的指纹对不上：pin 写 {digest}，实际 {doc.digest}。"
                "内容被改过却没有升版本号，或 pin 指向了错误的内容"
            )

        return doc

    def by_scene(self) -> dict[str, tuple[PromptDoc, ...]]:
        """每个场景当前生效的版本（同一 id 取最高版）。"""

        grouped: dict[str, list[PromptDoc]] = {scene: [] for scene in PROMPT_SCENES}

        for prompt_id in self.ids():
            active = self.get(prompt_id)

            for scene in active.scenes:
                grouped[scene].append(active)

        return {scene: tuple(items) for scene, items in grouped.items()}

    def pin_map(self, pins: Mapping[str, str] | None = None) -> dict[str, str]:
        """`id → 生效版本（带指纹）`。写进 `RequestLog`，让每条 trace 能反查到版本。

        **必须走 pin**。只取「最高版本」会让日志在回滚期间说谎：pin 指着
        `w4-v0`，日志却写 `w4-v1`，事故复盘时这份日志会把人带偏——而且
        看起来完全正常，这是最难查的一种错。
        """

        resolved = dict(env_pins() if pins is None else pins)

        return {
            prompt_id: self.get(prompt_id, resolved.get(prompt_id)).pinned_ref
            for prompt_id in self.ids()
        }

    def pinned(self, prompt_id: str, pins: Mapping[str, str] | None = None) -> bool:
        """这个 id 当前是否被 pin 到了非最高版本。

        报告要能区分「跑的是最新版」与「跑的是回滚版」，否则一期低分会被
        当成 prompt 变差，而实际上是有人按了回滚键。
        """

        resolved = dict(env_pins() if pins is None else pins)
        wanted = resolved.get(prompt_id)

        if not wanted:
            return False

        return wanted != self.get(prompt_id).version

    # -- 校验 ------------------------------------------------------------- #

    def verify(self) -> list[str]:
        """体检。返回问题清单（空 = 通过）。

        `_scan()` 只会在**结构**错时抛异常；这里补的是**关系**层面的问题：
        同一场景下多个 id 争抢、`supersedes` 指向不存在的版本。
        """

        problems: list[str] = []
        docs = self.docs()

        for doc in docs:
            if doc.supersedes:
                try:
                    self.resolve(doc.supersedes)
                except PromptPinError as exc:
                    problems.append(f"{doc.ref}: supersedes 指向了不存在的版本（{exc}）")

        # 同一场景允许多个 id 共存（judge 与 chat 各自有 rubric），
        # 但同一个 id 在同一场景出现两次说明 scenes 配错了。
        for scene, items in self.by_scene().items():
            refs = [doc.ref for doc in items]

            if len(set(refs)) != len(refs):
                problems.append(f"场景 {scene} 下出现重复版本：{refs}")

        return problems


def env_pins() -> dict[str, str]:
    """解析 `PROMPT_PINS=id@version,id2@version2`。空值为空字典。"""

    raw = os.environ.get(PIN_ENV, "").strip()

    if not raw:
        return {}

    pins: dict[str, str] = {}

    for item in raw.split(","):
        spec = item.strip()

        if not spec:
            continue

        prompt_id, _, version = spec.partition("@")
        pins[prompt_id.strip()] = version.strip()

    return pins


def apply_pins(
    registry: PromptRegistry, pins: Mapping[str, str] | None = None
) -> Iterator[PromptDoc]:
    """按 pin 取实际生效的版本。pin 指错直接抛 `PromptPinError`。"""

    resolved = dict(env_pins() if pins is None else pins)

    for prompt_id in registry.ids():
        yield registry.get(prompt_id, resolved.get(prompt_id))


def bind_observability(registry: PromptRegistry | None = None) -> dict[str, str]:
    """把生效版本注册进 `RequestLog`，返回注册的映射。

    **降级而不是抛错**：装框架包但没装资产是合法部署（产品侧 prompt 还拼在
    代码里），此时启动不该失败。但必须留 warning——静默空着会让「日志里没有
    prompt 版本」被误读成「这条链路不用 prompt」，而后者是另一个问题。
    """

    try:
        resolved = registry or PromptRegistry()
    except PromptError as exc:
        logging.getLogger("agent_framework.prompts").warning(
            "prompt 资产未注册，RequestLog 将不含 prompt_versions：%s", exc
        )
        return {}

    # 延迟 import：`observability` 是 W1 的根，不该在模块加载期就跟 YAML 解析
    # 与资产目录扫描绑在一起。反过来（observability → prompts）则永远不建。
    from ..observability import register_prompt_versions

    versions = resolved.pin_map()
    register_prompt_versions(versions)

    return versions


# --------------------------------------------------------------------------- #
# CLI：--verify / --fix / --list
# --------------------------------------------------------------------------- #


def _rewrite_digest(path: Path) -> str:
    """把重算出的指纹写回 front-matter 的 `sha256`，其余字节不动。

    刻意不用「重新 dump 整个 YAML」：那会把注释、缩进、字段顺序全部改写，
    一次 `--fix` 就产出几百行无关 diff，review 时真正要看的那一行被淹没。
    """

    text = path.read_text("utf-8")
    match = _FRONT_MATTER.match(text)

    if match is None:
        raise PromptFormatError(f"{path.name}: 缺少 front-matter")

    meta = yaml.safe_load(match.group(1)) or {}
    body = text[match.end() :]
    digest = fingerprint(meta, body)

    head = match.group(1)
    pattern = re.compile(r"^sha256:.*$", re.MULTILINE)

    if pattern.search(head):
        head = pattern.sub(f'sha256: "{digest}"', head, count=1)
    else:
        head = f'{head}\nsha256: "{digest}"'

    path.write_text(f"---\n{head}\n---\n{body}", "utf-8")
    return digest


def main(argv: list[str] | None = None) -> int:
    """`python -m agent_framework.prompts` 的入口。

    退出码：0 通过 / 1 有问题 / 2 用法错误。CI 里直接看退出码。
    """

    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m agent_framework.prompts",
        description="prompt 资产体检与指纹回填",
    )
    parser.add_argument("--root", default=None, help="资产目录（默认自动发现）")
    parser.add_argument("--verify", action="store_true", help="体检（默认动作）")
    parser.add_argument("--fix", action="store_true", help="回填 sha256")
    parser.add_argument("--list", action="store_true", help="列出生效版本")
    args = parser.parse_args(argv)

    root = Path(args.root).expanduser() if args.root else discover_root()

    if root is None:
        print("找不到 prompt 资产目录：设置 PROMPTS_DIR，或在仓库根放 prompts/README.md")
        return 2

    if args.fix:
        # 回填时绕开 PromptRegistry 的构造校验——它遇到指纹不符会抛错，
        # 而这里正是来修那个错的。
        fixed = 0

        for path in sorted(root.rglob("*.md")):
            if not is_asset(path):
                continue

            before = path.read_text("utf-8")
            digest = _rewrite_digest(path)
            changed = path.read_text("utf-8") != before
            fixed += int(changed)
            print(f"{'updated ' if changed else 'unchanged'} {path.name} → {digest}")

        print(f"\n{fixed} 个文件更新。指纹是机械的，**版本号不是**：升版本要人来判断。")

    try:
        registry = PromptRegistry(root)
    except PromptError as exc:
        print(f"\n✗ {exc}")
        return 1

    if args.list:
        for doc in sorted(registry.docs(), key=lambda item: item.ref):
            scenes = ",".join(doc.scenes)
            print(f"{doc.pinned_ref:<48} scenes={scenes:<12} owner={doc.owner}")

    problems = registry.verify()

    if problems:
        print("\n✗ 体检未通过：")

        for problem in problems:
            print(f"  · {problem}")

        return 1

    print(f"\n✓ {len(registry.docs())} 份 prompt 全部通过（root={root}）")
    return 0


if __name__ == "__main__":  # pragma: no cover - 入口
    raise SystemExit(main())
