"""资产版本快照（W11 D5）：系统的行为由六样东西共同决定。

只给代码打 tag，等于只能回滚六分之一。所以这里把六类资产各算一个版本号，
合成一份快照写进 `evals/history`——**复盘时能回答"这一期跑的是哪套东西"**。

| 资产 | 版本从哪来 | 回滚方式 |
|---|---|---|
| 代码 | 镜像 tag / `GIT_SHA` | 回退 tag（W10 RUNBOOK §10） |
| 模型 | `models.yaml` 的 alias → 厂商模型名 | 改 alias 指向（换回 cheap/strong） |
| Prompt | 文件 sha256；未外置的退回模块源码指纹 | 切 `PROMPT_PINS`（秒级，不改代码） |
| 工具/Skill | `SkillSpec.version` + 内容指纹 | 切 version / 回退 spec 文件 |
| RAG 策略 | 检索参数组的哈希 | 切配置组 |
| 记忆策略 | `MEMORY` + 后端 | 切 env |

## 版本号必须能"自己变"

手填的版本号一定会忘。所以除了 Skill 的 `version` 字段（W8 已有），
其余五类都用**内容指纹**：改了内容，版本就变。这比"记得改版本号"可靠得多。

副作用是版本号不可读（`a3f19c2e`），所以 `AssetVersion.source` 里写清"这个指纹是怎么算的"。

## Prompt 版本：分两类，混在一起就等于没算

`prompt` 这一类现在由两个来源组成，**必须分开记**：

| 来源 | name | 指纹覆盖 | 能回答什么 |
|---|---|---|---|
| 外置（`prompts/**.md`） | `judge.answer-quality` | 只有 prompt | 只改了 prompt 吗 |
| 未外置（代码里拼） | `module:growth_agent.…` | prompt + 逻辑 | 这几个文件动过吗 |

第一类是 W12 引入 `agent_framework.prompts.PromptRegistry` 之后的结果：
内容寻址（sha256 写在 front-matter 里）、可 pin 回滚、场景隔离。
第二类是历史遗留，**如实标 `module:` 前缀**而不是混进第一类——
混在一起的话，快照就只能回答"改过没有"，答不了"改的是 prompt 还是逻辑"，
那正是缺口 1 指的那件事。
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent_framework.prompts import PromptError, PromptRegistry

__all__ = [
    "ASSET_KINDS",
    "AssetSnapshot",
    "AssetVersion",
    "capture",
    "content_version",
    "prompt_versions",
    "register_prompt_modules",
    "registered_prompt_modules",
    "skill_drift",
]

_LOG = logging.getLogger(__name__)

ASSET_KINDS: tuple[str, ...] = ("code", "model", "prompt", "skill", "rag", "memory")

# **尚未外置**的 prompt 模块：模板还拼在代码里，所以只能拿源码指纹顶一下。
# 模块名由上层注册——框架不该知道产品有哪些模块（通用底座不认识 growth_agent）。
# `agent_framework.llm.client` 也不在其中：它是 HTTP 客户端，不含任何 prompt，
# 把它算进 prompt 版本等于让"改缓存逻辑"显示成"prompt 改版"。
_PROMPT_MODULES: list[str] = []


def register_prompt_modules(modules: Iterable[str]) -> None:
    """注册本进程里"prompt 仍拼在代码中"的模块，供资产快照收录。

    由应用边界在 `create_app()` 调用；不传就没有 inline prompt 版本——
    这不是缺失，而是"所有 prompt 都已外置"的正确状态。
    """
    for name in modules:
        if name not in _PROMPT_MODULES:
            _PROMPT_MODULES.append(name)


def registered_prompt_modules() -> tuple[str, ...]:
    return tuple(_PROMPT_MODULES)


def content_version(payload: Any, *, length: int = 8) -> str:
    """内容指纹。`sort_keys` 是必需的：同一份配置换个键顺序不算改版。"""

    import json

    text = (
        payload
        if isinstance(payload, str)
        else json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


@dataclass(frozen=True, slots=True)
class AssetVersion:
    """一类资产的一个版本。`source` 说明"这个号是怎么来的"，`rollback` 说明怎么退。"""

    kind: str
    name: str
    version: str
    source: str
    rollback: str

    def as_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "name": self.name,
            "version": self.version,
            "source": self.source,
            "rollback": self.rollback,
        }


@dataclass(frozen=True, slots=True)
class AssetSnapshot:
    """某一刻的六类资产版本。`digest` 用来判断"两次跑的是不是同一套系统"。"""

    versions: tuple[AssetVersion, ...]
    captured_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def digest(self) -> str:
        return content_version([item.as_dict() for item in self.versions])

    def by_kind(self) -> dict[str, tuple[AssetVersion, ...]]:
        grouped: dict[str, list[AssetVersion]] = {kind: [] for kind in ASSET_KINDS}
        for item in self.versions:
            grouped.setdefault(item.kind, []).append(item)
        return {kind: tuple(items) for kind, items in grouped.items()}

    @property
    def missing_kinds(self) -> tuple[str, ...]:
        """哪几类没有版本。**空的不许静默**：少一类就等于少一条回滚路径。"""

        present = {item.kind for item in self.versions}
        return tuple(kind for kind in ASSET_KINDS if kind not in present)

    def diff(self, other: AssetSnapshot) -> list[str]:
        """和另一份快照比，哪些资产变了。复盘第一个要回答的就是这个。"""

        mine = {(item.kind, item.name): item.version for item in self.versions}
        theirs = {(item.kind, item.name): item.version for item in other.versions}

        changed: list[str] = []
        for key in sorted(set(mine) | set(theirs)):
            before, after = theirs.get(key), mine.get(key)
            if before != after:
                changed.append(f"{key[0]}/{key[1]}: {before or '—'} → {after or '—'}")
        return changed

    def as_dict(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "captured_at": self.captured_at.isoformat(),
            "missing_kinds": list(self.missing_kinds),
            "versions": [item.as_dict() for item in self.versions],
        }


# --------------------------------------------------------------------------- #
# 六类各自的取版本方式
# --------------------------------------------------------------------------- #


def code_version() -> AssetVersion:
    """代码版本取环境变量里的 commit。取不到就老老实实写 `dev`。"""

    sha = os.environ.get("GIT_SHA") or os.environ.get("GIT_COMMIT") or "dev"
    return AssetVersion(
        kind="code",
        name="image",
        version=sha[:12],
        source="环境变量 GIT_SHA（构建时注入）；缺省 dev 表示本地未构建镜像",
        rollback="回退镜像 tag（ops/RUNBOOK.md §10）",
    )


def model_versions(catalog: Any) -> list[AssetVersion]:
    """每个 alias 一个版本：`provider:model`。

    为什么不用 catalog 文件哈希：alias 指向才是行为，文件里改一行注释不该算改版。
    """

    versions: list[AssetVersion] = []
    for alias, model in sorted(getattr(catalog, "models", {}).items()):
        versions.append(
            AssetVersion(
                kind="model",
                name=alias,
                version=f"{model.provider}:{model.model or '<empty>'}",
                source="models.yaml 的 alias → 厂商模型名",
                rollback="改 alias 指向（models.yaml）后重启；RUNBOOK §11",
            )
        )
    return versions


def prompt_versions(
    modules: Sequence[str] | None = None,
    *,
    registry: Any | None = None,
) -> list[AssetVersion]:
    """prompt 版本：外置资产读文件指纹，未外置的退回模块源码指纹。

    两类都用 `kind="prompt"`，但 `name` 不同（`judge.answer-quality` vs
    `module:growth_agent.pipeline.seo`）——回滚动作与可信度都不一样，
    混成一个名字会让 `diff()` 报出"prompt 变了"却说不清是哪一类。

    找不到 `prompts/` 时**不编假版本号**：留 warning，让 `missing_kinds`
    在快照里显形。假装有版本管理比没有更危险。
    """

    versions = _prompt_asset_versions(registry)
    selected = registered_prompt_modules() if modules is None else tuple(modules)
    versions.extend(_inline_prompt_versions(selected))
    return versions


def _prompt_asset_versions(registry: Any | None) -> list[AssetVersion]:
    """外置 prompt：版本号 = `version#digest`，回滚 = 切 pin。"""

    try:
        active = registry if registry is not None else PromptRegistry()
    except PromptError as exc:
        _LOG.warning("prompt 资产不可读，快照里将缺少这一类：%s", exc)
        return []

    versions: list[AssetVersion] = []

    for doc in active.docs():
        previous = doc.supersedes or "<上一版>"
        versions.append(
            AssetVersion(
                kind="prompt",
                name=doc.id,
                # 只写 version 不够：同一版本号被改内容时看不出来，带上指纹才唯一。
                version=f"{doc.version}#{doc.digest[:8]}",
                source=(
                    f"{doc.path.relative_to(active.root)} 的 sha256 指纹"
                    f"（scenes={','.join(doc.scenes)}）"
                ),
                rollback=f"PROMPT_PINS={doc.id}@{previous}（进程内生效，不改代码）",
            )
        )

    return versions


def _inline_prompt_versions(modules: Sequence[str]) -> list[AssetVersion]:
    """尚未外置的 prompt：只能拿模块源码指纹顶一下，名字加 `module:` 前缀。"""

    versions: list[AssetVersion] = []
    for name in modules:
        try:
            module = importlib.import_module(name)
        except Exception:  # noqa: BLE001 - 缺少产品包是正常情况，不是错误
            continue
        path = getattr(module, "__file__", None)
        if not path:
            continue
        text = Path(path).read_text("utf-8", errors="ignore")
        versions.append(
            AssetVersion(
                kind="prompt",
                name=f"module:{name}",
                version=content_version(text),
                source=f"{Path(path).name} 的源码指纹（prompt 仍拼在代码里，含周围逻辑）",
                rollback="回退该模块所在镜像 tag（模板尚未外置）",
            )
        )
    return versions


def skill_versions(specs: Iterable[Any]) -> list[AssetVersion]:
    """Skill 版本 = 声明的 `version` + 内容指纹（两个都留）。"""

    versions: list[AssetVersion] = []
    for spec in specs:
        versions.append(
            AssetVersion(
                kind="skill",
                name=getattr(spec, "name", "?"),
                version=str(getattr(spec, "version", "1")),
                source=f"spec.version；内容指纹 {skill_fingerprint(spec)}",
                rollback="切回上一版 spec 文件（YAML 有版本字段）",
            )
        )
    return versions


def skill_fingerprint(spec: Any) -> str:
    """Skill 内容指纹：只看会改变行为的字段，不看名字之外的元信息。"""

    payload = {
        "description": getattr(spec, "description", ""),
        "mission": getattr(spec, "mission", ""),
        "principles": list(getattr(spec, "principles", ()) or ()),
        "instructions": getattr(spec, "instructions", ""),
        "parameters": getattr(spec, "parameters", {}) or {},
        "entrypoint": getattr(spec, "entrypoint", ""),
        "permissions": sorted(getattr(spec, "permissions", ()) or ()),
    }
    return content_version(payload)


def skill_drift(specs: Iterable[Any]) -> list[str]:
    """改了 spec 却忘了改 `version` 的清单。

    手填版本号一定会忘。这条不会自动改版本，只会**把不一致说出来**——
    静默地把版本当成内容指纹，会让"版本号"这个字段失去审计意义。
    """

    drifted: list[str] = []
    # name → (声明的 version, 内容指纹)。判据是**两者一起变才算合规**：
    # 只看"键变了"会把"改了内容也改了版本号"这种正确做法也报出来，
    # 那样这份清单就没人看了——而没人看的清单等于没有。
    seen: dict[str, tuple[str, str]] = {}
    for spec in specs:
        name = getattr(spec, "name", "?")
        fingerprint = skill_fingerprint(spec)
        declared = str(getattr(spec, "version", "1"))

        previous = seen.get(name)
        if previous is not None:
            previous_version, previous_fingerprint = previous
            if previous_version == declared and previous_fingerprint != fingerprint:
                drifted.append(f"{name}: version 未变（{declared}）但内容变了")
        seen[name] = (declared, fingerprint)
    return drifted


def rag_version(settings: Any) -> AssetVersion:
    """RAG 策略版本 = 检索参数组的哈希。

    W5 的实测结论是"参数比组件重要"（关掉重排 R@1 +7.1pp、关掉改写 p95 −94 倍），
    所以检索参数必须进快照——它比 `models.yaml` 更容易被顺手改。
    """

    payload = {
        "top_k": getattr(settings, "retrieval_top_k", None),
        "budget_ms": getattr(settings, "retrieval_budget_ms", None),
    }
    return AssetVersion(
        kind="rag",
        name="retrieval",
        version=content_version(payload),
        source="检索参数组（top_k / budget）的哈希",
        rollback="切回上一组检索参数并重启（RUNBOOK §12）",
    )


def memory_version(settings: Any) -> AssetVersion:
    """记忆策略版本。`off` 与 `governed` 的行为差异是"有没有长期记忆"，必须进快照。"""

    mode = str(getattr(settings, "memory", "off"))
    return AssetVersion(
        kind="memory",
        name="policy",
        version=mode,
        source="MEMORY 环境变量（W7 D5 建的开关）",
        rollback="切回上一种 MEMORY 取值并重启",
    )


def capture(
    settings: Any,
    *,
    catalog: Any | None = None,
    skills: Iterable[Any] = (),
    prompt_modules: Sequence[str] | None = None,
    prompt_registry: Any | None = None,
) -> AssetSnapshot:
    """抓一份快照。**六类都要有**，缺了就在 `missing_kinds` 里显形。

    `prompt_registry` 传进来就用它（测试指向临时目录），不传则自动发现
    `prompts/`——生产上不该每抓一次快照就重新扫一遍目录。
    """

    versions: list[AssetVersion] = [code_version()]

    if catalog is not None:
        versions.extend(model_versions(catalog))

    versions.extend(prompt_versions(prompt_modules, registry=prompt_registry))
    versions.extend(skill_versions(skills))
    versions.append(rag_version(settings))
    versions.append(memory_version(settings))

    return AssetSnapshot(versions=tuple(versions))


def rollback_table(snapshot: AssetSnapshot) -> Mapping[str, str]:
    """`kind → 回滚方式`。写进 RUNBOOK 的那张表直接由快照生成，不靠手抄。"""

    table: dict[str, str] = {}
    for item in snapshot.versions:
        table.setdefault(item.kind, item.rollback)
    return table
