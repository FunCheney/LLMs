"""上下文与状态快照。

快照声明的是 **Gateway 接收到的规范化输入**，不声称复原厂商内部模板——
那是我们看不到的东西。

`provenance` 是**证据能力**，不是采集精度：

| 级别 | 证据 | 来源 |
|---|---|---|
| `messages`  | 角色、顺序、长度、指纹 | 所有 Gateway 调用 |
| `segments`  | 历史 / 任务 / 观察 / 工具说明等来源片段 | reasoner 显式声明 |
| `allocated` | 候选、预算、选中与排除原因 | 只有真实使用 ContextBuilder 时 |

证据不足时**降级**而不是猜测。不能从一段拼好的 user 文本反推"记忆占了多少"——
那是编数据。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

__all__ = ["ContextSnapshot", "ManifestPart", "SnapshotManifest"]


@dataclass(frozen=True, slots=True)
class ManifestPart:
    """上下文的来源片段。只记角色、种类与受控标签，不记正文。

    `representation` 区分"模型看到的是真实结果"还是"续跑跳过的占位符"——
    这是排查"恢复执行后证据丢失"唯一能落地的证据。
    """

    role: str
    kind: str
    tag: str = ""
    action_id: str = ""
    representation: str = ""


@dataclass(frozen=True, slots=True)
class SnapshotManifest:
    """一次逻辑请求的上下文组成清单。

    `boundary` 固定声明快照取自 Gateway 入口的规范化输入。

    三个可空布尔用 `None` 表示"没采集到"，用 `False` 表示"实测为否"。
    把两者混成都写 `False`，会让"没查"看起来像"查了且没有"。
    """

    parts: tuple[ManifestPart, ...]
    version: int = 1
    boundary: str = "gateway_input"
    exclusions: tuple[str, ...] | None = None
    truncated: bool | None = None
    compressed: bool | None = None


@dataclass(frozen=True, slots=True)
class ContextSnapshot:
    """一次逻辑模型请求的输入快照。一次调用至多一份，即使内容相同也不复用 id。

    缓存命中依旧存在快照，只是实际尝试为零。重试与换模型复用同一份快照——
    它们的输入本来就是同一份。
    """

    snapshot_id: str
    call_id: str
    captured_at: datetime
    input_tag: str
    provenance: str
    manifest: SnapshotManifest
    key_version: str = "k1"
    prompt_ref: str = ""
    tools_tag: str = ""
    estimated_tokens: int | None = None
    artifact_ref: str = ""
