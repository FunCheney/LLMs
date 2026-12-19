"""内存出口：测试与进程内断言用。

进程退出即丢，**不是持久化**。要跨进程查轨迹用 `SqliteRecorder`。

与 `tracing.InMemoryExporter` 的区别：那边按导出顺序追加并提供 `by_name`，
这边额外保留 `clear()` 与计数，方便用例之间互不污染。
"""

from __future__ import annotations

from ..tracing import Span

__all__ = ["MemoryExporter"]


class MemoryExporter:
    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self._capacity = capacity
        self.spans: list[Span] = []

    async def export(self, spans: list[Span]) -> None:
        self.spans.extend(spans)
        if len(self.spans) > self._capacity:
            # 丢最旧。测试里超容量通常意味着断言写错了，但不该因此 OOM。
            del self.spans[: len(self.spans) - self._capacity]

    def by_name(self, name: str) -> list[Span]:
        return [item for item in self.spans if item.name == name]

    def roots(self) -> list[Span]:
        return [item for item in self.spans if item.parent_span_id is None]

    def clear(self) -> None:
        self.spans.clear()

    def __len__(self) -> int:
        return len(self.spans)
