"""控制台出口：本地排查用，直接把 span 打成可读行。

**不脱敏、不采样、不批量**——它就是给人看的。生产不要装配它：
正文一旦打到 stdout，就等于绕过了 L0–L3 的数据分级。
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from ..tracing import Span

__all__ = ["ConsoleExporter"]


class ConsoleExporter:
    """每个 span 打一行 JSON。属性按 key 排序，同一条 trace 两次跑出的行可逐字节比对。"""

    def __init__(self, stream: TextIO | None = None, *, indent: int | None = None) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._indent = indent

    async def export(self, spans: list[Span]) -> None:
        for item in spans:
            payload: dict[str, Any] = {
                "trace_id": item.trace_id,
                "span_id": item.span_id,
                "parent_span_id": item.parent_span_id,
                "name": item.name,
                "kind": item.kind,
                "status": item.status,
                "latency_ms": item.latency_ms,
                "attributes": dict(sorted(item.attributes.items())),
            }
            if item.error_code:
                payload["error_code"] = item.error_code
            if item.events:
                payload["events"] = [
                    {"name": e.name, "attributes": dict(sorted(e.attributes.items()))}
                    for e in item.events
                ]
            self._stream.write(
                json.dumps(payload, ensure_ascii=False, default=str, indent=self._indent) + "\n"
            )
        self._stream.flush()
