"""观测后端协议与共享工具。

**协议与厂商解耦**：`tracing.TraceExporter` 只声明 `export(spans)`。
Langfuse、OTLP、Console、Memory 都是它的实现，业务代码不感知后端。

这里放两样东西：

1. `TraceExporter` 协议的重导出，让后端实现只依赖本包，不反向依赖 `tracing`；
2. `ExporterHealth` —— 观测系统自身的健康计数。普通遥测允许丢弃，
   但"丢了多少"必须可见，否则丢数据这件事本身不可观测。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..tracing import NoopExporter, TraceExporter

__all__ = ["ExporterHealth", "NoopExporter", "TraceExporter"]


@dataclass(slots=True)
class ExporterHealth:
    """一个出口的自身健康计数。

    观测系统也需要被观测。后端挂了、队列满了、脱敏出错了——这些如果不计数，
    表现为"trace 变少了"，而"变少"和"没发生"在看板上是同一件事。

    字段口径：

    - `exported`        成功交给 delegate 的 span 数
    - `export_errors`   delegate 抛错的次数（异常本身不外泄）
    - `export_seconds`  累计导出耗时，用单调时钟量
    - `dropped`         队列满被迫丢弃的 span 数
    - `buffered`        当前待发送量
    """

    exported: int = 0
    export_errors: int = 0
    export_seconds: float = 0.0
    dropped: int = 0
    buffered: int = 0
    redaction_errors: int = 0
    extra: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {
            "exported": float(self.exported),
            "export_errors": float(self.export_errors),
            "export_seconds": round(self.export_seconds, 6),
            "dropped": float(self.dropped),
            "buffered": float(self.buffered),
            "redaction_errors": float(self.redaction_errors),
            **{k: float(v) for k, v in self.extra.items()},
        }
