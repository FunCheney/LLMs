"""观测后端实现集合。

**协议与厂商解耦**：所有实现都满足 `tracing.TraceExporter` 的 `export(spans)`，
业务代码不感知后端。换后端只改装配，不改埋点。

| 实现 | 用途 |
|---|---|
| `langfuse` | LLM 观测主线：Prompt、模型调用、Score |
| `otlp`     | OpenTelemetry Collector，跨服务链路 |
| `console`  | 本地排查，直接打印 |
| `memory`   | 测试与进程内断言 |
| `pipeline` | 非阻塞批量 + 按 trace 尾部采样，包住任意真实出口 |

`pipeline` 不是后端而是**管线**：它同样实现 `TraceExporter`，
`export()` 只入队立即返回，网络在后台 drain 里做。
"""

from __future__ import annotations

from .base import ExporterHealth, NoopExporter, TraceExporter
from .console import ConsoleExporter
from .langfuse import LangfuseExporter, build_exporter
from .memory import MemoryExporter
from .otlp import OtlpExporter
from .pipeline import TracePipeline, build_pipeline

__all__ = [
    "ConsoleExporter",
    "ExporterHealth",
    "LangfuseExporter",
    "MemoryExporter",
    "NoopExporter",
    "OtlpExporter",
    "TraceExporter",
    "TracePipeline",
    "build_exporter",
    "build_pipeline",
]
