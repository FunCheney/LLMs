"""观测后端的实现集合。

当前只有 Langfuse。目录名用 `exporters/` 而不是任务书里的 `tracing/`：
`tracing.py` 是一个模块，同名建包会把它整个遮住（Python 会优先取包），
而"改协议签名"是本周明令禁止的事。**协议不动，只加实现。**

W13 增加 `pipeline.py`：`TracePipeline` 同样实现 `TraceExporter.export(spans)`，
负责非阻塞批量与按 trace 采样，真实出口仍由 `build_exporter()` 决定。
"""

from .langfuse import LangfuseExporter, build_exporter
from .pipeline import TracePipeline, build_pipeline

__all__ = [
    "LangfuseExporter",
    "TracePipeline",
    "build_exporter",
    "build_pipeline",
]
