"""遥测处理链：脱敏 → 采样 → 批处理 → 聚合。

顺序不能换：

1. **脱敏最先**——正文一旦进队列，所有出口都能拿到它；
2. **采样在根结束时**——按 trace 整棵裁决，绝不按单 span；
3. **批处理在采样之后**——被丢弃的 trace 不该占队列；
4. **聚合只写根属性**——不发第二条日志，避免两套口径。

这个包里的每个模块都可以单独用。`pipeline.py` 是它们在 Trace 出口上的组合。
"""

from __future__ import annotations

from .aggregation import SpanAggregate, aggregate_spans, apply_to_root, apply_usage
from .batching import AsyncBatcher
from .redaction import DataLevel, RedactionPolicy, Redactor, classify_key, fingerprint
from .sampling import SamplingDecision, TailSampler, should_keep

__all__ = [
    "AsyncBatcher",
    "DataLevel",
    "RedactionPolicy",
    "Redactor",
    "SamplingDecision",
    "SpanAggregate",
    "TailSampler",
    "aggregate_spans",
    "apply_to_root",
    "apply_usage",
    "classify_key",
    "fingerprint",
    "should_keep",
]
