"""自动埋点模块。

**框架自动埋点，业务开发者不手动记日志**——这是可观测系统的第一条设计原则。
每个模块对应一类被观测对象，Span 语义与指标口径各自唯一。

| 模块 | Span | 关键指标 |
|---|---|---|
| `agent` | agent.run / agent.step.N / agent.action | 运行数、步数、耗时 |
| `llm` | gen_ai.chat | 请求、token、成本、TTFT、重试、降级 |
| `tool` | tool.execute.{name} | 调用数、耗时、状态 |
| `memory` | memory.read / memory.write | 命中、未命中、耗时 |
| `retrieval` | retrieval.rewrite / search / rerank | 召回、重排、**进入上下文** |
| `context` | context.build / compress | token 占比、排除、压缩 |
| `workflow` | workflow.node / guardrail / approval / checkpoint | 护栏、审批、断点 |

所有埋点都遵守三条：

1. **不记录正文**。只记受控标签、长度、指纹。要正文必须显式授权。
2. **失败不影响主链路**。埋点抛错最多丢一条观测，不能把请求打成 500。
3. **不阻断**。观测层只发现和记录，处置权在运行时策略层。
"""

from __future__ import annotations

from .agent import action_span, record_run_summary, run_span, step_span
from .context import context_build_span, context_compress_span, record_build, record_compress
from .llm import attempt_span, record_attempt, record_call, record_first_token, record_retries
from .memory import memory_read_span, memory_write_span, record_memory_read, record_memory_write
from .retrieval import (
    record_rerank,
    record_retrieval,
    record_rewrite,
    retrieval_rerank_span,
    retrieval_rewrite_span,
    retrieval_search_span,
)
from .tool import record_tool_call, tool_span
from .workflow import (
    approval_span,
    checkpoint_save_span,
    guardrail_span,
    record_approval,
    record_checkpoint,
    record_guardrail,
    record_workflow_node,
    workflow_node_span,
)

__all__ = [
    "action_span",
    "approval_span",
    "attempt_span",
    "checkpoint_save_span",
    "context_build_span",
    "context_compress_span",
    "guardrail_span",
    "memory_read_span",
    "memory_write_span",
    "record_approval",
    "record_attempt",
    "record_build",
    "record_call",
    "record_checkpoint",
    "record_compress",
    "record_first_token",
    "record_guardrail",
    "record_memory_read",
    "record_memory_write",
    "record_rerank",
    "record_retrieval",
    "record_retries",
    "record_rewrite",
    "record_run_summary",
    "record_tool_call",
    "record_workflow_node",
    "retrieval_rerank_span",
    "retrieval_rewrite_span",
    "retrieval_search_span",
    "run_span",
    "step_span",
    "tool_span",
    "workflow_node_span",
]
