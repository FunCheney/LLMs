"""轻量 trace 骨架与四级语义。

不引入 OpenTelemetry SDK：这里只回答"一次请求能不能追到内部每一次模型调用"。
OTel 带来的是 sampler / batch processor / 跨进程传播那一整套部署面，
当前阶段用不上。四级语义直接落在 Span 上，导出时由 exporters 映射到
Langfuse / OTLP 等后端。

库本身只做四件事：

1. 结构字段固定（`trace_id / span_id / parent_span_id / latency_ms / attributes`），
   语义类型、Span Events 与采样裁决也在 Span 上；语义名只从 `semantics.py` 取，
   不为单个指标加字段；
2. exporter 是协议 + 模块级单例，默认 `NoopExporter` —— **库不擅自连外部服务**；
3. `span()` 用 `try/finally` 保证异常路径也导出：失败调用恰恰最需要 trace，
   静默丢掉等于把"为什么这次 502"永远埋在日志里；
4. `add_event()` 往**当前** Span 挂事件，调用方不必为了打事件而持有 Span 对象；
   没有当前 Span 时静默跳过，绝不把观测动作变成业务异常。

非阻塞由 `exporters/pipeline.py::TracePipeline` 负责：`_safe_export()` 仍 await
一次 `export()`，但 pipeline 只入队、立即返回，网络 POST 在后台 drain 里做。
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

from .context import (
    current_span_id,
    current_trace_id,
    new_trace_id,
    span_id_var,
    trace_id_var,
)
from .scope import current_scope
from .semantics import SpanKind

__all__ = [
    "InMemoryExporter",
    "NoopExporter",
    "Span",
    "SpanEvent",
    "TraceExporter",
    "add_event",
    "configure_exporter",
    "current_exporter",
    "current_span",
    "new_span_id",
    "span",
]

_LOG = logging.getLogger("agent_framework.trace")


def new_span_id() -> str:
    return "span_" + uuid4().hex[:12]


@dataclass(slots=True)
class SpanEvent:
    """Span 上的一个时间点标记，只回答"什么时候发生了什么"。

    不存正文：完整内容在 `attributes`，异常栈在日志里。
    否则事件本身会变成第二个不受控的数据出口。
    """

    # 事件名，走统一语义表，不用动态内容（避免看板基数爆炸）。
    name: str

    # 墙钟时间（epoch 秒），用于和日志按时间对齐。
    timestamp: float

    # 这次事件的少量结构化属性；`add_event()` 会丢掉值为 None 的项。
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Span:
    """一次工作的时间区间，同时也是 trace 树上的一个节点。

    结构字段固定下来，其余语义信息一律放 `attributes`，不为单个指标加列。
    它记录的是过程——谁调用了谁、花了多久、发生了什么；结果由 Execution
    与 Trajectory 表达，走另一条独立的持久化链路。
    """

    # 同一次任务的全部 Span 共享这个值，导出端靠它聚成一条 trace。
    # 由 ContextVar 传递，跨多次模型与工具调用保持不变；上游没给 trace 时
    # `span()` 会兜底新建，避免后台任务产出空 trace_id 的孤儿 Span。
    trace_id: str

    # 本 Span 的唯一标识，由 `new_span_id()` 生成。
    span_id: str

    # 父 Span 的 id；None 表示根。导出端靠它还原调用树，
    # 缺失会让整条 trace 退化成一堆并列的兄弟节点。
    parent_span_id: str | None

    # 操作名，四级语义：`agent.run` / `agent.step.{index}` / `gen_ai.chat` /
    # `tool.execute.{name}`。取有限集合而不是动态内容，便于归因脚本按名检索。
    name: str

    # 开始时刻（epoch 秒，墙钟），用于和日志按时间对齐。
    started_at: float

    # 耗时（毫秒），由 `span()` 用单调时钟计算，不受系统校时影响。
    # 异常路径也会在 finally 里闭合这个字段，不会留下半截 Span。
    latency_ms: float = 0.0

    # ok / error。未捕获异常时 `span()` 自动置 error；失败 Span 必须保留，
    # 否则会出现"失败率很高但 trace 里全是成功"的假象。
    status: str = "ok"

    # 稳定的错误码，导出时写进 OTLP status.message；
    # 异常对象本身不落盘，只把类型名放进 `attributes["error"]`。
    error_code: str | None = None

    # 语义属性表：token、成本、状态等都放这里。`span()` 会合并显式传入的
    # `attributes` 字典与关键字参数，并丢弃值为 None 的项。
    attributes: dict[str, Any] = field(default_factory=dict)

    # 导出类型，决定在 Langfuse 里呈现为 agent / generation / tool / retriever / span。
    # 取值来自 `semantics.SpanKind` 的语义名，不是 OTel 的数值 kind。
    kind: str = SpanKind.INTERNAL.value

    # Span 内的时间点标记，按发生顺序排列；只记事件名与少量结构化属性。
    events: list[SpanEvent] = field(default_factory=list)

    # 采样裁决结果。由 pipeline 在整棵树的根 Span 到达后统一写入，
    # 裁决为 False 的 Span 不进导出队列。
    sampled: bool = True

    # 本进程内这棵 Span 树的根 id：根 Span 用自己的 span_id，子节点逐级继承。
    # 外部传入的 trace_id 可能被并发请求复用，分组必须用 (trace_id, local_root_id)，
    # 否则不相干的请求会被并成同一棵树。
    local_root_id: str = ""

    @property
    def group_key(self) -> tuple[str, str]:
        """导出端按这棵局部树分组，等根 Span 到达后一次性裁决采样。"""
        return self.trace_id, self.local_root_id

    def add_event(self, name: str, **attributes: Any) -> None:
        """挂一个事件。属性里的 `None` 直接丢掉，避免看板里出现一堆 null。"""
        self.events.append(
            SpanEvent(
                name=name,
                timestamp=time.time(),
                attributes={k: v for k, v in attributes.items() if v is not None},
            )
        )


# 当前 span 对象（不只是 id）。`add_event()` 靠它找到"该往谁身上挂"，
# 而 `emit()` 仍只读 `span_id_var` —— 两者互不干扰。
current_span_var: ContextVar[Span | None] = ContextVar("current_span", default=None)


def current_span() -> Span | None:
    return current_span_var.get()


def add_event(name: str, **attributes: Any) -> None:
    """往当前 span 挂事件；没有当前 span 时静默返回。

    护栏 / HITL 可能在任何上下文里被调到（离线脚本、单测、没有 root span 的后台任务）。
    让它们为了打一个事件去 import 并传递 Span 对象，等于把观测侵入业务接口。
    """
    item = current_span_var.get()
    if item is not None:
        item.add_event(name, **attributes)


class TraceExporter(Protocol):
    """Span 出口协议。具体后端（Langfuse / OTLP / Console / Memory）各自实现。"""

    async def export(self, spans: list[Span]) -> None: ...


class NoopExporter:
    """默认出口：什么都不做。

    这不是"没实现"，是刻意的默认值：`import agent_framework` 不该产生网络连接，
    也不该在 pytest 里往某个 collector 打数据包。
    """

    async def export(self, spans: list[Span]) -> None:
        return None


class InMemoryExporter:
    """测试与本地排查用：收进列表，进程退出即丢。"""

    def __init__(self) -> None:
        # 收到的全部 span，按导出顺序追加。测试里用 `by_name` 过滤，不要按下标取——
        # 下标依赖执行顺序，改一处埋点就会让断言莫名其妙地红。
        self.spans: list[Span] = []

    async def export(self, spans: list[Span]) -> None:
        self.spans.extend(spans)

    def by_name(self, name: str) -> list[Span]:
        return [item for item in self.spans if item.name == name]


_exporter: TraceExporter = NoopExporter()


def configure_exporter(exporter: TraceExporter | None = None) -> TraceExporter:
    """换出口。返回上一个，方便测试里用完还原（避免用例之间互相污染）。"""

    global _exporter

    previous = _exporter
    _exporter = exporter or NoopExporter()

    return previous


def current_exporter() -> TraceExporter:
    return _exporter


async def _safe_export(spans: list[Span]) -> None:
    """export 失败绝不影响主流程。

    trace 是观测手段，不是业务依赖：收集端挂了就把线上请求打成 500，
    比没有 trace 糟糕得多。

    _exporter 是一个 TraceExporter 协议变量，默认 NoopExporter()；服务通过 create_app() 装配后，它被替换成 TracePipeline，
    所以 _safe_export 里的 await _exporter.export(spans) 实际执行的是 TracePipeline.export()——它只把 span 脱敏后入内存队列，
    立即返回，绝不 await 网络。真正的 HTTP 上报在后台任务里完成。

    build_pipeline(settings)（exporters/pipeline.py:281）返回 TracePipeline(delegate=build_exporter(settings), ...)；
    而 build_exporter()（exporters/langfuse.py:364）缺 Langfuse key 就返回 NoopExporter()，有 key 才返回 LangfuseExporter。
    """

    try:

        await _exporter.export(spans)
    except Exception:  # noqa: BLE001 - 故意兜住所有收集端异常
        _LOG.warning("trace export failed spans=%d", len(spans), exc_info=True)


@asynccontextmanager
async def span(
    name: str,
    *,
    kind: str = SpanKind.INTERNAL.value,
    parent_span_id: str | None = None,
    force_root: bool = False,
    attributes: dict[str, Any] | None = None,
    **extra: Any,
) -> AsyncIterator[Span]:
    """开一个 span，退出时算延迟并交给 exporter。

    - `parent_span_id` 默认取自 contextvar，所以嵌套调用自动成树；
      `force_root=True` 用于并发子任务需要独立根节点时；
    - 没有 trace_id 时**兜底新建**：后台任务/脚本不经过中间件，
      不兜底就会产出 `trace_id=""` 的孤儿 span；
    - `attributes` 是显式属性字典，直接 kwargs（`task=...`）也会并进去。
      分开写是为了不让动态属性被当成 `kind` / `force_root` 这类控制参数；
    - `None` 的属性直接丢掉，避免看板里出现一堆 `null` 列。
    """

    trace_token = None
    trace_id = current_trace_id()

    if not trace_id:
        trace_id = new_trace_id()
        trace_token = trace_id_var.set(trace_id)

    parent = (
        None
        if force_root
        else (parent_span_id if parent_span_id is not None else (current_span_id() or None))
    )

    merged: dict[str, Any] = {**(attributes or {}), **extra}
    scope = current_scope()
    if scope is not None:
        merged.update(scope.attributes())
    item = Span(
        trace_id=trace_id,
        span_id=new_span_id(),
        parent_span_id=parent,
        name=name,
        started_at=time.time(),
        attributes={
            key: value for key, value in merged.items() if value is not None
        },
        kind=kind,
    )

    outer = current_span()
    if parent is None:
        item.local_root_id = item.span_id
    elif outer is not None and outer.trace_id == trace_id:
        item.local_root_id = outer.local_root_id
    span_token = span_id_var.set(item.span_id)
    current_token = current_span_var.set(item)
    started = time.perf_counter()

    try:
        yield item
    except BaseException as exc:
        # 记下异常类型就够：完整栈在日志里，span 里塞栈会让 trace 体积失控。
        item.status = "error"
        item.attributes.setdefault("error", type(exc).__name__)
        raise
    finally:
        item.latency_ms = round((time.perf_counter() - started) * 1000, 3)
        current_span_var.reset(current_token)
        span_id_var.reset(span_token)

        if trace_token is not None:
            trace_id_var.reset(trace_token)

        await _safe_export([item])
