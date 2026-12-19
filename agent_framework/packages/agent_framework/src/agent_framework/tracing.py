"""trace 的最小骨架（W2 D3）+ 四级语义（W13 / ADR-W13-01）。

为什么不上 OpenTelemetry
-----------------------
本周只需要回答一个问题：**一条请求能不能追到它内部每一次 LLM 调用**。
OTel 带来的是 sampler / batch processor / 跨进程 context propagation 那一整套，
W3 接 Langfuse 之前都属于"为还没出现的问题付复杂度"。
W13 把 §3.1 的四级 **语义** 落到了这套轻量 Span 上，但依旧不引 OTel SDK：
是否引入由 `OpenTelemetry.md` §10 检查单裁决。

所以这里只做四件克制的事：

1. 字段先定死（`trace_id / span_id / parent_span_id / latency_ms / attributes`），
   W3 换 `LangfuseExporter` 时业务代码一行都不用动。W13 追加 `kind / events / sampled`，
   是上位文档 §3.1/§3.2 的硬要求（ADR-W13-01 决策 1/3），语义名只从 `semantics.py` 取；
2. exporter 用协议 + 模块级单例，默认 `NoopExporter` —— **库不擅自连外部服务**；
3. `span()` 用 `try/finally` 保证异常路径也 export：失败调用恰恰是最需要 trace 的那批，
   静默丢掉等于把"为什么这次 502"永远埋在日志里；
4. `add_event()` 往**当前** span 挂事件，护栏 / HITL 链路不必为了打事件而持有 span 对象；
   没有当前 span 时静默跳过，绝不把观测动作变成业务异常。

非阻塞由 `exporters/pipeline.py::TracePipeline` 负责：`_safe_export` 仍 await 一次
`export()`，但 pipeline 的 `export()` 只入队、立即返回，网络 POST 在后台 drain 里做。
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

from .observability import (
    current_span_id,
    current_trace_id,
    new_trace_id,
    span_id_var,
    trace_id_var,
)
from .semantics import SpanKind
from .telemetry.scope import current_scope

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
    """Span 上的一个时间点标记（§3.2）。

    刻意不放正文：事件只回答"什么时候发生了什么"，完整内容在 attributes / 日志里。
    """

    name: str
    timestamp: float
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Span:
    """一个工作单元。字段刻意少：属性进 `attributes`，不在这里加列。"""

    # 同一次任务的全部 span 共享一个 id，导出时靠它聚成一条 trace。
    # 由 contextvar 传递，所以跨多次 LLM/工具调用是同一个值（W3 D4）。
    trace_id: str

    # 本 span 自己的标识，全局唯一。
    span_id: str

    # 父 span 的 id。None = 这条是根 span。导出端靠它还原调用树，
    # 丢了它整条 trace 会变成一堆并列的兄弟节点。
    parent_span_id: str | None

    # 操作名，四级语义：`agent.run` / `agent.step.{index}` / `gen_ai.chat` /
    # `tool.execute.{name}`。归因脚本按名字找"有没有 retrieval/tool span"。
    # 旧名 `llm.call` 只留在历史文档与旧报告，兼容映射见 semantics.LEGACY_NAMES。
    name: str

    # 墙钟时间（epoch 秒）用于和日志对齐；`latency_ms` 用 monotonic 算，不受校时影响。
    started_at: float
    latency_ms: float = 0.0

    # ok / error。失败 span 必须留下来，否则"失败率高但 trace 里全是成功"。
    status: str = "ok"
    error_code: str | None = None

    attributes: dict[str, Any] = field(default_factory=dict)

    # W13：语义类型 / Span Events / 采样标记。默认值保证旧调用点一行不改也能跑。
    kind: str = SpanKind.INTERNAL.value
    events: list[SpanEvent] = field(default_factory=list)
    sampled: bool = True
    # An external trace ID may be reused across concurrent requests.
    local_root_id: str = ""

    @property
    def group_key(self) -> tuple[str, str]:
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
    """出口。W3 的 LangfuseExporter 实现同一个方法即可。"""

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
