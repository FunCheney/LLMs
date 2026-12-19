"""W13：TracePipeline 采样/批量/降级 + Langfuse 语义映射。

上半组守 ADR-W13-01 决策 4（R2 / C8）：导出不阻塞主链路、按**整条 trace**
裁决而不是按单 span、错误与慢请求 100% 保留、队列有界。
下半组守决策 6（C7）：`langfuse.observation.type` / Span Events / 主体维度 /
run 级聚合都从 `semantics.py` 映射，正文默认只留指纹。

全程用内存 delegate 与 `httpx.MockTransport`，不打真实网络。
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from agent_framework.config import Settings
from agent_framework.observability.exporters.langfuse import LangfuseExporter, build_exporter
from agent_framework.observability.exporters.pipeline import TracePipeline, build_pipeline
from agent_framework.observability.semantics import (
    A_FINISH_REASON,
    A_SAMPLED,
    A_SESSION_ID,
    A_TENANT_ID,
    A_TOTAL_COST,
    A_TOTAL_LATENCY_MS,
    A_TOTAL_STEPS,
    A_TOTAL_TOKENS,
    A_USER_ID,
    AGENT_RUN,
    EVENT_FIRST_TOKEN,
    GEN_AI_CHAT,
    GEN_AI_USAGE_INPUT,
    GEN_AI_USAGE_OUTPUT,
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    LANGFUSE_OBSERVATION_TYPE,
    SpanKind,
    step_name,
    tool_name,
)
from agent_framework.observability.tracing import Span, SpanEvent
from pydantic import SecretStr


def _span(
    *,
    trace_id: str = "t1",
    span_id: str = "s1",
    parent: str | None = None,
    name: str = GEN_AI_CHAT,
    kind: str = SpanKind.GENERATION,
    latency_ms: float = 10.0,
    status: str = "ok",
    attributes: dict[str, Any] | None = None,
    events: list[SpanEvent] | None = None,
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent,
        name=name,
        started_at=1_700_000_000.0,
        latency_ms=latency_ms,
        status=status,
        attributes=dict(attributes or {}),
        kind=kind,
        events=list(events or []),
    )


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class _Collector:
    """内存 delegate：`delay` 用来证明 `pipeline.export()` 没有 await 网络。"""

    def __init__(self, *, delay: float = 0.0) -> None:
        self.batches: list[list[Span]] = []
        self.closed = False
        self.delay = delay

    async def export(self, spans: list[Span]) -> None:
        if self.delay:
            await asyncio.sleep(self.delay)
        self.batches.append(list(spans))

    async def aclose(self) -> None:
        self.closed = True

    @property
    def all_spans(self) -> list[Span]:
        return [item for batch in self.batches for item in batch]


class _Recorder:
    def __init__(self) -> None:
        self.bodies: list[dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.bodies.append(json.loads(request.content))
            return httpx.Response(207, json={"successes": []})

        return httpx.MockTransport(handler)


def _exporter(recorder: _Recorder, **kwargs: Any) -> LangfuseExporter:
    return LangfuseExporter(
        host="https://langfuse.test",
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        transport=recorder.transport(),
        **kwargs,
    )


def _batch(recorder: _Recorder) -> list[dict[str, Any]]:
    """W16：legacy batch events 已换成 OTLP `resourceSpans`。"""

    assert recorder.bodies, "exporter 没有发出请求"
    return [
        item
        for resource in recorder.bodies[0]["resourceSpans"]
        for scope in resource.get("scopeSpans", [])
        for item in scope.get("spans", [])
    ]


def _span_bodies(recorder: _Recorder) -> dict[str, dict[str, Any]]:
    """按项目内的 span_id（写进 attribute）索引，OTLP spanId 是 hex。"""

    return {_value(item, "agent_framework.span_id"): item for item in _batch(recorder)}


def _value(span: dict[str, Any], key: str) -> Any:
    wrapped = {item["key"]: item["value"] for item in span.get("attributes", [])}[key]
    return next(iter(wrapped.values()))


# --------------------------------------------------------------------------- #
# 1. TracePipeline：整树裁决 / 采样 / 有界队列 / 非阻塞
# --------------------------------------------------------------------------- #


async def test_pipeline_waits_for_root_before_flushing_whole_trace() -> None:
    """子 span 先到不能导出半棵树：root 到达才一次性裁决整条 trace。"""

    collector = _Collector()
    pipeline = TracePipeline(collector, sample_ratio=1.0, flush_interval_s=0.0)

    await pipeline.export(
        [
            _span(
                trace_id="tree",
                span_id="step",
                parent="root",
                name=step_name(1),
                kind=SpanKind.AGENT,
            )
        ]
    )
    assert collector.all_spans == []
    assert pipeline.pending_traces == 1

    await pipeline.export(
        [
            _span(
                trace_id="tree",
                span_id="root",
                parent=None,
                name=AGENT_RUN,
                kind=SpanKind.AGENT,
            )
        ]
    )
    await pipeline.flush()

    assert {item.span_id for item in collector.all_spans} == {"step", "root"}
    assert all(item.sampled for item in collector.all_spans)
    assert pipeline.pending_traces == 0


async def test_pipeline_keeps_error_and_slow_traces_at_zero_ratio() -> None:
    """采样率压到 0，错误与慢请求仍然 100% 保留（排障时最需要的那批）。"""

    collector = _Collector()
    pipeline = TracePipeline(
        collector, sample_ratio=0.0, slow_threshold_ms=100.0, flush_interval_s=60.0
    )

    await pipeline.export([_span(trace_id="err", span_id="e", parent=None, status="error")])
    await pipeline.export([_span(trace_id="slow", span_id="s", parent=None, latency_ms=500.0)])
    await pipeline.export([_span(trace_id="ok", span_id="o", parent=None, latency_ms=1.0)])
    await pipeline.flush()

    assert {item.trace_id for item in collector.all_spans} == {"err", "slow"}
    assert pipeline.discarded_traces == 1


async def _kept_ids(ratio: float) -> set[str]:
    collector = _Collector()
    pipeline = TracePipeline(collector, sample_ratio=ratio, flush_interval_s=60.0)

    for index in range(20):
        await pipeline.export(
            [
                _span(
                    trace_id=f"t{index}",
                    span_id=f"s{index}",
                    parent=None,
                    latency_ms=1.0,
                )
            ]
        )
    await pipeline.flush()

    return {item.trace_id for item in collector.all_spans}


async def test_pipeline_sampling_is_deterministic() -> None:
    """`sha256(trace_id)` 抽样：同一批 trace 重跑结论一致，不靠随机数。"""

    first = await _kept_ids(0.5)
    second = await _kept_ids(0.5)

    assert first == second
    assert 0 < len(first) < 20
    assert await _kept_ids(1.0) == {f"t{index}" for index in range(20)}


async def test_pipeline_bounded_queue_drops_oldest() -> None:
    """队列写满丢最旧并计数：绝不 OOM，也绝不阻塞主链路。"""

    collector = _Collector()
    pipeline = TracePipeline(
        collector,
        max_queue=2,
        batch_size=1,
        sample_ratio=1.0,
        flush_interval_s=60.0,
    )
    group = [
        _span(
            trace_id="q",
            span_id="s0",
            parent=None,
            name=AGENT_RUN,
            kind=SpanKind.AGENT,
        ),
        *[_span(trace_id="q", span_id=f"s{index}", parent="s0") for index in range(1, 5)],
    ]
    await pipeline.export(group)

    assert pipeline.dropped == 3
    await pipeline.flush()
    assert pipeline.exported_spans == 2
    assert len(collector.all_spans) == 2


async def test_pipeline_export_never_awaits_network() -> None:
    collector = _Collector(delay=0.1)
    pipeline = TracePipeline(collector, sample_ratio=1.0, flush_interval_s=0.0)

    started = time.perf_counter()
    await pipeline.export([_span(span_id="root", parent=None, name=AGENT_RUN, kind=SpanKind.AGENT)])
    elapsed = time.perf_counter() - started

    assert elapsed < 0.05, f"export 阻塞了主链路 {elapsed:.3f}s"
    assert collector.batches == []
    await pipeline.flush()
    assert len(collector.all_spans) == 1


async def test_pipeline_aggregates_run_metrics_on_root() -> None:
    """成本 / token / 步数向 root 聚合（§3.1），不发第二条结构化日志。"""

    collector = _Collector()
    pipeline = TracePipeline(collector, sample_ratio=1.0, flush_interval_s=60.0)
    root = _span(
        span_id="root",
        parent=None,
        name=AGENT_RUN,
        kind=SpanKind.AGENT,
        latency_ms=42.0,
    )
    step = _span(span_id="step", parent="root", name=step_name(1), kind=SpanKind.AGENT)
    tool = _span(
        span_id="tool",
        parent="step",
        name=tool_name("web_search"),
        kind=SpanKind.TOOL,
    )
    gen = _span(
        span_id="gen",
        parent="step",
        attributes={
            GEN_AI_USAGE_INPUT: 30,
            GEN_AI_USAGE_OUTPUT: 20,
            "cost": 0.25,
        },
    )
    await pipeline.export([step, tool, gen, root])
    await pipeline.flush()

    assert root.attributes[A_TOTAL_STEPS] == 1
    assert root.attributes[A_TOTAL_TOKENS] == 50
    assert root.attributes[A_TOTAL_COST] == 0.25
    assert root.attributes[A_TOTAL_LATENCY_MS] == 42.0
    assert root.attributes[A_SAMPLED] is True
    assert collector.all_spans


async def test_pipeline_aclose_drains_and_closes_delegate() -> None:
    collector = _Collector()
    pipeline = TracePipeline(collector, sample_ratio=1.0, flush_interval_s=60.0)
    await pipeline.export([_span(span_id="root", parent=None, name=AGENT_RUN, kind=SpanKind.AGENT)])
    await pipeline.aclose()

    assert collector.closed is True
    assert len(collector.all_spans) == 1

    # 关闭后不再入队：lifespan 里"先排空再关"的顺序不会被事后 span 破坏
    await pipeline.export(
        [_span(span_id="after", parent=None, name=AGENT_RUN, kind=SpanKind.AGENT)]
    )
    await pipeline.flush()
    assert len(collector.all_spans) == 1


async def test_build_pipeline_wires_settings_to_sampling() -> None:
    settings = _settings(
        trace_sample_ratio=0.0,
        trace_slow_threshold_ms=50.0,
        trace_max_queue=8,
    )
    collector = _Collector()
    pipeline = build_pipeline(settings, delegate=collector)

    await pipeline.export([_span(trace_id="fast", span_id="f", parent=None, latency_ms=1.0)])
    await pipeline.export([_span(trace_id="slow", span_id="s", parent=None, latency_ms=500.0)])
    await pipeline.flush()

    assert {item.trace_id for item in collector.all_spans} == {"slow"}


# --------------------------------------------------------------------------- #
# 2. Langfuse：语义映射 / 主体维度 / 隐私默认
# --------------------------------------------------------------------------- #


async def test_langfuse_maps_observation_type_and_events() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder)
    gen = _span(
        span_id="gen",
        parent="root",
        events=[
            SpanEvent(
                name=EVENT_FIRST_TOKEN,
                timestamp=1_700_000_000.0,
                attributes={"latency_ms": 12.5},
            )
        ],
    )
    await exporter.export(
        [
            _span(
                span_id="root",
                parent=None,
                name=AGENT_RUN,
                kind=SpanKind.AGENT,
            ),
            gen,
            _span(
                span_id="tool",
                parent="root",
                name=tool_name("web_search"),
                kind=SpanKind.TOOL,
            ),
        ]
    )

    bodies = _span_bodies(recorder)
    assert _value(bodies["root"], LANGFUSE_OBSERVATION_TYPE) == "agent"
    assert _value(bodies["gen"], LANGFUSE_OBSERVATION_TYPE) == "generation"
    assert _value(bodies["tool"], LANGFUSE_OBSERVATION_TYPE) == "tool"
    # W16：Span Events 走 OTLP 原生 events[]，不再塞进 metadata。
    events = bodies["gen"]["events"]
    assert events[0]["name"] == EVENT_FIRST_TOKEN
    assert _value(events[0], "latency_ms") == 12.5


async def test_langfuse_trace_metadata_has_subject_and_run_aggregates() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder)
    root = _span(
        span_id="root",
        parent=None,
        name=AGENT_RUN,
        kind=SpanKind.AGENT,
        attributes={
            A_SESSION_ID: "sess_1",
            A_USER_ID: "user_1",
            A_TENANT_ID: "tenant_1",
            A_FINISH_REASON: "completed",
            A_TOTAL_STEPS: 3,
            A_TOTAL_TOKENS: 100,
            A_TOTAL_COST: 0.5,
        },
    )
    await exporter.export([root])

    # W16：v4 observations-first，trace 级维度复制到每个 span；
    # root 的 name 通过 langfuse.trace.name 下发。
    body = _span_bodies(recorder)["root"]
    assert _value(body, "langfuse.trace.name") == AGENT_RUN
    assert _value(body, "langfuse.session.id") == "sess_1"
    assert _value(body, "langfuse.user.id") == "user_1"
    assert _value(body, A_TENANT_ID) == "tenant_1"
    assert _value(body, "langfuse.trace.metadata.agent.total_steps") == "3"
    assert _value(body, "langfuse.trace.metadata.agent.finish_reason") == "completed"


async def test_langfuse_fingerprints_ai_content_by_default() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder)
    await exporter.export(
        [
            _span(
                span_id="gen",
                parent=None,
                attributes={
                    LANGFUSE_OBSERVATION_INPUT: "用户的隐私输入",
                    LANGFUSE_OBSERVATION_OUTPUT: "模型回答正文",
                    "arguments": "{'query': 'secret'}",
                },
            )
        ]
    )

    body = _span_bodies(recorder)["gen"]
    attrs = {item["key"]: next(iter(item["value"].values())) for item in body["attributes"]}
    payload = json.dumps(attrs, ensure_ascii=False)
    assert "用户的隐私输入" not in payload
    assert "模型回答正文" not in payload
    assert json.loads(attrs[LANGFUSE_OBSERVATION_INPUT])["len"] == len("用户的隐私输入")
    assert "sha256" in json.loads(attrs["arguments"])


async def test_langfuse_capture_content_opt_in_writes_input_output() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder, capture_content=True)
    await exporter.export(
        [
            _span(
                span_id="gen",
                parent=None,
                attributes={
                    LANGFUSE_OBSERVATION_INPUT: "hello",
                    LANGFUSE_OBSERVATION_OUTPUT: "world",
                },
            )
        ]
    )

    body = _span_bodies(recorder)["gen"]
    assert _value(body, LANGFUSE_OBSERVATION_INPUT) == "hello"
    assert _value(body, LANGFUSE_OBSERVATION_OUTPUT) == "world"


async def test_build_exporter_honours_settings_capture_content() -> None:
    """生产路径只有一个开关：`Settings.langfuse_capture_content`。"""

    recorder = _Recorder()
    settings = _settings(
        langfuse_public_key=SecretStr("pk-lf-test"),
        langfuse_secret_key=SecretStr("sk-lf-test"),
        langfuse_host="https://langfuse.test",
        langfuse_capture_content=True,
    )
    exporter = build_exporter(settings, transport=recorder.transport())
    assert isinstance(exporter, LangfuseExporter)
    await exporter.export(
        [
            _span(
                span_id="gen",
                parent=None,
                attributes={LANGFUSE_OBSERVATION_INPUT: "hello"},
            )
        ]
    )
    assert _value(_span_bodies(recorder)["gen"], LANGFUSE_OBSERVATION_INPUT) == "hello"

    recorder_off = _Recorder()
    settings_off = _settings(
        langfuse_public_key=SecretStr("pk-lf-test"),
        langfuse_secret_key=SecretStr("sk-lf-test"),
        langfuse_host="https://langfuse.test",
    )
    exporter_off = build_exporter(settings_off, transport=recorder_off.transport())
    await exporter_off.export(
        [
            _span(
                span_id="gen2",
                parent=None,
                attributes={LANGFUSE_OBSERVATION_INPUT: "hello"},
            )
        ]
    )
    body_off = _span_bodies(recorder_off)["gen2"]
    attrs_off = {item["key"]: next(iter(item["value"].values())) for item in body_off["attributes"]}
    assert LANGFUSE_OBSERVATION_INPUT in attrs_off
    assert json.loads(attrs_off[LANGFUSE_OBSERVATION_INPUT])["len"] == 5
