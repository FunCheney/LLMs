"""Langfuse exporter 的测试（W3 D4 / Gate 6「trace 落地 + 缺 key 自动降级」）。

三组断言对应三条纪律：

1. **缺 key 降级**：没有账号的机器必须能跑完整套测试与评测；
2. **隐私边界**：prompt 全文绝不上报，只报长度与哈希；
3. **失败不冒泡**：观测后端挂了，业务请求照常（连续失败后自禁用）。

全程用 `httpx.MockTransport`，不打真实网络。

W16：Langfuse Cloud 下线了 legacy ingestion（410），exporter 改走 OTLP/HTTP
`/api/public/otel/v1/traces`。断言跟着改为校验 OTLP JSON（resourceSpans /
spanId / parentSpanId / attributes），但三条纪律一条没松。
W13 的四级命名仍取 `semantics.py`，语义映射另见 `tests/w13/`。
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx
import pytest
from agent_framework.config import Settings
from agent_framework.observability.exporters.langfuse import LangfuseExporter, build_exporter
from agent_framework.observability.semantics import AGENT_RUN, GEN_AI_CHAT, SpanKind
from agent_framework.observability.tracing import NoopExporter, Span, configure_exporter, span
from pydantic import SecretStr


def _span(
    *,
    trace_id: str = "trace_1",
    span_id: str = "span_1",
    parent: str | None = None,
    name: str = GEN_AI_CHAT,
    attributes: dict[str, Any] | None = None,
    status: str = "ok",
) -> Span:
    return Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_span_id=parent,
        name=name,
        started_at=1_700_000_000.0,
        latency_ms=12.5,
        status=status,
        attributes=attributes or {},
    )


def _settings(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class _Recorder:
    """收集 exporter 发出去的请求体。"""

    def __init__(self, *, status: int = 207, fail: bool = False) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.requests: list[httpx.Request] = []
        self._status = status
        self._fail = fail

    def transport(self) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)

            if self._fail:
                raise httpx.ConnectError("boom", request=request)

            self.bodies.append(json.loads(request.content))

            return httpx.Response(self._status, json={})

        return httpx.MockTransport(handler)


def _exporter(recorder: _Recorder, **kwargs: Any) -> LangfuseExporter:
    return LangfuseExporter(
        host="https://langfuse.test",
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        transport=recorder.transport(),
        **kwargs,
    )


def _spans(recorder: _Recorder) -> list[dict[str, Any]]:
    """把 OTLP payload 摊平成 span 列表。"""

    assert recorder.bodies, "exporter 没有发出请求"
    return [
        item
        for resource in recorder.bodies[0]["resourceSpans"]
        for scope in resource.get("scopeSpans", [])
        for item in scope.get("spans", [])
    ]


def _attrs(span: dict[str, Any]) -> dict[str, Any]:
    return {item["key"]: item["value"] for item in span.get("attributes", [])}


def _value(span: dict[str, Any], key: str) -> Any:
    wrapped = _attrs(span)[key]
    return next(iter(wrapped.values()))


# --------------------------------------------------------------------------- #
# 降级
# --------------------------------------------------------------------------- #


def test_build_exporter_without_keys_returns_noop() -> None:
    exporter = build_exporter(_settings())

    assert isinstance(exporter, NoopExporter)


def test_build_exporter_with_partial_keys_returns_noop() -> None:
    """只配了 public key（常见的手滑）也要降级，不能带着空密钥去请求。"""

    exporter = build_exporter(_settings(langfuse_public_key=SecretStr("pk-lf-test")))

    assert isinstance(exporter, NoopExporter)


def test_build_exporter_with_keys_returns_langfuse() -> None:
    exporter = build_exporter(
        _settings(
            langfuse_public_key=SecretStr("pk-lf-test"),
            langfuse_secret_key=SecretStr("sk-lf-test"),
            langfuse_host="https://langfuse.test",
        )
    )

    assert isinstance(exporter, LangfuseExporter)


async def test_export_failure_does_not_raise() -> None:
    """观测后端挂了，业务请求必须照常。"""

    recorder = _Recorder(fail=True)
    exporter = _exporter(recorder)

    await exporter.export([_span()])  # 不抛即通过


async def test_exporter_self_disables_after_repeated_failures() -> None:
    """连续失败 3 次后自禁用：否则每个请求都等满超时，比丢 trace 更糟。"""

    recorder = _Recorder(fail=True)
    exporter = _exporter(recorder)

    for _ in range(3):
        await exporter.export([_span()])

    assert exporter.disabled is True
    assert len(recorder.requests) == 3

    await exporter.export([_span()])
    assert len(recorder.requests) == 3  # 已禁用，不再发请求


async def test_http_error_status_triggers_degradation() -> None:
    recorder = _Recorder(status=500)
    exporter = _exporter(recorder)

    await exporter.export([_span()])

    assert exporter.disabled is False
    assert len(recorder.requests) == 1


# --------------------------------------------------------------------------- #
# 载荷
# --------------------------------------------------------------------------- #


async def test_payload_groups_spans_by_trace() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export(
        [
            _span(trace_id="trace_a", span_id="span_1", name=AGENT_RUN),
            _span(
                trace_id="trace_a",
                span_id="span_2",
                parent="span_1",
                name=GEN_AI_CHAT,
            ),
            _span(trace_id="trace_b", span_id="span_3", name=AGENT_RUN),
        ]
    )

    spans = _spans(recorder)
    assert len(spans) == 3
    assert {_value(span, "agent_framework.trace_id") for span in spans} == {"trace_a", "trace_b"}
    assert len({span["traceId"] for span in spans}) == 2


async def test_span_tree_keeps_parent_link() -> None:
    """`parent_span_id` 必须映射成 OTLP `parentSpanId`，否则树上全是孤儿。"""

    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export(
        [
            _span(trace_id="trace_a", span_id="span_1", name=AGENT_RUN),
            _span(
                trace_id="trace_a",
                span_id="span_2",
                parent="span_1",
                name=GEN_AI_CHAT,
            ),
        ]
    )

    spans = _spans(recorder)
    by_internal_id = {_value(span, "agent_framework.span_id"): span for span in spans}
    assert "parentSpanId" not in by_internal_id["span_1"]
    assert by_internal_id["span_2"]["parentSpanId"] == by_internal_id["span_1"]["spanId"]


async def test_error_span_is_exported_as_error_status() -> None:
    """失败 span 必须留在 trace 里——W2 的 `finally export` 就是为这条。"""

    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span(status="error", name=GEN_AI_CHAT)])

    assert _spans(recorder)[0]["status"]["code"] == "STATUS_CODE_ERROR"


async def test_authorization_header_is_basic_auth() -> None:
    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span()])

    header = recorder.requests[0].headers["authorization"]
    assert header.startswith("Basic ")
    decoded = base64.b64decode(header.removeprefix("Basic ")).decode()
    assert decoded == "pk-lf-test:sk-lf-test"


async def test_uses_otlp_endpoint_with_v4_header() -> None:
    """W16：旧 ingestion 端点 410 后必须走 OTLP + v4 实时摄取头。"""

    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span()])

    request = recorder.requests[0]
    assert str(request.url) == "https://langfuse.test/api/public/otel/v1/traces"
    assert request.headers["x-langfuse-ingestion-version"] == "4"


# --------------------------------------------------------------------------- #
# 隐私边界
# --------------------------------------------------------------------------- #


async def test_prompt_content_is_hashed_not_uploaded() -> None:
    """默认只报长度与哈希。prompt 里可能有用户数据，观测平台是第三方。"""

    secret = "用户的身份证号 110101199001011234"
    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span(attributes={"prompt_content": secret})])

    span_body = _spans(recorder)[0]
    payload = json.dumps(span_body, ensure_ascii=False)

    assert secret not in payload
    fingerprint = json.loads(_value(span_body, "prompt_content"))
    assert fingerprint["len"] == len(secret)
    assert "sha256" in fingerprint


async def test_non_content_attributes_pass_through() -> None:
    """model / tokens / cost 这些正是要看的东西，不能被一起哈希掉。"""

    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span(attributes={"model": "qwen3.8-flash", "prompt_tokens": 58})])

    span_body = _spans(recorder)[0]
    assert _value(span_body, "model") == "qwen3.8-flash"
    # OTLP JSON 的 int64 是字符串
    assert _value(span_body, "prompt_tokens") == "58"


async def test_long_strings_are_fingerprinted() -> None:
    """有人把整段 prompt 塞进自定义 attribute 时，长度兜底要拦住。"""

    long_text = "x" * 300
    recorder = _Recorder()
    exporter = _exporter(recorder)

    await exporter.export([_span(attributes={"note": long_text})])

    fingerprint = json.loads(_value(_spans(recorder)[0], "note"))
    assert fingerprint["len"] == 300


async def test_capture_content_opt_in_keeps_raw_text() -> None:
    """显式打开才上报全文（W10 会核查这个开关的使用）。"""

    recorder = _Recorder()
    exporter = _exporter(recorder, capture_content=True)

    await exporter.export([_span(attributes={"prompt_content": "hello"})])

    assert _value(_spans(recorder)[0], "prompt_content") == "hello"


# --------------------------------------------------------------------------- #
# 与 W2 协议的对接
# --------------------------------------------------------------------------- #


async def test_span_context_exports_through_configured_exporter() -> None:
    """换实现不改协议：W13 给 `span()` 加了 kind/events，调用方仍只管 `export`。"""

    recorder = _Recorder()
    exporter = _exporter(recorder)
    previous = configure_exporter(exporter)

    try:
        async with span(GEN_AI_CHAT, kind=SpanKind.GENERATION, model="qwen3.8-flash") as item:
            trace_id = item.trace_id
    finally:
        configure_exporter(previous if isinstance(previous, LangfuseExporter) else None)

    spans = _spans(recorder)
    assert {_value(item, "agent_framework.trace_id") for item in spans} == {trace_id}


@pytest.mark.parametrize("bad_status", [400, 401, 429, 410])
async def test_http_4xx_also_degrades_instead_of_raising(bad_status: int) -> None:
    recorder = _Recorder(status=bad_status)
    exporter = _exporter(recorder)

    await exporter.export([_span()])

    assert exporter.disabled is False
