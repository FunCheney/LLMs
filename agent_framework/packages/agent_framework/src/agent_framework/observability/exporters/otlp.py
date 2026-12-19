"""OTLP/HTTP 出口：把 Span 转成 OpenTelemetry 协议发给 Collector。

**为什么需要它**：Langfuse 擅长 LLM 语义（Prompt、generation、score），
但跨服务链路、Tempo/Jaeger 追踪、Prometheus spanmetrics 走的是 OTel Collector。
两者不是替代关系，是不同层级的后端。

**刻意不引 OTel SDK**：只做协议转换 + 一个 JSON POST。SDK 带来的 sampler /
batch processor / 跨进程 context propagation 那一整套，等真正出现跨服务链路
再付这个复杂度。批处理与尾部采样已经在 `pipeline.py` 里了。

**ID 转换**：OTel 要求 trace_id 16 字节、span_id 8 字节的十六进制。
内部 ID 是带前缀的字符串（`trace_xxx` / `span_xxx`），不能直接用。
转换必须是**确定性的**——同一条 trace 两次导出必须得到同一个 OTLP trace_id，
否则链路会断成两截。做法是取 SHA-256 的前 16/8 字节，不引入随机性。
"""

from __future__ import annotations

import hashlib
import json
import logging
import urllib.error
import urllib.request
from typing import Any

from ..tracing import Span

__all__ = ["OtlpExporter", "build_otlp_exporter"]

_LOG = logging.getLogger("agent_framework.trace.otlp")

# OTLP 的 service.name 缺省值。装配时应当覆盖成真实服务名。
_DEFAULT_SERVICE = "agent_framework"


def _hex_id(value: str, byte_len: int) -> str:
    """内部 ID → OTLP 十六进制 ID。确定性转换，同输入必得同输出。

    空值返回全 0——OTel 用全 0 表示"无效 ID"，比抛异常更符合协议。
    """

    if not value:
        return "0" * (byte_len * 2)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[: byte_len * 2]


def _otlp_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    return {"stringValue": str(value)}


def _otlp_attributes(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    # 排序让同一批 span 两次导出的 payload 逐字节可比，diff 才有意义。
    return [
        {"key": key, "value": _otlp_value(mapping[key])}
        for key in sorted(mapping)
        if mapping[key] is not None
    ]


class OtlpExporter:
    """实现 `TraceExporter`。失败只记日志，不影响主流程。"""

    def __init__(
        self,
        endpoint: str,
        *,
        service_name: str = _DEFAULT_SERVICE,
        timeout_s: float = 3.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        self._endpoint = endpoint.rstrip("/")
        self._service_name = service_name
        self._timeout_s = timeout_s
        self._headers = dict(headers or {})

    async def export(self, spans: list[Span]) -> None:
        if not spans:
            return
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": _otlp_attributes({"service.name": self._service_name})
                    },
                    "scopeSpans": [
                        {
                            "scope": {"name": "agent_framework", "version": "1"},
                            "spans": [self._span(item) for item in spans],
                        }
                    ],
                }
            ]
        }
        body = json.dumps(payload, ensure_ascii=False, default=str).encode("utf-8")
        request = urllib.request.Request(  # noqa: S310 - endpoint 由装配方给出
            f"{self._endpoint}/v1/traces",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", **self._headers},
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout_s) as response:  # noqa: S310
                response.read()
        except (urllib.error.URLError, TimeoutError, OSError):
            # 观测后端异常绝不影响主流程。丢一批 span 比把线上请求打成 500 好得多。
            _LOG.warning("otlp export failed spans=%d", len(spans), exc_info=True)

    def _span(self, item: Span) -> dict[str, Any]:
        attrs = dict(item.attributes)
        if item.sampled is not None:
            attrs["agent.sampled"] = item.sampled
        payload: dict[str, Any] = {
            "traceId": _hex_id(item.trace_id, 16),
            "spanId": _hex_id(item.span_id, 8),
            "name": item.name,
            "kind": 1,  # INTERNAL；Agent 语义靠属性表达，不伪造 OTel SpanKind
            "startTimeUnixNano": str(int(item.started_at * 1_000_000_000)),
            "endTimeUnixNano": str(int((item.started_at + item.latency_ms / 1000) * 1_000_000_000)),
            "attributes": _otlp_attributes(attrs),
            "events": [
                {
                    "name": event.name,
                    "timeUnixNano": str(int(event.timestamp * 1_000_000_000)),
                    "attributes": _otlp_attributes(event.attributes),
                }
                for event in item.events
            ],
        }
        if item.parent_span_id:
            payload["parentSpanId"] = _hex_id(item.parent_span_id, 8)
        if item.status == "error":
            payload["status"] = {"code": 2, "message": item.error_code or "error"}
        return payload


def build_otlp_exporter(endpoint: str, **kwargs: Any) -> OtlpExporter | None:
    """endpoint 为空时返回 None，由调用方降级为 Noop——库不擅自连外部服务。"""

    if not endpoint:
        return None
    return OtlpExporter(endpoint, **kwargs)
