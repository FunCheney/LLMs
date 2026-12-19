"""Langfuse exporter（W3 D4；W16 v4 端点迁移）：只实现 `TraceExporter.export(spans)`。

四条设计约束
------------
1. **缺 key 不抛错，返回 `NoopExporter`**。评测和服务都不该因为"观测后端没配"而挂；
   这条在 CI 里必须成立，否则没有 Langfuse 账号的人连 `make eval` 都跑不了。
2. **上报失败只降级、不影响主链路**。`tracing._safe_export` 已经兜了一层异常，
   这里再加一层"连续失败就自禁用"，避免后端宕机时每个请求都等 3 秒超时。
3. **默认不上报 prompt / 回答全文**（ADR-W3-02）。`attributes` 里任何看起来像内容的
   字段都被替换成 `{len, sha256[:8]}`。要全文必须显式 `capture_content=True`，且要
   在 ADR 里写清合规依据——W10 的安全周会回来查这条。
4. **按 `trace_id` 分组**：一条 trace 一次请求，多个 span 靠 OTLP parent context 成树。
   分组的键必须来自 span 自身，不能从 contextvar 读——export 发生在 `finally` 里，
   那时 contextvar 已经开始回滚了。

W16 端点迁移（不改变上面四条约束）
---------------------------------
Langfuse Cloud 于 2026-11-16 关闭了旧 `/api/public/ingestion`（trace/span/generation
事件），任何写入都返回 410；只保留 score 事件走旧路径。本模块改为按官方
「Migrate custom ingestion to Langfuse v4」把每个 `Span` 直接映射成一个**完整、
不可变的 OTLP span**，POST 到 `/api/public/otel/v1/traces`：

- `trace-create` / `span-create` 事件 → `resourceSpans[].scopeSpans[].spans[]`；
- `parent_span_id` → OTLP `parentSpanId`（hex，8 字节）；
- `langfuse.observation.type` → 语义类型（agent / generation / tool / ...）；
- root 的 session / user / tenant / run 聚合 → `langfuse.*` 属性**复制到每个 span**
  （v4 是 observations-first，只放 root 上的维度在子节点上查不到）；
- `x-langfuse-ingestion-version: 4` → v4 实时摄取（不带会延迟至多 15 分钟）。

仍然**不引 `langfuse` SDK、不引 OTel SDK**（ADR-W3-02 决策 5）：只为发一个 POST，
用现成的 httpx 就够了；SDK 的后台线程与全局状态会让 pytest 很难收干净。
换 OTel 适配器时这些映射仍是唯一口径，上层埋点不动。
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
from typing import Any

import httpx

from ...config import Settings
from ..semantics import (
    A_SESSION_ID,
    A_TENANT_ID,
    A_USER_ID,
    LANGFUSE_OBSERVATION_INPUT,
    LANGFUSE_OBSERVATION_OUTPUT,
    LANGFUSE_OBSERVATION_TYPE,
    OBSERVATION_TYPE,
)
from ..tracing import NoopExporter, Span, TraceExporter

__all__ = ["LangfuseExporter", "build_exporter"]

_LOG = logging.getLogger("agent_framework.trace.langfuse")

# W16：OTLP/HTTP traces 端点与 v4 实时摄取头（官方迁移指南）。
_OTLP_TRACES_PATH = "/api/public/otel/v1/traces"
_INGESTION_VERSION_HEADER = "x-langfuse-ingestion-version"
_INGESTION_VERSION = "4"

# 看起来像"内容"的键。命中即替换为长度 + 哈希。
_CONTENT_KEYS = ("content", "prompt", "completion", "text", "messages", "answer")

# W13：AI 语义里的 input/output/arguments 也是正文，默认同样只留指纹（C7）。
# 用精确键而不是子串：否则 `langfuse.observation.type` 这种语义标签会被误哈希。
_EXTRA_CONTENT_KEYS = frozenset(
    {
        LANGFUSE_OBSERVATION_INPUT,
        LANGFUSE_OBSERVATION_OUTPUT,
        "arguments",
        "reasoning",
        "tool_calls",
    }
)

# root span 上由 TracePipeline 聚合的 run 级字段，随整条 trace 复制到每个 span。
_RUN_AGGREGATE_KEYS = (
    "agent.finish_reason",
    "agent.total_cost",
    "agent.total_tokens",
    "agent.total_steps",
)

# v4 observations-first：这些维度只放 root 上会在子节点查询时消失，
# 所以映射成 langfuse.* 并复制到每个 span（官方迁移指南要求）。
_TRACE_CONTEXT_KEYS = {
    A_SESSION_ID: "langfuse.session.id",
    A_USER_ID: "langfuse.user.id",
}

# 字符串值超过这个长度也做哈希：防止有人把整段 prompt 塞进一个自定义 attribute。
_MAX_ATTR_STRLEN = 200

# 连续失败这么多次后自禁用。3 次足够区分"偶发网络抖动"与"后端挂了"。
_FAILURE_THRESHOLD = 3


def _hex_id(value: str, byte_len: int) -> str:
    """把项目内 id 映射成 OTLP 要求的 hex id（确定性、无状态）。

    OTLP 要求 traceId 16 字节 / spanId 8 字节的 hex 字符串。项目的 id 是
    `trace_<16hex>` / `span_<12hex>` 这种可读形式，测试里还有 `trace_a` / `s1`
    这类短名——统一转换成合法 hex，且同一输入永远得到同一输出。
    """

    width = byte_len * 2
    raw = value.removeprefix("trace_").removeprefix("span_")
    try:
        int(raw, 16)
    except ValueError:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()[:width]
    return raw.zfill(width)[-width:]


def _otlp_value(value: Any) -> dict[str, Any]:
    """OTLP/HTTP JSON 的 attribute value 包装。注意 int64 在 JSON 里是字符串。"""

    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    return {"stringValue": json.dumps(value, ensure_ascii=False, default=str)}


def _otlp_attributes(mapping: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"key": key, "value": _otlp_value(value)}
        for key, value in mapping.items()
        if value is not None
    ]


class LangfuseExporter:
    """把 `Span` 批量推给 Langfuse OTLP/HTTP ingestion API。

    只依赖 `httpx`（项目已有），不引 `langfuse` / OTel SDK：SDK 自带后台线程与
    全局状态，在 pytest 里很难收干净，而这里需要的只是一个 POST。
    """

    def __init__(
        self,
        *,
        # Langfuse 服务地址（含 scheme）。这里会拼成
        # `{host}/api/public/otel/v1/traces`，自建实例也能用。
        host: str,
        # 项目级 API key。与 secret_key 一起 base64 成 Basic 认证头。
        public_key: str,
        secret_key: str,
        # True = 上报 prompt / 回答**全文**。默认 False 时这些字段只上报
        # `{len, sha256[:8]}`。打开它等于把用户输入送到第三方，属于合规决定，
        # 必须在 ADR 里写清依据（W10 会回来查）。
        capture_content: bool = False,
        # 单次上报超时（秒）。3s 是"比后端快一点点"的取值：再长会让主链路
        # 在后端宕机时跟着变慢，再短会把正常的大批量上报判成失败。
        timeout_s: float = 3.0,
        # 注入用传输层（测试里塞 `httpx.MockTransport`）。生产留 None 走默认连接池。
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._endpoint = host.rstrip("/") + _OTLP_TRACES_PATH
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
            _INGESTION_VERSION_HEADER: _INGESTION_VERSION,
        }
        self._capture_content = capture_content
        self._timeout_s = timeout_s
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._failures = 0
        self._disabled = False

    # -- 生命周期 -------------------------------------------------------- #

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s, transport=self._transport)

        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    @property
    def disabled(self) -> bool:
        """自禁用状态（测试与运维都用得上）。"""

        return self._disabled

    # -- 上报 ------------------------------------------------------------ #

    async def export(self, spans: list[Span]) -> None:
        if not spans or self._disabled:
            return

        try:
            await self._post(self._payload(spans))
        except Exception as exc:  # noqa: BLE001 - 观测后端异常绝不能冒泡到业务
            self._failures += 1

            if self._failures >= _FAILURE_THRESHOLD:
                # 自禁用：后端挂着时，每个请求都等满超时比丢弃 trace 更糟。
                self._disabled = True
                _LOG.warning(
                    "langfuse exporter disabled after %d failures: %s",
                    self._failures,
                    exc,
                )
            else:
                _LOG.warning("langfuse export failed (%d): %s", self._failures, exc)

    async def _post(self, payload: dict[str, Any]) -> None:
        client = self._ensure_client()
        response = await client.post(self._endpoint, json=payload, headers=self._headers)

        if response.status_code >= 400:
            raise RuntimeError(
                f"langfuse ingestion HTTP {response.status_code}: {response.text[:200]}"
            )

    def _payload(self, spans: list[Span]) -> dict[str, Any]:
        """按 trace_id 分组，产出一个 OTLP `resourceSpans` 数组。

        一条 trace 一次请求：N 个 span 全部作为完成的 OTLP span 一次导出。
        v4 不再有独立的 trace 实体，trace 就是共享 traceId 的 observation 集合。
        """

        grouped: dict[tuple[str, str], list[Span]] = {}
        for item in spans:
            grouped.setdefault(item.group_key, []).append(item)

        resource_spans: list[dict[str, Any]] = []

        for (trace_id, _), items in grouped.items():
            root = next(
                (item for item in items if item.parent_span_id is None),
                min(items, key=lambda span: span.started_at),
            )
            otlp_trace_id = _hex_id(trace_id, 16)

            # v4 observations-first：trace 级维度复制到每个 span，否则在子节点上
            # 过滤 user/session/tenant 或按总 token 聚合时会查不到。
            trace_context: dict[str, Any] = {
                "langfuse.trace.name": root.name,
                "agent_framework.trace_id": trace_id,
            }
            for key, target in _TRACE_CONTEXT_KEYS.items():
                if key in root.attributes:
                    trace_context[target] = root.attributes[key]
            if A_TENANT_ID in root.attributes:
                trace_context[A_TENANT_ID] = root.attributes[A_TENANT_ID]
            for key in _RUN_AGGREGATE_KEYS:
                if key in root.attributes:
                    trace_context[f"langfuse.trace.metadata.{key}"] = root.attributes[key]

            otlp_spans: list[dict[str, Any]] = []
            for item in items:
                attributes = _sanitize(item.attributes, capture=self._capture_content)
                attributes.update(trace_context)
                attributes["agent_framework.span_id"] = item.span_id
                attributes[LANGFUSE_OBSERVATION_TYPE] = OBSERVATION_TYPE.get(item.kind, "span")

                # capture_content=False 时 _sanitize 已把正文变成指纹；只有在
                # 显式授权后才把原文写进 langfuse.observation.input / output。
                if self._capture_content:
                    for key in (LANGFUSE_OBSERVATION_INPUT, LANGFUSE_OBSERVATION_OUTPUT):
                        if key in item.attributes:
                            attributes[key] = item.attributes[key]

                body: dict[str, Any] = {
                    "traceId": otlp_trace_id,
                    "spanId": _hex_id(item.span_id, 8),
                    "name": item.name,
                    # SpanKind 的 OTel 数值：INTERNAL = 1。语义类型靠上面的
                    # langfuse.observation.type，不靠 kind 数字。
                    "kind": 1,
                    "startTimeUnixNano": str(int(item.started_at * 1_000_000_000)),
                    "endTimeUnixNano": str(
                        int((item.started_at + item.latency_ms / 1000) * 1_000_000_000)
                    ),
                    "attributes": _otlp_attributes(attributes),
                }
                if item.parent_span_id is not None:
                    body["parentSpanId"] = _hex_id(item.parent_span_id, 8)
                if item.status == "error":
                    body["status"] = {
                        "code": "STATUS_CODE_ERROR",
                        "message": item.error_code or "error",
                    }
                if item.events:
                    body["events"] = [
                        {
                            "name": event.name,
                            "timeUnixNano": str(int(event.timestamp * 1_000_000_000)),
                            "attributes": _otlp_attributes(
                                _sanitize(event.attributes, capture=self._capture_content)
                            ),
                        }
                        for event in item.events
                    ]
                otlp_spans.append(body)

            resource_spans.append(
                {
                    "resource": {
                        "attributes": _otlp_attributes({"service.name": "agent_framework"})
                    },
                    "scopeSpans": [{"scope": {"name": "agent_framework"}, "spans": otlp_spans}],
                }
            )

        return {"resourceSpans": resource_spans}


def _sanitize(attributes: dict[str, Any], *, capture: bool) -> dict[str, Any]:
    """把可能带内容的字段替换成 `{len, sha256}`。

    默认 `capture=False`：观测平台是**第三方**，prompt 里可能有用户数据。
    这不是"以后再说"的事——一旦上过线，数据就已经在对方的库里了。
    """

    if capture:
        return dict(attributes)

    clean: dict[str, Any] = {}

    for key, value in attributes.items():
        lowered = key.lower()
        is_content = lowered in _EXTRA_CONTENT_KEYS or any(
            marker in lowered for marker in _CONTENT_KEYS
        )

        if isinstance(value, str):
            if is_content or len(value) > _MAX_ATTR_STRLEN:
                clean[key] = _fingerprint(value)
            else:
                clean[key] = value
        elif isinstance(value, list | dict) and is_content:
            clean[key] = _fingerprint(str(value))
        else:
            clean[key] = value

    return clean


def _fingerprint(value: str) -> dict[str, Any]:
    return {
        "len": len(value),
        "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest()[:8],
    }


def build_exporter(settings: Settings | None = None, **kwargs: Any) -> TraceExporter:
    """按配置产出 exporter。**缺 key 返回 `NoopExporter`，绝不抛。**

    这条是硬约束：没有 Langfuse 账号的机器必须能跑完整的评测与测试。
    """

    resolved = settings or Settings()

    public_key = (
        resolved.langfuse_public_key.get_secret_value() if resolved.langfuse_public_key else ""
    )
    secret_key = (
        resolved.langfuse_secret_key.get_secret_value() if resolved.langfuse_secret_key else ""
    )

    if not public_key or not secret_key:
        _LOG.info("langfuse keys missing → NoopExporter（离线档与 CI 的正常路径）")

        return NoopExporter()

    # W13：默认口径由 `Settings.langfuse_capture_content` 决定（默认 False）。
    # 测试可显式传 `capture_content=True` 覆盖，但生产路径只有一个开关。
    if "capture_content" not in kwargs:
        kwargs["capture_content"] = bool(resolved.langfuse_capture_content)

    return LangfuseExporter(
        host=resolved.langfuse_host,
        public_key=public_key,
        secret_key=secret_key,
        **kwargs,
    )
