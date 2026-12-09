"""Langfuse exporter（W3 D4）：只实现 W2 定好的 `TraceExporter.export(spans)`。

四条设计约束
------------
1. **缺 key 不抛错，返回 `NoopExporter`**。评测和服务都不该因为"观测后端没配"而挂；
   这条在 CI 里必须成立，否则没有 Langfuse 账号的人连 `make eval` 都跑不了。
2. **上报失败只降级、不影响主链路**。`tracing._safe_export` 已经兜了一层异常，
   这里再加一层"连续失败就自禁用"，避免后端宕机时每个请求都等 3 秒超时。
3. **默认不上报 prompt / 回答全文**（ADR-W3-02）。`attributes` 里任何看起来像内容的
   字段都被替换成 `{len, sha256[:8]}`。要全文必须显式 `capture_content=True`，且要
   在 ADR 里写清合规依据——W10 的安全周会回来查这条。
4. **按 `trace_id` 分组**：一条 trace 一次请求，多个 span 靠 `parent_span_id` 成树。
   分组的键必须来自 span 自身，不能从 contextvar 读——export 发生在 `finally` 里，
   那时 contextvar 已经开始回滚了。

不做 OTel
---------
W3 只需要"一次任务在平台上可回放"。引 OTel 要连带 sampler / batch processor /
跨进程传播，属于为还没出现的问题付复杂度（与 W2 的判断一致）。

W13 追加（不改变上面四条约束）：按 `semantics.py` 把 `kind` 映射成
`langfuse.observation.type`、把 Span Events 写进 metadata、root 由
`parent_span_id is None` 认、`capture_content` 由 `Settings` 驱动。
换 OTel 适配器时这些映射仍是唯一口径，上层埋点不动。
"""

from __future__ import annotations

import base64
import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

import httpx

from ..config import Settings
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

# root span 上由 TracePipeline 聚合的 run 级字段，随 trace 一起进 metadata。
_RUN_AGGREGATE_KEYS = (
    "agent.finish_reason",
    "agent.total_cost",
    "agent.total_tokens",
    "agent.total_steps",
)

# 字符串值超过这个长度也做哈希：防止有人把整段 prompt 塞进一个自定义 attribute。
_MAX_ATTR_STRLEN = 200

# 连续失败这么多次后自禁用。3 次足够区分"偶发网络抖动"与"后端挂了"。
_FAILURE_THRESHOLD = 3


class LangfuseExporter:
    """把 `Span` 批量推给 Langfuse Ingestion API。

    只依赖 `httpx`（项目已有），不引 `langfuse` SDK：SDK 自带后台线程与全局状态，
    在 pytest 里很难收干净，而这里需要的只是一个 POST。
    """

    def __init__(
        self,
        *,
        # Langfuse 服务地址（含 scheme）。这里会拼成 `{host}/api/public/ingestion`，
        # 自建实例也能用，所以不从配置里硬编码 SaaS 域名。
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
        self._endpoint = host.rstrip("/") + "/api/public/ingestion"
        token = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        self._headers = {
            "Authorization": f"Basic {token}",
            "Content-Type": "application/json",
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
            self._client = httpx.AsyncClient(
                timeout=self._timeout_s, transport=self._transport
            )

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
        """按 trace_id 聚成 batch：一条 trace 一条 trace-create + N 条 span-create。"""

        grouped: dict[str, list[Span]] = {}

        for item in spans:
            grouped.setdefault(item.trace_id, []).append(item)

        batch: list[dict[str, Any]] = []

        for trace_id, items in grouped.items():
            # W13：root 由 `parent_span_id is None` 认，不再靠"最早开始的 span"。
            # 并发子任务里最早开始的不一定是根，猜错会把 trace.name 写成子节点。
            root = next(
                (item for item in items if item.parent_span_id is None),
                min(items, key=lambda span: span.started_at),
            )
            trace_metadata: dict[str, Any] = {"spans": len(items)}
            for key in (A_SESSION_ID, A_USER_ID, A_TENANT_ID):
                if key in root.attributes:
                    trace_metadata[key] = root.attributes[key]
            # run 级聚合（§3.1）也放 trace metadata，便于按成本/步数过滤。
            for key in _RUN_AGGREGATE_KEYS:
                if key in root.attributes:
                    trace_metadata[key] = root.attributes[key]

            batch.append(
                {
                    "type": "trace-create",
                    "id": f"{trace_id}-trace",
                    "timestamp": _iso(datetime.now(UTC)),
                    "body": {
                        "id": trace_id,
                        "name": root.name,
                        "timestamp": _iso(root.started_at),
                        "metadata": trace_metadata,
                    },
                }
            )

            for item in items:
                metadata = _sanitize(item.attributes, capture=self._capture_content)
                # §3.1：observation 语义类型与 Span Events 都从唯一口径表映射。
                metadata[LANGFUSE_OBSERVATION_TYPE] = OBSERVATION_TYPE.get(
                    item.kind, "span"
                )
                if item.events:
                    metadata["span.events"] = [
                        {
                            "name": event.name,
                            "timestamp": _iso(event.timestamp),
                            "attributes": _sanitize(
                                event.attributes, capture=self._capture_content
                            ),
                        }
                        for event in item.events
                    ]

                body: dict[str, Any] = {
                    "id": item.span_id,
                    "traceId": trace_id,
                    "parentObservationId": item.parent_span_id,
                    "name": item.name,
                    "startTime": _iso(item.started_at),
                    "endTime": _iso(
                        datetime.fromtimestamp(
                            item.started_at + item.latency_ms / 1000, UTC
                        )
                    ),
                    "level": "ERROR" if item.status == "error" else "DEFAULT",
                    "statusMessage": item.error_code,
                    "metadata": metadata,
                }
                # 只有显式授权（capture_content=True）才把正文放到 Langfuse 的
                # input/output 字段；关闭时它们只以指纹形态留在 metadata 里。
                if self._capture_content:
                    if LANGFUSE_OBSERVATION_INPUT in item.attributes:
                        body["input"] = item.attributes[LANGFUSE_OBSERVATION_INPUT]
                    if LANGFUSE_OBSERVATION_OUTPUT in item.attributes:
                        body["output"] = item.attributes[LANGFUSE_OBSERVATION_OUTPUT]

                batch.append(
                    {
                        "type": "span-create",
                        "id": f"{item.span_id}-create",
                        "timestamp": _iso(datetime.now(UTC)),
                        "body": body,
                    }
                )

        return {"batch": batch}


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


def _iso(value: Any) -> str:
    """`Span.started_at` 是 epoch 秒；Langfuse 要 ISO8601。"""

    if isinstance(value, datetime):
        return value.isoformat()

    return datetime.fromtimestamp(float(value), UTC).isoformat()


def build_exporter(settings: Settings | None = None, **kwargs: Any) -> TraceExporter:
    """按配置产出 exporter。**缺 key 返回 `NoopExporter`，绝不抛。**

    这条是硬约束：没有 Langfuse 账号的机器必须能跑完整的评测与测试。
    """

    resolved = settings or Settings()

    public_key = (
        resolved.langfuse_public_key.get_secret_value()
        if resolved.langfuse_public_key
        else ""
    )
    secret_key = (
        resolved.langfuse_secret_key.get_secret_value()
        if resolved.langfuse_secret_key
        else ""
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
