"""request_id / trace_id 注入 + `agent.run` root span（纯 ASGI）。

为什么单独一个文件：产品应用（`apps/growth_agent`）也要用同一套贯穿规则。
如果它只能 `from agent_framework.server.app import RequestIDMiddleware`，
就会顺带执行 app.py 顶层的 `app = create_app()`——为了拿一个中间件而启动一个框架应用，
是典型的边界画错（Day5 正是要在这个阶段暴露这类问题）。

request_id vs trace_id（W2 D3 起）
----------------------------------
- `request_id`：**一次 HTTP 请求**。响应头回给调用方，用于对账"我看到的那次"。
- `trace_id`：**一次用户任务**，可能跨多次 HTTP / 一次队列消费。
  调用方可以透传（跨服务串联），不传就新建。

两者都校验字符集：不校验等于给日志注入与 key 注入开了口子。

W13：整个请求包一个 `agent.run` root span（§3.1 L1）。纯 ASGI 中间件与业务在
同一个 task 里，`StreamingResponse` 的 body 迭代也在这个 span 内，因此流式请求
的四层树不会断成两截；root 最后一个结束，`TracePipeline` 靠它裁决整条 trace。
`run_scope` 注入 session/user/tenant 分组维度，业务代码不各自读 header。
"""

from __future__ import annotations

import re
from collections.abc import Callable

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ..observability import (
    new_request_id,
    new_trace_id,
    request_id_var,
    run_scope,
    trace_id_var,
)
from ..observability.semantics import (
    A_AGENT_NAME,
    A_EXECUTION_ID,
    A_FINISH_REASON,
    A_SESSION_ID,
    A_TENANT_ID,
    A_USER_ID,
    AGENT_RUN,
    HTTP_STATUS,
    SpanKind,
)
from ..observability.tracing import span

# 调用方可以传 x-request-id / x-trace-id 便于跨服务串联，但必须校验字符集。
ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# 兼容旧名（W1 的测试与文档里用的是这个）。
REQUEST_ID_PATTERN = ID_PATTERN


class RequestIDMiddleware:
    """纯 ASGI 中间件，而不是 `@app.middleware("http")`。

    两个原因：

    1. `BaseHTTPMiddleware` 会把下游放进独立 task，`StreamingResponse` 的 body
       迭代发生在 `call_next` 返回**之后**，contextvar 是否可见要依赖实现细节；
       纯 ASGI 中间件与业务在同一个 task 里，行为确定。
    2. 只有在 `http.response.start` 时才能 append header —— 用 `send_wrapper`
       正好在这个时机插 `X-Request-ID` / `X-Trace-ID`。
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        request_id = self._resolve(headers.get("x-request-id"), new_request_id)
        trace_id = self._resolve(headers.get("x-trace-id"), new_trace_id)
        session_id = self._optional(headers.get("x-session-id"))
        user_id = self._optional(headers.get("x-user-id"))
        tenant_id = self._optional(headers.get("x-tenant-id"))

        # 生成 request_id
        request_token = request_id_var.set(request_id)
        trace_token = trace_id_var.set(trace_id)

        attrs: dict[str, object] = {
            A_AGENT_NAME: str(scope.get("path") or "http"),
            A_FINISH_REASON: "completed",
        }
        if session_id:
            attrs[A_SESSION_ID] = session_id
        if user_id:
            attrs[A_USER_ID] = user_id
        if tenant_id:
            attrs[A_TENANT_ID] = tenant_id

        try:
            with run_scope(
                session_id=session_id, user_id=user_id, tenant_id=tenant_id
            ):
                async with span(AGENT_RUN, kind=SpanKind.AGENT, attributes=attrs) as root:

                    async def send_with_id(message: Message) -> None:
                        if message["type"] == "http.response.start":
                            outgoing = MutableHeaders(scope=message)
                            outgoing.append("X-Request-ID", request_id)
                            outgoing.append("X-Trace-ID", trace_id)
                            status = int(message.get("status", 0))
                            root.attributes[HTTP_STATUS] = status
                            if A_EXECUTION_ID not in root.attributes and status >= 400:
                                root.attributes[A_FINISH_REASON] = "error"

                        await send(message)

                    try:
                        await self.app(scope, receive, send_with_id)
                    except BaseException:
                        if A_EXECUTION_ID not in root.attributes:
                            root.attributes[A_FINISH_REASON] = "error"
                        raise
        finally:
            request_id_var.reset(request_token)
            trace_id_var.reset(trace_token)

    @staticmethod
    def _resolve(incoming: str | None, factory: Callable[[], str]) -> str:
        if incoming and ID_PATTERN.fullmatch(incoming):
            return incoming

        return factory()

    @staticmethod
    def _optional(incoming: str | None) -> str:
        """主体维度是可选的；不合法一律忽略，绝不把脏值写进 trace 属性。"""
        if incoming and ID_PATTERN.fullmatch(incoming):
            return incoming
        return ""
