"""飞书 SDK 适配层：长连接事件订阅 + 出站发消息。

全项目只有本文件 import `lark_oapi`。业务层（`bridge.py`）只认
`InboundMessage` 与 `MessageSender` 协议，因此 SDK 升级或换成 HTTP 回调，
都不需要动桥接逻辑。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import lark_oapi as lark
from lark_oapi.api.im.v1 import CreateMessageRequest, CreateMessageRequestBody

from .config import BridgeConfig

_LOG_LEVELS: dict[str, int] = {
    "DEBUG": lark.LogLevel.DEBUG,
    "INFO": lark.LogLevel.INFO,
    "WARNING": lark.LogLevel.WARNING,
    "ERROR": lark.LogLevel.ERROR,
}


class FeishuSender:
    """以应用身份（bot）向指定会话发文本消息。"""

    def __init__(self, app_id: str, app_secret: str, domain: str) -> None:
        self._client = (
            lark.Client.builder()
            .app_id(app_id)
            .app_secret(app_secret)
            .domain(domain)
            .build()
        )

    def send(self, chat_id: str, text: str) -> None:
        """同步方法，由 `Bridge.handle` 放进线程池调用，避免阻塞事件循环。"""
        content = json.dumps({"text": text}, ensure_ascii=False)
        request = (
            CreateMessageRequest.builder()
            .receive_id_type("chat_id")
            .request_body(
                CreateMessageRequestBody.builder()
                .receive_id(chat_id)
                .msg_type("text")
                .content(content)
                .build()
            )
            .build()
        )
        resp = self._client.im.v1.message.create(request)
        if not resp.success():
            raise RuntimeError(f"飞书发消息失败 code={resp.code} msg={resp.msg}")


def start_long_connection(
    config: BridgeConfig,
    on_message: Callable[[Any], None],
) -> None:
    """启动 WebSocket 长连接，阻塞直到进程结束。

    长连接不需要 encrypt key / verification token，SDK 要求 builder 两个参数
    必须传空字符串；鉴权在建连时完成，后续事件推送均为明文。
    """
    handler = (
        lark.EventDispatcherHandler.builder("", "")
        .register_p2_im_message_receive_v1(on_message)
        .build()
    )
    client = lark.ws.Client(
        config.app_id,
        config.app_secret,
        event_handler=handler,
        log_level=_LOG_LEVELS.get(config.log_level, lark.LogLevel.INFO),
        domain=config.domain,
    )
    print(f"正在连接飞书长连接（domain={config.domain}）...", flush=True)
    client.start()
