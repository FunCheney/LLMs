"""入口：`uv run feishu-bridge`。

飞书 SDK 的事件回调是同步函数，且飞书要求 **3 秒内不抛异常**（否则超时重推），
而 agent 任务要跑几秒到几十秒。因此这里起一个专用后台事件循环线程：

- 回调线程只做「解析 + 去重判定 + 投递协程」，随即返回 ACK；
- 真正的「提交任务 → 轮询 → 回发飞书」全在后台 loop 里异步完成。

`lark.ws.Client.start()` 会阻塞主线程，直到 Ctrl+C 或连接不可恢复地退出。
"""

from __future__ import annotations

import asyncio
import logging
from threading import Thread
from typing import Any

from agent_framework import configure_logging

from .bridge import Bridge, FrameworkClient, parse_inbound
from .config import BridgeConfig
from .feishu_client import FeishuSender, start_long_connection

_LOG = logging.getLogger(__name__)


def _run_loop(loop: asyncio.AbstractEventLoop) -> None:
    asyncio.set_event_loop(loop)
    loop.run_forever()


def main() -> None:
    configure_logging()
    logging.basicConfig(level=logging.INFO)
    try:
        config = BridgeConfig.from_env()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    framework = FrameworkClient(config)
    sender = FeishuSender(config.app_id, config.app_secret, config.domain)
    bridge = Bridge(config, framework, sender, bot_open_id=config.bot_open_id)

    loop = asyncio.new_event_loop()
    Thread(target=_run_loop, args=(loop,), name="feishu-bridge-loop", daemon=True).start()

    def on_message(data: Any) -> None:
        # 回调里绝不做网络请求：解析完立刻投递到后台 loop 并返回，保证 3s 内 ACK。
        inbound = parse_inbound(data, bot_open_id=config.bot_open_id)
        if inbound is None:
            return
        try:
            asyncio.run_coroutine_threadsafe(bridge.handle(inbound), loop)
        except RuntimeError:
            _LOG.exception("后台事件循环已停止，无法处理 event_id=%s", inbound.event_id)

    _LOG.info(
        "飞书桥接已就绪：framework=%s api_key=%s group_mention_only=%s",
        config.framework_base_url,
        "configured" if config.framework_api_key else "off",
        config.group_mention_only,
    )
    start_long_connection(config, on_message)


if __name__ == "__main__":
    main()
