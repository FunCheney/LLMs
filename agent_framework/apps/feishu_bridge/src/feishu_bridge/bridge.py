"""桥接核心：飞书消息 → 框架 `/v1/agent/tasks` → 飞书回复。

这一层刻意**不 import `lark_oapi`**：解析只认公开字段（同时兼容 SDK 对象与
dict），发送抽象成 `MessageSender` 协议。这样全部业务逻辑都能离线单测，
飞书 SDK 只出现在 `feishu_client.py` 这一薄适配层。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import BridgeConfig, safe_id

_LOG = logging.getLogger(__name__)

# 飞书把 @某人 渲染成 `@_user_1` 之类的占位符，不能当任务正文送进模型。
_MENTION_TOKEN = re.compile(r"@_user_\d+")
_TERMINAL_STATUSES = frozenset({"succeeded", "failed"})


@dataclass(frozen=True, slots=True)
class InboundMessage:
    """从飞书事件里提取出的最小信息，屏蔽 SDK 类型。"""

    event_id: str
    chat_id: str
    chat_type: str  # p2p / group
    open_id: str
    text: str
    mentioned: bool = False
    message_type: str = "text"


class MessageSender(Protocol):
    """出站发消息能力；由 `FeishuSender` 实现，测试可注入假对象。"""

    def send(self, chat_id: str, text: str) -> None: ...


def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """统一读取 SDK 对象的属性与 dict 的键。"""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_inbound(data: Any, *, bot_open_id: str = "") -> InboundMessage | None:
    """把 `im.message.receive_v1` 事件洗成 `InboundMessage`。

    返回 `None` 表示"无需处理"（非文本、空消息、解析失败），调用方应直接 ACK。
    """
    header = _attr(data, "header")
    event = _attr(data, "event")
    message = _attr(event, "message")
    sender = _attr(event, "sender")
    if message is None or sender is None:
        return None

    msg_type = str(_attr(message, "message_type", "") or "")
    if msg_type != "text":
        return None

    raw_content = str(_attr(message, "content", "") or "{}")
    try:
        content = json.loads(raw_content)
    except json.JSONDecodeError:
        _LOG.warning("飞书消息 content 不是合法 JSON，忽略：%s", raw_content[:120])
        return None
    if not isinstance(content, dict):
        return None

    text = _MENTION_TOKEN.sub("", str(content.get("text", "") or "")).strip()
    if not text:
        return None

    mentions = _attr(message, "mentions") or []
    if bot_open_id:
        mentioned = any(
            str(_attr(_attr(m, "id"), "open_id", "") or "") == bot_open_id for m in mentions
        )
    else:
        # 只订阅了机器人事件时，群聊里的 mentions 基本就是 @机器人；
        # 若配置了 FEISHU_BOT_OPEN_ID 则走上面的精确匹配。
        mentioned = bool(mentions)

    sender_id = _attr(sender, "sender_id")
    return InboundMessage(
        event_id=str(_attr(header, "event_id", "") or _attr(data, "event_id", "") or ""),
        chat_id=str(_attr(message, "chat_id", "") or ""),
        chat_type=str(_attr(message, "chat_type", "p2p") or "p2p"),
        open_id=str(_attr(sender_id, "open_id", "") or ""),
        text=text,
        mentioned=mentioned,
        message_type=msg_type,
    )


def _reply_text(record: dict[str, Any]) -> str:
    """把框架队列终态投影成发回飞书的文本。"""
    status = str(record.get("status") or "")
    result = record.get("result")
    if status == "succeeded" and isinstance(result, dict):
        answer = str(result.get("answer") or "").strip()
        return answer or "（任务已完成，但没有返回答案）"
    error = record.get("error")
    detail = error if isinstance(error, str) and error else str(record.get("status") or "unknown")
    return f"任务处理失败：{detail}"


class FrameworkClient:
    """对框架 HTTP 契约的最小封装（提交 + 轮询），无框架内部依赖。"""

    def __init__(
        self,
        config: BridgeConfig,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base = config.framework_base_url
        self._headers = config.framework_headers
        self._timeout = config.http_timeout
        self._client = client

    @asynccontextmanager
    async def _request(self) -> AsyncIterator[httpx.AsyncClient]:
        if self._client is not None:
            yield self._client
        else:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                yield client

    async def submit(
        self,
        task: str,
        *,
        session_id: str | None,
        run_id: str | None,
        trace_id: str,
    ) -> str:
        """投递一次排队 agent 运行，立刻拿 task_id（毫秒级，不会触发飞书 3s 超时）。"""
        payload: dict[str, Any] = {"task": task}
        if session_id:
            payload["session_id"] = session_id
        if run_id:
            payload["run_id"] = run_id
        # x-trace-id 透传飞书 event_id，把飞书消息和框架 Span/Execution 串起来。
        headers = {**self._headers, "x-trace-id": trace_id}
        async with self._request() as client:
            resp = await client.post(
                f"{self._base}/v1/agent/tasks", json=payload, headers=headers
            )
            resp.raise_for_status()
            return str(resp.json()["task_id"])

    async def poll(
        self,
        task_id: str,
        *,
        interval: float,
        timeout: float,
    ) -> dict[str, Any]:
        """轮询任务直到终态或超时。"""
        deadline = time.monotonic() + timeout
        async with self._request() as client:
            while True:
                resp = await client.get(
                    f"{self._base}/v1/tasks/{task_id}", headers=self._headers
                )
                resp.raise_for_status()
                record = resp.json()
                if record.get("status") in _TERMINAL_STATUSES:
                    return record
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"任务 {task_id} 在 {timeout:.0f}s 内未结束")
                await asyncio.sleep(interval)


class Bridge:
    """消息去重 + 投递 + 轮询 + 回发，全部在后台事件循环里执行。"""

    def __init__(
        self,
        config: BridgeConfig,
        framework: FrameworkClient,
        sender: MessageSender,
        *,
        bot_open_id: str = "",
    ) -> None:
        self._config = config
        self._framework = framework
        self._sender = sender
        self._bot_open_id = bot_open_id
        # 有界 LRU：只保留最近 dedupe_size 个 event_id，防止长跑内存泄漏。
        self._seen: OrderedDict[str, None] = OrderedDict()

    def _accept(self, msg: InboundMessage) -> bool:
        """去重 + 群聊 @ 过滤。单线程事件循环里同步执行，无并发竞态。"""
        if msg.event_id:
            if msg.event_id in self._seen:
                _LOG.info("重复事件，忽略 event_id=%s", msg.event_id)
                return False
            self._seen[msg.event_id] = None
            while len(self._seen) > max(1, self._config.dedupe_size):
                self._seen.popitem(last=False)
        return not (
            msg.chat_type == "group" and self._config.group_mention_only and not msg.mentioned
        )

    def _session_and_run_id(self, msg: InboundMessage) -> tuple[str, str | None]:
        # 私聊按 open_id 记多轮历史，群聊按 chat_id 记（群里所有人共享上下文）。
        session_source = msg.open_id if msg.chat_type == "p2p" else msg.chat_id
        session_id = safe_id(session_source, fallback="feishu_session")
        run_id = safe_id(msg.event_id, fallback="feishu_run") if msg.event_id else None
        return session_id, run_id

    async def handle(self, msg: InboundMessage) -> None:
        """处理一条消息；任何异常都兜底成一句回复，不让飞书用户干等。"""
        if not self._accept(msg):
            return
        session_id, run_id = self._session_and_run_id(msg)
        try:
            task_id = await self._framework.submit(
                msg.text,
                session_id=session_id,
                run_id=run_id,
                trace_id=msg.event_id,
            )
            record = await self._framework.poll(
                task_id,
                interval=self._config.poll_interval,
                timeout=self._config.poll_timeout,
            )
            reply = _reply_text(record)
        except Exception as exc:
            _LOG.exception("飞书消息处理失败 event_id=%s chat_id=%s", msg.event_id, msg.chat_id)
            reply = f"任务处理失败：{exc}"

        # 飞书 SDK 的发消息接口是同步阻塞的，丢线程池避免卡住事件循环。
        try:
            await asyncio.to_thread(self._sender.send, msg.chat_id, reply)
        except Exception:
            _LOG.exception("飞书回复发送失败 chat_id=%s", msg.chat_id)
