"""桥接层离线单测：全程不碰飞书、不碰真框架 HTTP 服务。"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
from feishu_bridge.bridge import Bridge, FrameworkClient, InboundMessage, _reply_text, parse_inbound
from feishu_bridge.config import BridgeConfig, safe_id
from lark_oapi.api.im.v1 import P2ImMessageReceiveV1


def make_event(
    *,
    event_id: str = "evt_1",
    text: str = "你好",
    chat_id: str = "oc_chat1",
    chat_type: str = "p2p",
    open_id: str = "ou_user1",
    msg_type: str = "text",
    mentions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "header": {"event_id": event_id, "event_type": "im.message.receive_v1"},
        "event": {
            "sender": {"sender_id": {"open_id": open_id}},
            "message": {
                "chat_id": chat_id,
                "chat_type": chat_type,
                "message_type": msg_type,
                "content": json.dumps({"text": text}, ensure_ascii=False),
                "mentions": mentions or [],
            },
        },
    }


def make_config(**kwargs: Any) -> BridgeConfig:
    return BridgeConfig(app_id="cli_test", app_secret="secret", **kwargs)


class FakeFramework:
    def __init__(self, *, answer: str = "框架回答", status: str = "succeeded") -> None:
        self.calls: list[dict[str, Any]] = []
        self.polls: list[str] = []
        self.answer = answer
        self.status = status
        self.submit_error: Exception | None = None

    async def submit(
        self, task: str, *, session_id: str | None, run_id: str | None, trace_id: str
    ) -> str:
        self.calls.append(
            {
                "task": task,
                "session_id": session_id,
                "run_id": run_id,
                "trace_id": trace_id,
            }
        )
        if self.submit_error:
            raise self.submit_error
        return "task_1"

    async def poll(self, task_id: str, *, interval: float, timeout: float) -> dict[str, Any]:
        self.polls.append(task_id)
        return {
            "task_id": task_id,
            "status": self.status,
            "result": {"answer": self.answer},
            "error": None,
        }


class FakeSender:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    def send(self, chat_id: str, text: str) -> None:
        self.sent.append((chat_id, text))


def test_safe_id_cleans_illegal_chars_and_truncates() -> None:
    assert safe_id("oc_abc/123") == "oc_abc_123"
    assert safe_id("!!!") == "feishu"
    assert len(safe_id("a" * 100)) == 64


def test_parse_inbound_text_strips_mention_token() -> None:
    msg = parse_inbound(make_event(text="@_user_1 帮我查一下"))
    assert msg is not None
    assert msg.text == "帮我查一下"
    assert msg.event_id == "evt_1"
    assert msg.chat_id == "oc_chat1"
    assert msg.open_id == "ou_user1"


def test_parse_inbound_ignores_non_text_and_empty() -> None:
    assert parse_inbound(make_event(msg_type="image")) is None
    assert parse_inbound(make_event(text="  @_user_1  ")) is None
    assert parse_inbound(make_event(text="")) is None
    assert parse_inbound(make_event(text="hi", mentions=None)) is not None


def test_parse_inbound_supports_sdk_like_object() -> None:
    """SDK 的 P2ImMessageReceiveV1 是对象，不是 dict；这里用同形状对象验证。"""
    raw = make_event(text="你好", mentions=[{"id": {"open_id": "ou_bot"}}])
    obj = SimpleNamespace(
        header=SimpleNamespace(**raw["header"]),
        event=SimpleNamespace(
            sender=SimpleNamespace(sender_id=SimpleNamespace(**raw["event"]["sender"]["sender_id"])),
            message=SimpleNamespace(**raw["event"]["message"]),
        ),
    )
    msg = parse_inbound(obj, bot_open_id="ou_bot")
    assert msg is not None
    assert msg.text == "你好"
    assert msg.mentioned is True


def test_parse_inbound_with_real_sdk_type() -> None:
    """用 lark-oapi 的真实事件对象验证字段名没有对错。"""
    raw = make_event(text="@_user_1 你好", mentions=[{"id": {"open_id": "ou_bot"}}])
    obj = P2ImMessageReceiveV1(raw)
    msg = parse_inbound(obj, bot_open_id="ou_bot")
    assert msg is not None
    assert msg.event_id == "evt_1"
    assert msg.text == "你好"
    assert msg.mentioned is True


def test_parse_inbound_bot_mention_exact_match() -> None:
    event = make_event(
        text="@_user_1 你好",
        chat_type="group",
        mentions=[{"id": {"open_id": "ou_other"}}],
    )
    assert parse_inbound(event, bot_open_id="ou_bot").mentioned is False  # type: ignore[union-attr]
    event["event"]["message"]["mentions"] = [{"id": {"open_id": "ou_bot"}}]
    assert parse_inbound(event, bot_open_id="ou_bot").mentioned is True  # type: ignore[union-attr]


def test_reply_text_projection() -> None:
    assert _reply_text({"status": "succeeded", "result": {"answer": "ok"}}) == "ok"
    assert _reply_text({"status": "succeeded", "result": {"answer": ""}}) == (
        "（任务已完成，但没有返回答案）"
    )
    assert _reply_text({"status": "failed", "error": "boom"}) == "任务处理失败：boom"


async def test_bridge_happy_path() -> None:
    framework = FakeFramework()
    sender = FakeSender()
    bridge = Bridge(make_config(), framework, sender)  # type: ignore[arg-type]

    msg = parse_inbound(make_event(text="用一句话介绍自己"))
    assert msg is not None
    await bridge.handle(msg)

    assert len(framework.calls) == 1
    assert framework.calls[0] == {
        "task": "用一句话介绍自己",
        "session_id": "ou_user1",
        "run_id": "evt_1",
        "trace_id": "evt_1",
    }
    assert framework.polls == ["task_1"]
    assert sender.sent == [("oc_chat1", "框架回答")]


async def test_bridge_dedupes_event_id() -> None:
    framework = FakeFramework()
    sender = FakeSender()
    bridge = Bridge(make_config(), framework, sender)  # type: ignore[arg-type]

    msg = parse_inbound(make_event(event_id="evt_same"))
    assert msg is not None
    await bridge.handle(msg)
    await bridge.handle(msg)

    assert len(framework.calls) == 1
    assert len(sender.sent) == 1


async def test_bridge_group_mention_filter() -> None:
    framework = FakeFramework()
    sender = FakeSender()
    bridge = Bridge(make_config(group_mention_only=True), framework, sender)  # type: ignore[arg-type]

    msg = parse_inbound(make_event(chat_type="group", mentions=[]))
    assert msg is not None
    await bridge.handle(msg)
    assert framework.calls == []
    assert sender.sent == []

    mentioned = parse_inbound(
        make_event(
            event_id="evt_2",
            chat_type="group",
            mentions=[{"id": {"open_id": "ou_bot"}}],
        )
    )
    assert mentioned is not None
    await bridge.handle(mentioned)
    assert len(framework.calls) == 1
    assert framework.calls[0]["session_id"] == "oc_chat1"


async def test_bridge_replies_on_failure() -> None:
    framework = FakeFramework(status="failed")
    sender = FakeSender()
    bridge = Bridge(make_config(), framework, sender)  # type: ignore[arg-type]

    msg = InboundMessage("evt_2", "oc_chat1", "p2p", "ou_user1", "hi")
    await bridge.handle(msg)
    assert sender.sent == [("oc_chat1", "任务处理失败：failed")]

    framework.submit_error = RuntimeError("connection refused")
    await bridge.handle(InboundMessage("evt_3", "oc_chat1", "p2p", "ou_user1", "hi"))
    assert "connection refused" in sender.sent[-1][1]


async def test_framework_client_contract_with_mock_transport() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(202, json={"task_id": "task_mock", "status": "queued"})
        if len([r for r in seen if r.method == "GET"]) == 1:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(
            200, json={"status": "succeeded", "result": {"answer": "pong"}}
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        fw = FrameworkClient(make_config(framework_api_key="dev-key"), client=client)
        task_id = await fw.submit(
            "ping", session_id="ou_user1", run_id="evt_1", trace_id="evt_1"
        )
        assert task_id == "task_mock"
        record = await fw.poll(task_id, interval=0.001, timeout=1.0)

    assert record["result"]["answer"] == "pong"
    post = seen[0]
    assert post.url.path == "/v1/agent/tasks"
    assert post.headers["x-api-key"] == "dev-key"
    assert post.headers["x-trace-id"] == "evt_1"
    assert json.loads(post.content) == {
        "task": "ping",
        "session_id": "ou_user1",
        "run_id": "evt_1",
    }
