"""W14：长任务队列接执行内核。

- `AgentCall` 与 `ChatCall` 共用同一队列与状态机；
- dispatcher 按载荷类型分发，W2 的 chat 任务零破坏；
- 失败/重试语义仍由队列统一负责。
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

import httpx
import pytest
from agent_framework.llm import LLMGateway
from agent_framework.llm.client import ChatCall
from agent_framework.llm.types import Message, MessageRole
from agent_framework.observability.tracing import InMemoryExporter, configure_exporter
from agent_framework.planner import Plan, PlanStep, ScriptedReasoner
from agent_framework.queue import InMemoryTaskQueue, TaskStatus
from agent_framework.server import RequestIDMiddleware, build_agent_runtime
from agent_framework.server.agent_task import AgentCall, make_task_dispatcher
from fastapi import FastAPI


def _agent_runtime() -> Any:
    reasoner = ScriptedReasoner(
        plan=Plan(
            task="x",
            steps=[PlanStep(id="s1", goal="作答", tool=None)],
        ),
        compose_text="排队答案。",
    )
    return build_agent_runtime(cast(LLMGateway, None), reasoner=reasoner)


async def test_dispatcher_routes_agent_call() -> None:
    calls: list[str] = []

    async def chat_handler(call: Any) -> dict[str, Any]:
        calls.append("chat")
        return {"kind": "chat"}

    queue = InMemoryTaskQueue(make_task_dispatcher(chat_handler, _agent_runtime()), workers=1)
    record = await queue.enqueue(AgentCall(task="跑一次 agent"))

    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.001)
        done = await queue.get(record.task_id)
        if done.status is TaskStatus.SUCCEEDED:
            break

    done = await queue.get(record.task_id)
    assert done.status is TaskStatus.SUCCEEDED
    assert done.result is not None
    assert done.result["answer"]
    assert calls == []
    await queue.aclose()


async def test_dispatcher_keeps_chat_path() -> None:
    async def chat_handler(call: Any) -> dict[str, Any]:
        return {"kind": "chat", "echo": call.messages[-1].content}

    queue = InMemoryTaskQueue(make_task_dispatcher(chat_handler, _agent_runtime()), workers=1)
    call = ChatCall(messages=[Message(role=MessageRole.USER, content="你好")])
    record = await queue.enqueue(call)

    deadline = asyncio.get_running_loop().time() + 2.0
    while asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.001)
        done = await queue.get(record.task_id)
        if done.status is TaskStatus.SUCCEEDED:
            break

    done = await queue.get(record.task_id)
    assert done.status is TaskStatus.SUCCEEDED
    assert done.result == {"kind": "chat", "echo": "你好"}
    await queue.aclose()


@pytest.fixture
def exporter() -> Any:
    target = InMemoryExporter()
    previous = configure_exporter(target)
    try:
        yield target
    finally:
        configure_exporter(previous)


async def test_async_agent_task_endpoint(exporter: InMemoryExporter) -> None:
    """POST /v1/agent/tasks 入队，GET /v1/tasks/{id} 取结果。"""
    from agent_framework.server.routes_task import router as task_router

    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.state.agent_runtime = _agent_runtime()
    app.state.task_queue = InMemoryTaskQueue(
        make_task_dispatcher(_noop_chat_handler, app.state.agent_runtime),
        workers=1,
    )
    app.include_router(task_router)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        submitted = await client.post("/v1/agent/tasks", json={"task": "异步跑一次"})
        assert submitted.status_code == 202
        task_id = submitted.json()["task_id"]

        deadline = asyncio.get_running_loop().time() + 2.0
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.01)
            polled = await client.get(f"/v1/tasks/{task_id}")
            if polled.json()["status"] in ("succeeded", "failed"):
                break

        body = polled.json()
        assert body["status"] == "succeeded"
        assert body["result"]["answer"]

    await app.state.task_queue.aclose()


async def _noop_chat_handler(call: Any) -> dict[str, Any]:
    return {"kind": "chat"}
