"""POST /v1/agent/run —— agent loop 的 HTTP 入口（W13 / ADR-W13-01 决策 5）。

与 `/v1/chat` 的分工：`/v1/chat` 是**一次模型调用**，`/v1/agent/run` 是**一次
带工具与预算的多轮任务**。两者都走同一套 `RequestIDMiddleware` root span，
所以四种 Span 层在两种入口下都能落到同一条 trace 上。

W17 起这个端点多了两件事：
- `stream=true` → 同一批 `AgentEvent` 编成 SSE 帧（"正在思考 / 准备调工具 /
  等待审批"），不再等整轮结束才返回；
- `run_id` → 每次运行落断点，可查状态、可取消、可续跑。

**同步与流式走的是同一个 `AgentRuntime.run()`**，差别只在结果怎么交付。
端点本身仍不做重试、拼 prompt 或判断厂商。
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..config import ConfigError
from ..llm.errors import TaskNotFoundError
from ..observability import current_request_id, current_trace_id
from ..retrieval.acl import Principal
from ..runtime import AgentEvent, CheckpointStore, RunTimeline
from .agent_runtime import AgentRuntime
from .sse import SSE_HEADERS, encode_agent_event

router = APIRouter()

_RUN_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    max_steps: int | None = Field(default=None, ge=1, le=20)
    # W14：多轮会话 id。None = 无状态运行（W13 行为）；传了则装载历史并回写本轮。
    session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_RUN_ID_PATTERN,
        description="多轮会话 id；需要记忆时传，框架不替调用方生成",
    )
    # W17：断点与流式。
    run_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=_RUN_ID_PATTERN,
        description="断点 id；不传由服务端生成，返回时带在响应里",
    )
    resume: bool = Field(
        default=False,
        description="true 且 run_id 存在 → 跳过已完成步续跑；WAITING_APPROVAL 不越过",
    )
    stream: bool = Field(default=False, description="true → SSE 推送 agent 层事件")


def _runtime(request: Request) -> AgentRuntime:
    runtime = getattr(request.app.state, "agent_runtime", None)
    if not isinstance(runtime, AgentRuntime):
        raise ConfigError("agent_runtime 未初始化：create_app() 必须装配 AgentRuntime")
    return runtime


def _checkpoint(request: Request) -> CheckpointStore:
    store = getattr(request.app.state, "checkpoint", None)
    if store is None:
        stack = getattr(request.app.state, "stack", None)
        store = getattr(stack, "checkpoint", None)
    if store is None:
        raise ConfigError("checkpoint 未初始化：需要 run 管理端点时请装配 RuntimeStack")
    return store


def _principal(request: Request) -> Principal | None:
    principal = getattr(request.state, "principal", None)
    return principal if isinstance(principal, Principal) else None


def _result_payload(result: Any, request_id: str) -> dict[str, Any]:
    return {
        "task": result.task,
        "run_id": result.run_id,
        "status": result.status,
        "stop_reason": result.stop_reason,
        "answer": result.answer,
        "detail": result.detail,
        "steps_done": result.steps_done,
        "steps_total": result.steps_total,
        "trace": result.trace.as_dict(),
        "request_id": request_id,
        "trace_id": current_trace_id(),
    }


@router.post("/v1/agent/run")
async def run_agent(body: AgentRunRequest, request: Request) -> Response:
    runtime = _runtime(request)
    principal = _principal(request)
    request_id = current_request_id()
    kwargs: dict[str, Any] = {
        "max_steps": body.max_steps,
        "session_id": body.session_id,
        "principal": principal,
        "run_id": body.run_id,
        "resume": body.resume,
    }

    if not body.stream:
        result = await runtime.run(body.task, **kwargs)
        return JSONResponse(_result_payload(result, request_id))

    # 流式：执行在后台 task 里跑，事件经队列推给 SSE 生成器。
    # request_id 在进生成器前固定：contextvar 在后台 task 里虽然可见，
    # 但显式捕获能避免以后换成真后台进程时静默丢号。
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    async def sink(event: AgentEvent) -> None:
        await queue.put(event)

    outcome: dict[str, Any] = {}

    async def produce() -> None:
        try:
            outcome["result"] = await runtime.run(body.task, events=sink, **kwargs)
        except BaseException as exc:
            outcome["error"] = exc
        finally:
            queue.put_nowait(None)

    worker = asyncio.create_task(produce())

    async def frames() -> AsyncIterator[str]:
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield encode_agent_event(event, request_id=request_id)

            payload: dict[str, Any]
            if "error" in outcome:
                payload = {
                    "type": "error",
                    "request_id": request_id,
                    "message": str(outcome["error"]),
                }
            else:
                payload = {
                    "type": "result",
                    "request_id": request_id,
                    "result": _result_payload(outcome["result"], request_id),
                }
            yield f"event: {payload['type']}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"
        finally:
            if not worker.done():
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

    return StreamingResponse(
        frames(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


# -- W17：断点查询与取消 -------------------------------------------------- #


@router.get("/v1/agent/runs/{run_id}")
async def get_agent_run(run_id: str, request: Request) -> JSONResponse:
    store = _checkpoint(request)
    try:
        run = store.load(run_id)
    except KeyError as exc:
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：可能已过期或不属于当前实例") from exc

    return JSONResponse(
        {
            "run_id": run.run_id,
            "state": run.state.value,
            "run": run.as_dict(),
            "timeline": RunTimeline().to_dict(run),
        }
    )


@router.post("/v1/agent/runs/{run_id}/cancel")
async def cancel_agent_run(run_id: str, request: Request) -> JSONResponse:
    """软取消：不硬杀协程，而是在下一步开始前停住。

    硬杀会让"正在跑的那一步"结果未知，又回到 W11 说的那个最难查的状态；
    这里让当前步跑完、后续步不再启动，断点仍可用于续跑。
    """

    store = _checkpoint(request)
    try:
        run = store.cancel(run_id)
    except KeyError as exc:
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：可能已过期或不属于当前实例") from exc

    return JSONResponse({"run_id": run.run_id, "state": run.state.value})
