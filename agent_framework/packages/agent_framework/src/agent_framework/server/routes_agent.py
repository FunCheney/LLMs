"""POST /v1/agent/run —— agent loop 的 HTTP 入口（W13 / ADR-W13-01 决策 5）。

与 `/v1/chat` 的分工：`/v1/chat` 是**一次模型调用**，`/v1/agent/run` 是**一次
带工具与预算的多轮任务**。两者都走同一套 `RequestIDMiddleware` root span，
所以四种 Span 层在两种入口下都能落到同一条 trace 上。

只做三件事：校验 body → 调 `AgentRuntime` → 投影结果长任务仍走 `/v1/tasks`，
不在这个端点里做重试、拼 prompt 或判断厂商。
"""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..config import ConfigError
from ..observability import current_request_id, current_trace_id
from .agent_runtime import AgentRuntime

router = APIRouter()


class AgentRunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    max_steps: int | None = Field(default=None, ge=1, le=20)


def _runtime(request: Request) -> AgentRuntime:
    runtime = getattr(request.app.state, "agent_runtime", None)
    if not isinstance(runtime, AgentRuntime):
        raise ConfigError("agent_runtime 未初始化：create_app() 必须装配 AgentRuntime")
    return runtime


@router.post("/v1/agent/run")
async def run_agent(body: AgentRunRequest, request: Request) -> JSONResponse:
    result = await _runtime(request).run(body.task, max_steps=body.max_steps)

    return JSONResponse(
        {
            "task": result.task,
            "status": result.status,
            "stop_reason": result.stop_reason,
            "answer": result.answer,
            "detail": result.detail,
            "steps_done": result.steps_done,
            "steps_total": result.steps_total,
            "trace": result.trace.as_dict(),
            "request_id": current_request_id(),
            "trace_id": current_trace_id(),
        }
    )
