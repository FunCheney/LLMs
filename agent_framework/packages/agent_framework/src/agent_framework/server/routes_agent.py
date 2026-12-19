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


def _recorder(request: Request) -> Any | None:
    """观测记录器。没装配就返回 None，端点返回 404 而不是 500。

    观测是可选能力：没开 recorder 不该让 run 管理端点整体报错。
    """

    recorder = getattr(request.app.state, "recorder", None)
    if recorder is None:
        stack = getattr(request.app.state, "stack", None)
        recorder = getattr(stack, "recorder", None)
    if recorder is None:
        runtime = getattr(request.app.state, "agent_runtime", None)
        recorder = getattr(runtime, "recorder", None)
    # NoopRecorder 不保留历史，读接口对它没有意义。
    if recorder is None or type(recorder).__name__ == "NoopRecorder":
        return None
    return recorder


def _authorized_executions(request: Request, run_id: str) -> tuple[Any, ...]:
    """读执行前先做对象级授权。

    授权依据是**认证层解析出的主体**（`request.state.principal`），不是请求头、
    请求体或用户提交的 run_id——那些都可以伪造。未获授权一律 404 而非 403，
    避免泄露"这个 run 存在"。

    记录器本身只供受信本地代码读取（内容标签用进程内密钥，不能跨进程持久关联），
    所以对外暴露读接口需要显式开关，默认关闭。
    """

    settings = getattr(request.app.state, "settings", None)
    if not getattr(settings, "telemetry_read_api_enabled", False):
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：观测读接口未启用")

    principal = _principal(request)
    if principal is None or principal.subject_id in ("", "anonymous"):
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：需要已认证主体")

    recorder = _recorder(request)
    if recorder is None:
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：观测未启用或记录已过期")

    executions = tuple(recorder.executions_of(run_id))
    if not executions:
        raise TaskNotFoundError(f"未知 run_id '{run_id}'：可能已过期或不属于当前实例")
    return executions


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
    # 从应用状态和请求上下文取三样东西：执行内核、认证主体、请求关联 id。
    # principal 由认证中间件写进 request.state，不能读请求体——否则调用方
    # 可以自己声明身份，拿到越权的工具权限。
    runtime = _runtime(request)
    principal = _principal(request)
    request_id = current_request_id()

    # 同步与流式共用同一份调用参数：两条分支的执行语义完全一致，
    # 差别只在结果怎么交付（一次性 JSON 还是逐帧 SSE）。
    kwargs: dict[str, Any] = {
        "max_steps": body.max_steps,
        "session_id": body.session_id,
        "principal": principal,
        "run_id": body.run_id,
        "resume": body.resume,
    }

    if not body.stream:
        # 同步：等整轮 agent loop 跑完，一次性返回完整结果。
        result = await runtime.run(body.task, **kwargs)
        return JSONResponse(_result_payload(result, request_id))

    # 流式：agent loop 放到后台任务里跑，它产出的事件经队列喂给 SSE 生成器。
    # 客户端因此能立刻收到"正在思考 / 准备调工具 / 等待审批"等中间进度，
    # 不必等到整轮结束。request_id 在进生成器前固定：contextvar 在后台任务
    # 里虽然可见，但显式捕获能避免以后换成真后台进程时静默丢号。
    queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()

    # sink 是交给 Runtime 的事件出口，每产出一个事件就塞进队列。
    async def sink(event: AgentEvent) -> None:
        await queue.put(event)

    # 协程里的赋值传不到外层，用字典把最终结果或异常带出 produce()。
    outcome: dict[str, Any] = {}

    async def produce() -> None:
        try:
            outcome["result"] = await runtime.run(body.task, events=sink, **kwargs)
        except BaseException as exc:
            # 连 CancelledError 一起接住：客户端断线时也要走 finally 放哨兵，
            # 否则下面的消费者会永远卡在 queue.get()。
            outcome["error"] = exc
        finally:
            # None 是结束哨兵：告诉消费者"事件流到此为止，该读 outcome 了"。
            queue.put_nowait(None)

    # 启动后台任务。注意此时并没有 await 它，真正的执行与下面的流式读取并行。
    worker = asyncio.create_task(produce())

    async def frames() -> AsyncIterator[str]:
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield encode_agent_event(event, request_id=request_id)

            # 事件流结束后补一帧终态：成功给 result，失败给 error。
            # 少了这帧，客户端只能靠连接关闭猜结果，拿不到 run_id 和 trace_id。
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
            # 客户端断线会让生成器提前退出，此时后台任务可能还没跑完。
            # 必须取消并等它收尾，否则 agent loop 变成没人管的孤儿协程，
            # 继续烧 token、写断点、占连接。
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


# --------------------------------------------------------------------------- #
# 观测读接口。默认关闭：记录器只供受信本地代码读取，对外暴露需显式授权。
# --------------------------------------------------------------------------- #


@router.get("/v1/agent/runs/{run_id}/executions")
async def list_agent_executions(run_id: str, request: Request) -> JSONResponse:
    """一次逻辑任务的全部执行。续跑会产生多个 execution，成本与调用各算各的。"""

    from ..observability.projections import execution_summary

    executions = _authorized_executions(request, run_id)
    return JSONResponse(
        {
            "run_id": run_id,
            "executions": [execution_summary(e) for e in executions],
        }
    )


@router.get("/v1/agent/runs/{run_id}/executions/{execution_id}/trajectory")
async def get_agent_trajectory(
    run_id: str,
    execution_id: str,
    request: Request,
    offset: int = 0,
    limit: int = 50,
) -> JSONResponse:
    """按逻辑顺序还原轨迹。分页先选节点再查子表，避免 JOIN 放大成本。"""

    from ..observability.projections import trajectory_dto

    executions = _authorized_executions(request, run_id)
    match = next((e for e in executions if e.execution_id == execution_id), None)
    if match is None:
        # 跨 run 引用必须失败：execution_id 属于另一个 run_key 时不能靠猜。
        raise TaskNotFoundError(f"未知 execution_id '{execution_id}'：不属于 run '{run_id}'")
    return JSONResponse(
        trajectory_dto(match, offset=max(0, offset), limit=min(max(1, limit), 200))
    )


@router.get("/v1/agent/runs/{run_id}/executions/{execution_id}/events")
async def get_agent_execution_events(
    run_id: str,
    execution_id: str,
    request: Request,
    after_seq: int = 0,
) -> JSONResponse:
    """按真实发生顺序查事件。用于排障与缺口检测，与控制面的 events 序号独立。"""

    executions = _authorized_executions(request, run_id)
    match = next((e for e in executions if e.execution_id == execution_id), None)
    if match is None:
        raise TaskNotFoundError(f"未知 execution_id '{execution_id}'：不属于 run '{run_id}'")
    events = [e for e in match.trajectory.events if e.seq > after_seq]
    return JSONResponse(
        {
            "execution_id": execution_id,
            "coverage": match.coverage,
            "events": [
                {
                    "seq": e.seq,
                    "kind": e.kind,
                    "at": e.at.isoformat(),
                    "node_id": e.node_id,
                    "action_id": e.action_id,
                    "status": e.status,
                }
                for e in events
            ],
        }
    )


@router.get("/v1/agent/runs/{run_id}/executions/{execution_id}/snapshots/{snapshot_id}")
async def get_agent_snapshot(
    run_id: str, execution_id: str, snapshot_id: str, request: Request
) -> JSONResponse:
    """输入快照清单。只给来源结构，不给正文，也不给可反查的内容指纹。"""

    from ..observability.projections import snapshot_dto

    executions = _authorized_executions(request, run_id)
    match = next((e for e in executions if e.execution_id == execution_id), None)
    if match is None:
        raise TaskNotFoundError(f"未知 execution_id '{execution_id}'：不属于 run '{run_id}'")
    snapshot = next(
        (s for s in match.trajectory.snapshots if s.snapshot_id == snapshot_id), None
    )
    if snapshot is None:
        raise TaskNotFoundError(f"未知 snapshot_id '{snapshot_id}'")
    return JSONResponse(snapshot_dto(snapshot))
