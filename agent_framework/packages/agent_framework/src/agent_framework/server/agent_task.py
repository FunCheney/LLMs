"""长任务的 agent 载荷与 handler（W14）。

`queue/` 的契约是"`ChatCall` 进、dict 出"，它不该知道 agent 是什么。
所以 agent 任务不走另一条队列，而是把载荷做成 `AgentCall`，
由 `make_task_dispatcher()` 按类型分发：

- `ChatCall` → 上游原来的 gateway.chat handler（W2 语义，零破坏）；
- `AgentCall` → `AgentRuntime.run()`（W14 新增）。

两者共用 `InMemoryTaskQueue` 的状态机、可见性与 trace 贯穿——
"长任务与短任务同一执行语义，只是宿主不同"落在同一处成立。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..llm.client import ChatCall
from ..queue.base import TaskHandler
from ..retrieval.acl import Principal
from .agent_runtime import AgentRuntime

__all__ = ["AgentCall", "TaskCall", "make_agent_task_handler", "make_task_dispatcher"]


@dataclass(slots=True)
class AgentCall:
    """一次排队的 agent 运行。字段与 `/v1/agent/run` 的请求体一一对应。"""

    task: str
    session_id: str | None = None
    max_steps: int | None = None
    principal: Principal | None = None
    # W17：断点 id。传了且 store 里有记录时按续跑语义跳过已完成步。
    run_id: str | None = None
    resume: bool = False


TaskCall = ChatCall | AgentCall


def make_agent_task_handler(runtime: AgentRuntime) -> TaskHandler:
    """把 `AgentCall` 交给执行内核，结果投影成队列可存的 dict。"""

    async def handler(call: ChatCall) -> dict[str, Any]:
        if not isinstance(call, AgentCall):
            raise TypeError("agent handler 只接受 AgentCall")
        result = await runtime.run(
            call.task,
            session_id=call.session_id,
            max_steps=call.max_steps,
            principal=call.principal,
            run_id=call.run_id,
            resume=call.resume,
        )
        return {
            "run_id": result.run_id,
            "status": result.status,
            "stop_reason": result.stop_reason,
            "answer": result.answer,
            "detail": result.detail,
            "steps_done": result.steps_done,
            "steps_total": result.steps_total,
            "trace": result.trace.as_dict(),
        }

    return handler


def make_task_dispatcher(chat_handler: TaskHandler, agent_runtime: AgentRuntime) -> TaskHandler:
    """一个 handler、两条执行路径：队列只看见一个入口。

    `chat_handler` 由装配方传入（W2 的 `routes_task.make_task_handler`），
    这样 agent_task 不反向依赖 routes，避免模块环。
    """

    agent = make_agent_task_handler(agent_runtime)

    async def handler(call: ChatCall) -> dict[str, Any]:
        if isinstance(call, AgentCall):
            return await agent(call)
        return await chat_handler(call)

    return handler
