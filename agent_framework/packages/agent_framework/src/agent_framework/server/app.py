"""框架的 HTTP 入口。

职责只有四件：组装 gateway / 会话层 / 并发闸门 / 任务队列，装 request_id 与 trace_id
中间件和错误契约，暴露 `/v1/chat` 与 `/v1/tasks`。

**禁止**：拼 prompt、直连厂商 HTTP、在路由层做重试、把 `/v1/chat` 塞进任务队列。

Day5 的两处抽离（都是"产品层要复用"逼出来的）：
`RequestIDMiddleware` → `server/middleware.py`、错误契约 → `server/errors.py`。
不抽的话，`apps/growth_agent` 要么复制一份错误码、要么 import 本模块时
连带执行顶层 `app = create_app()`（为了拿一个中间件而启动一个应用）。

W2 的两处：`session_store` 与 `limiter` 都做成**可注入**参数。
测试用内存实现、生产用 Redis + yaml 限额，走同一条装配代码——
"测试走一条路、生产走另一条"是这类项目最常见的假绿来源。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from agent_framework import __version__
from agent_framework.bootstrap import build_gateway, build_limiter
from agent_framework.llm.client import LLMGateway
from agent_framework.observability import Recorder, configure_logging
from agent_framework.observability.exporters import build_pipeline
from agent_framework.observability.tracing import TraceExporter, configure_exporter
from agent_framework.queue.base import TaskQueue
from agent_framework.queue.inmemory import InMemoryTaskQueue
from agent_framework.resilience.concurrency import ConcurrencyLimiter
from agent_framework.server.agent_runtime import AgentRuntime
from agent_framework.server.composition import build_runtime_stack
from agent_framework.server.errors import install_error_handlers
from agent_framework.server.middleware import RequestIDMiddleware
from agent_framework.server.routes_agent import router as agent_router
from agent_framework.server.routes_chat import router as chat_router
from agent_framework.server.routes_task import make_task_handler
from agent_framework.server.routes_task import router as task_router
from agent_framework.session.base import SessionStore


def create_app(
    gateway: LLMGateway | None = None,
    *,
    session_store: SessionStore | None = None,
    limiter: ConcurrencyLimiter | None = None,
    task_queue: TaskQueue | None = None,
    exporter: TraceExporter | None = None,
    agent_runtime: AgentRuntime | None = None,
    recorder: Recorder | None = None,
) -> FastAPI:
    # 应用边界才配日志：库本身不擅自改宿主的 logging 配置。
    configure_logging()
    # W16：prompt 绑定也移到装配根，和 skill / 护栏 / session 一次性装齐。
    # 这里不再单独调 bind_observability——两处调用会让"哪份版本生效"没有唯一答案。

    resolved_gateway = gateway if gateway is not None else build_gateway()
    settings = resolved_gateway.settings

    # 观测出口在应用边界注入（W3 D4 / W13）：`build_pipeline` 包住真实 exporter，
    # 负责非阻塞批量与按 trace 采样；缺 key 时内部 `build_exporter` 自己降级成 Noop，
    # 所以这里不需要 if——把"要不要上报"的判断留在 exporter 内部，只有一处真相。
    # lifespan 会调 `aclose()` 排空队列；谁建谁关。
    resolved_exporter = exporter if exporter is not None else build_pipeline(settings)
    configure_exporter(resolved_exporter)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # 谁建谁关：队列消费者、Redis 连接池、httpx 连接池。
            # 不关的后果在功能测试里永远看不到，压测时会以 `Too many open files`
            # 或"任务卡在 running"的形式出现。
            await app.state.task_queue.aclose()
            await app.state.session_store.aclose()
            await app.state.gateway.aclose()

            # exporter 可能持有 httpx 连接池（Langfuse）。谁建谁关。
            close_exporter = getattr(app.state.exporter, "aclose", None)

            if close_exporter is not None:
                await close_exporter()

    app = FastAPI(title="agent-framework", version=__version__, lifespan=lifespan)

    # 启动时只做结构校验，不建 adapter（懒加载）；测试可直接注入替身。
    app.state.gateway = resolved_gateway
    app.state.exporter = resolved_exporter
    app.state.limiter = limiter or build_limiter(resolved_gateway.catalog, settings)

    # W16：一份装配根产出 session store 与执行内核（含唯一注册表、审批门、护栏）。
    # 显式注入的 session_store / agent_runtime 仍有最高优先级，测试替身不受影响。
    stack = build_runtime_stack(
        resolved_gateway, settings=settings, session_store=session_store, recorder=recorder
    )
    app.state.stack = stack
    app.state.checkpoint = stack.checkpoint
    app.state.session_store = stack.session_store
    app.state.recorder = recorder
    app.state.settings = settings
    resolved_agent_runtime = agent_runtime if agent_runtime is not None else stack.agent_runtime
    app.state.agent_runtime = resolved_agent_runtime

    # W14：队列 handler 按载荷分发——ChatCall 走 W2 的一次模型调用，
    # AgentCall 走执行内核。长任务与同步 /v1/agent/run 从此是同一套语义。
    from .agent_task import make_task_dispatcher

    app.state.task_queue = task_queue or InMemoryTaskQueue(
        make_task_dispatcher(make_task_handler(resolved_gateway), resolved_agent_runtime),
        max_size=settings.task_queue_size,
        workers=settings.task_workers,
    )

    app.add_middleware(RequestIDMiddleware)
    app.include_router(chat_router)
    app.include_router(task_router)
    app.include_router(agent_router)
    install_error_handlers(app)

    @app.get("/health")
    async def health() -> dict[str, Any]:
        limiter_state = app.state.limiter
        queue_state = app.state.task_queue

        return {
            "status": "ok",
            "service": "agent-framework",
            "version": __version__,
            "session_backend": settings.session_backend,
            "in_flight": (
                limiter_state.in_flight() if isinstance(limiter_state, ConcurrencyLimiter) else {}
            ),
            "queue": (
                queue_state.snapshot()
                if isinstance(queue_state, InMemoryTaskQueue)
                else {"backend": type(queue_state).__name__}
            ),
        }

    return app


# ── 模块级 `app` 改成 PEP 562 惰性属性（W12 D2）──────────────────────────
#
# 原来这里写的是 `app = create_app()`：任何 `import agent_framework.server.app`
# 都会读一次 `models.yaml`、建一次 registry、开一个 Redis/内存 session store。
# 于是"想拿一个 `create_app` 来自己装配"的调用方，被迫先付一次它并不需要的初始化——
# 脚手架项目就是这么死的：`from ... import create_app` 那一刻，宿主进程里多了一个
# 谁也没在用、但已经连着资源池的 app。
#
# 改成惰性之后，`uvicorn agent_framework.server.app:app`（ops/Dockerfile 的 CMD）
# 与 `from ... import app`（既有冒烟测试）都照旧可用——它们本来就是"取属性"，
# 只是现在这个属性的生成时机从 import 挪到了第一次被取。
_app: FastAPI | None = None


def __getattr__(name: str) -> Any:
    global _app
    if name == "app":
        if _app is None:
            _app = create_app()
        return _app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    import uvicorn

    # 用工厂字符串而不是模块属性：`--reload` / 多 worker 时由 uvicorn 自己
    # 在子进程里构造，父进程不必先建一个用不上的 app。
    uvicorn.run("agent_framework.server.app:create_app", factory=True, host="0.0.0.0", port=8000)
