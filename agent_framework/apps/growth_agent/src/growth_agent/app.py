"""产品 HTTP 入口。

验证四件事：
1. 产品应用能独立启动；
2. 能 import 并消费 `agent_framework`（依赖方向单向，无循环）；
3. `/health` 报出框架版本，便于确认部署时两边版本一致；
4. 端点真的走一遍框架（路由 → adapter → 计量 → 日志），
   证明"框架可被消费"，而不是只能自测。

两处细节都是 Day5 才补的，且都不是"写法偏好"：

- **lifespan 里 `gateway.aclose()`**：不关 httpx client，长跑进程会
  `Too many open files`——功能测试一天都发现不了，W2 压测立刻炸。
- **错误契约复用 `install_error_handlers`**：本文件不写任何 `try/except`，
  否则同一个上游故障在框架与产品两侧会返回不同 code。

W6 新增：检索链路（`/v1/answer`）**不在启动时装配**。理由与代价见 `runtime.py`：
模型加载 18–20s，放进 lifespan 会让 healthcheck 超时；所以第一个 `/v1/answer`
请求承担冷启动，上线后应显式打一次预热请求（RUNBOOK §6）。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from agent_framework import (
    Settings,
    build_gateway,
    configure_exporter,
    configure_logging,
)
from agent_framework import __version__ as framework_version
from agent_framework.llm import LLMGateway
from agent_framework.observability.exporters import build_pipeline
from agent_framework.server import (
    RequestIDMiddleware,
    build_runtime_stack,
    install_api_key_auth,
    install_error_handlers,
)
from agent_framework.server import (
    router as agent_router,
)
from fastapi import FastAPI

import growth_agent
from growth_agent.routes_answer import router as answer_router
from growth_agent.routes_article import router as article_router
from growth_agent.routes_draft import router as draft_router
from growth_agent.routes_memory import router as memory_router
from growth_agent.routes_tools import router as tools_router
from growth_agent.runtime import close_runtime


def create_app(
    gateway: LLMGateway | None = None,
    *,
    settings: Settings | None = None,
    answerer: Any | None = None,
    seo: Any | None = None,
) -> FastAPI:
    """`answerer` / `seo` 是给测试与离线演示的注入口。

    必须是"显式注入"而不是"环境变量开关"——测试若靠 env 关掉检索，
    就永远测不到接线的真实行为（这正是 W5 留下的那道缺口）。

    W10 新增 `seo`：内容流水线的四个 stage 各调一次模型，靠真检索跑一次
    要 18–20s 冷启动；注入之后，`/v1/article` 的路由、错误翻译、部分失败
    收口全都能在毫秒级测到，而**不需要**把 gate 也一起 stub 掉。
    """

    # 产品应用同样要配：否则本进程里的 RequestLog 会被静默丢弃，
    # 表现为"框架说它记了日志，产品侧一条都查不到"。
    configure_logging()

    resolved_settings = settings or Settings()
    resolved_gateway = gateway if gateway is not None else build_gateway(resolved_settings)
    # W13：产品侧同样要装配观测出口。之前只有框架 server/app.py 配了 exporter，
    # 本进程产出的 span 全部落到 NoopExporter，表现为"框架说记了，产品侧查不到"。
    resolved_exporter = build_pipeline(resolved_settings)
    configure_exporter(resolved_exporter)

    # W16：prompt / skill / 护栏 / session 一次性装齐。产品只声明自己的内联
    # prompt 模块（框架不认识业务模块名），其余共享实例都由装配根持有。
    stack = build_runtime_stack(
        resolved_gateway,
        settings=resolved_settings,
        prompt_modules=(
            "growth_agent.answer",
            "growth_agent.pipeline.seo",
            "growth_agent.pipeline.style",
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            # 先放检索（线程池 + 模型），再放网关（httpx 连接池），最后排空 trace 队列。
            # 顺序反了不会报错，但会让"退出时挂住"的排查从线程池开始——
            # 而真正的原因可能是网关连接没关或队列还没 flush。
            await close_runtime(app)
            await app.state.gateway.aclose()
            await app.state.exporter.aclose()

    app = FastAPI(title="growth-agent", version=growth_agent.__version__, lifespan=lifespan)

    app.state.gateway = resolved_gateway
    app.state.exporter = resolved_exporter
    app.state.stack = stack
    # W17：断点存储也从装配根取，/v1/agent/runs/{id} 才能查同一份状态。
    app.state.checkpoint = stack.checkpoint
    # W13/W14：agent loop 走装配根产出的执行内核：默认只读 stub + 匿名主体，
    # 但注册表 / 审批门 / 护栏 / session store 与工具面是同一批实例。
    # W15 的 HITL 与四层护栏因此在这条链路上默认生效（不另建 gate）。
    app.state.agent_runtime = stack.agent_runtime
    app.state.session_store = stack.session_store
    # W10 的护栏编排器不再单独建：从装配根取，共享审批门与行为监控。
    app.state.guardrails = stack.guardrail
    app.state.settings = resolved_settings
    # 惰性装配用。Lock 在没有运行中的事件循环时也能构造（3.10+）。
    app.state.rag_lock = asyncio.Lock()
    app.state.rag = None
    app.state.answerer = answerer
    # W7：记忆运行时（MEMORY=governed 时由 ensure_answerer 惰性装配）。
    app.state.memory = None
    # W8：工具运行时（TOOLS=governed 时由 ensure_tools 惰性装配）。
    app.state.tools = None
    # W10：内容流水线（惰性装配）。注入的优先级最高。
    app.state.seo = seo

    # 鉴权必须**在** RequestID 之前加进列表：Starlette 的 `add_middleware`
    # 是"后加的更外层"，所以先加鉴权、后加 RequestID，最终 RequestID 在最外层。
    # 顺序反了的表现是 401 响应体里 `request_id == "-"`——
    # 而排障时最需要 request_id 的恰恰是被拒的那些请求。
    install_api_key_auth(app, resolved_settings)
    app.add_middleware(RequestIDMiddleware)
    install_error_handlers(app)
    app.include_router(draft_router)
    app.include_router(answer_router)
    app.include_router(memory_router)
    app.include_router(tools_router)
    app.include_router(article_router)
    app.include_router(agent_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "growth-agent",
            "version": growth_agent.__version__,
            "framework_version": framework_version,
            # 检索是惰性加载的，所以要能看出"现在到底就绪没有"：
            # 否则 p95 里那条 20s 的首请求只能靠猜是冷启动还是模型真慢。
            "rag": "ready" if getattr(app.state, "rag", None) is not None else "cold",
        }

    return app


app = create_app()


def main() -> None:
    import uvicorn

    uvicorn.run("growth_agent.app:app", host="0.0.0.0", port=8100)
