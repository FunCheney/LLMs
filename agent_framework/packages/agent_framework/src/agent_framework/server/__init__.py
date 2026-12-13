"""HTTP / SSE 传输层（W1 Day4）。

- app.py            FastAPI 实例、依赖注入、异常处理器
- sse.py            StreamEvent -> SSE 帧编码
- routes_chat.py    POST /v1/chat（stream=true/false）
- routes_task.py    长任务端点
- routes_agent.py   POST /v1/agent/run（W13 agent loop 入口）
- agent_runtime.py  AgentRuntime 装配（W9 planner 接进 HTTP）
- auth.py           API Key 鉴权（默认关闭 = 只跑本地）
- errors.py         异常 → HTTP 响应体的唯一投影处
- middleware.py     请求 ID 贯穿 + `agent.run` root span（W13）

禁止：拼 prompt、直连厂商 HTTP、业务分支。

## 这一层导出 `create_app`，但**不**导出 `app`

原来的写法是「只导出纯函数」：`app.py` 在模块顶层 `app = create_app()`，
所以这里一旦 `from .app import create_app`，任何人 `from agent_framework.server.auth import ...`
都会连带把 FastAPI 实例建出来——import 变成一次看不见的初始化。

W12 D2 把那个副作用改成了 PEP 562 惰性属性（`app.py` 的 `__getattr__`），
`import` 不再构造任何东西。于是 `create_app` 可以正常导出，
而 `app`（那个全局单例）仍然只在 `uvicorn ...:app` 或显式 `from ... import app`
时才被建出来——想装配自己的服务的调用方，不必先生成一份用不上的。

## W13 补的三个导出

`build_agent_runtime` / `router` / `AgentRuntime` 是产品侧 `create_app()` 装配
agent loop 时真实用到的符号。公共 API 审计（`evals/scripts/w12/api_audit.py`）
要求「产品在用的符号能从子包浅路径导入」，所以这里显式 re-export，
而不是让产品穿到 `server.routes_agent` / `server.agent_runtime` 里拿。

`router` 名字虽短，但它是 `routes_agent` 那个 `APIRouter` 实例的**原名**；
产品侧写 `from agent_framework.server import router as agent_router`，
一处 alias 就把「哪个 router」说清楚了。

## W16 补的装配根

`RuntimeStack` / `build_runtime_stack` 让框架与产品都从同一处拿注册表、审批门、
护栏与 session store。放在 `server` 而不是顶层：这是「怎么把服务装起来」的
入口语义，和 `create_app` 同一层，不进顶层起步面。
"""

from .agent_runtime import AgentRuntime, build_agent_runtime
from .app import create_app
from .auth import (
    AUTH_INVALID,
    AUTH_REQUIRED,
    APIKeyAuth,
    AuthError,
    install_api_key_auth,
    parse_api_keys,
)
from .composition import RuntimeStack, build_runtime_stack
from .errors import error_body, install_error_handlers
from .middleware import RequestIDMiddleware
from .routes_agent import router

__all__ = [
    "APIKeyAuth",
    "AUTH_INVALID",
    "AUTH_REQUIRED",
    "AgentRuntime",
    "AuthError",
    "RequestIDMiddleware",
    "RuntimeStack",
    "build_agent_runtime",
    "build_runtime_stack",
    "create_app",
    "error_body",
    "install_api_key_auth",
    "install_error_handlers",
    "parse_api_keys",
    "router",
]
