"""上下文传播：身份与关联 ID 的 ContextVar 载体。

这里只做一件事——**用 contextvar 贯穿身份，不层层传参**。业务代码不各自去读
header，也不把 request_id 一路传进每个函数签名。

三类 ID 的边界（不要混用）：

- `request_id`  一次 HTTP/RPC 请求。一次任务可能跨多次请求（前端轮询、队列消费）。
- `trace_id`    一段关联执行链路。与 request 分开，否则"同一个任务"会在日志里碎成几段。
- `span_id`     一次具体操作。由 `tracing.span()` 写入。

主体维度（session / user / tenant）与回放点（checkpoint）是**分组维度**，不是一次
请求的身份，只由应用边界写入。

`Scope`（执行作用域）与这里的关系：`Scope` 是观测数据模型的关联键，由
`recorder` 分配；本模块是它的传播底座。两者都走 ContextVar，但语义不同——
`Scope` 回答"这条记录属于哪次执行的哪个节点"，本模块回答"当前进程上下文是谁"。
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import uuid4

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

# 一次用户任务 = 一个 trace_id，任务内的每次 LLM / 工具调用 = 一个 span_id。
# 与 request_id 分开的原因：一次任务可能跨多次 HTTP（前端轮询、队列消费），
# 用 request_id 冒充 trace_id 会让"同一个任务"在日志里碎成好几段。
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")
span_id_var: ContextVar[str] = ContextVar("span_id", default="")

# run 的主体维度与逻辑回放点。与 request_id / trace_id 分开的原因一样——
# 它们是**分组维度**（同一会话可能跨多次请求），不是一次请求的身份。
# 只由应用边界（server/middleware.py）写入，业务代码不各自去读 header。
session_id_var: ContextVar[str] = ContextVar("session_id", default="")
user_id_var: ContextVar[str] = ContextVar("user_id", default="")
tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="")
checkpoint_id_var: ContextVar[str] = ContextVar("checkpoint_id", default="")


def new_request_id() -> str:
    return "req_" + uuid4().hex[:12]


def new_trace_id() -> str:
    return "trace_" + uuid4().hex[:16]


def current_request_id() -> str:
    """读不到时返回空串。

    刻意**不抛异常**：日志少一个字段可以接受，但"打日志时抛异常"会把一个
    正常请求变成 500。空串由 `RequestLog.as_dict()` 统一替换为 "-"。
    """

    return request_id_var.get()


def current_trace_id() -> str:
    return trace_id_var.get()


def current_span_id() -> str:
    return span_id_var.get()


# --------------------------------------------------------------------------- #
# 进程级 prompt 版本表
# --------------------------------------------------------------------------- #
#
# 为什么不放 contextvar：prompt 版本在进程启动时由 pin 定死，整个生命周期不变，
# 是**进程属性**而不是请求属性。做成 contextvar 会诱使有人「按请求切 prompt」，
# 那样一致性校验与成本归因全部失效。
#
# 为什么由应用边界注册而不是让 emit 自己去扫目录：观测模块是框架的根，
# 不该反向依赖 prompt 资产与 YAML 解析。这里只留一个空容器，谁有资产谁填。

_prompt_versions: dict[str, str] = {}


def register_prompt_versions(versions: Mapping[str, str]) -> None:
    """注册本次进程生效的 prompt 版本（`id → id@version#digest`）。

    重复调用是覆盖而不是合并：进程只有一个真相，合并会让「新资产未注册」
    看起来像「旧资产还在生效」。
    """

    _prompt_versions.clear()
    _prompt_versions.update(versions)


def current_prompt_versions() -> dict[str, str]:
    """读不到时返回空字典：**没注册**与「没有 prompt」是两件事，由读者区分。"""

    return dict(_prompt_versions)


@contextmanager
def request_scope(request_id: str | None = None) -> Iterator[str]:
    """设置并复位 token。

    必须用 try/finally 复位：ASGI 的 task 会被复用，漏一次复位就会串号，
    表现为"两条不相干的请求共享同一个 request_id"——排查起来极其痛苦。
    """

    resolved = request_id or new_request_id()
    token = request_id_var.set(resolved)

    try:
        yield resolved
    finally:
        request_id_var.reset(token)


@contextmanager
def trace_scope(trace_id: str | None = None) -> Iterator[str]:
    """设置 trace_id 并复位（与 `request_scope` 同一手法）。

    后台任务（队列消费者）必须显式进这个 scope：它不经过 ASGI 中间件，
    否则一个任务的所有 span 会共享空 trace_id，trace 直接断成两截。
    """

    resolved = trace_id or new_trace_id()
    token = trace_id_var.set(resolved)

    try:
        yield resolved
    finally:
        trace_id_var.reset(token)


def current_session_id() -> str:
    return session_id_var.get()


def current_user_id() -> str:
    return user_id_var.get()


def current_tenant_id() -> str:
    return tenant_id_var.get()


def current_checkpoint_id() -> str:
    return checkpoint_id_var.get()


def bind_checkpoint(checkpoint_id: str) -> None:
    """把当前 trace 绑到一个回放点。

    当前生产路径用 `trace_id:turn` 作逻辑 id；接真实 `Checkpoint` 时换成真实 id
    即可，字段口径（`state.checkpoint_id`）不变。

    刻意**不**返回 token：这是进程级"当前回放点"，由 step span 构造时读取，
    跟着 `run_scope` 一起复位，不提供按请求篡改的入口。
    """

    checkpoint_id_var.set(checkpoint_id)


@contextmanager
def run_scope(
    *, session_id: str = "", user_id: str = "", tenant_id: str = ""
) -> Iterator[None]:
    """设置并复位本次 run 的主体维度（与 `request_scope` 同一手法）。

    ASGI 的 task 会被复用，漏一次复位就会串号——表现为两条不相干的会话
    在 Langfuse 里被归到同一个 session。这里一次性 set/reset 三个 token。
    """

    tokens = (
        session_id_var.set(session_id),
        user_id_var.set(user_id),
        tenant_id_var.set(tenant_id),
    )

    try:
        yield
    finally:
        session_id_var.reset(tokens[0])
        user_id_var.reset(tokens[1])
        tenant_id_var.reset(tokens[2])
        checkpoint_id_var.set("")
