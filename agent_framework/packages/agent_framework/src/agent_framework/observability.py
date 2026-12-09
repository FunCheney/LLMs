"""可观测的最小实现（architecture §5，但它是全项目的根）。

三件事：

1. `request_id` 用 contextvar 贯穿，**不层层传参**；
2. 每个请求产出**一条**固定字段的 JSON 日志（字段名一旦定下，W11 的成本看板直接读它）；
3. 成本计算与密钥打码这两个"错了很难发现"的逻辑放这里，只写一份。
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import uuid4

from .config import Pricing
from .llm.types import Usage

request_id_var: ContextVar[str] = ContextVar("request_id", default="")

# W2 D3：一次用户任务 = 一个 trace_id，任务内的每次 LLM / 工具调用 = 一个 span_id。
# 与 request_id 分开的原因：一次任务可能跨多次 HTTP（前端轮询、队列消费），
# 用 request_id 冒充 trace_id 会让"同一个任务"在日志里碎成好几段。
trace_id_var: ContextVar[str] = ContextVar("trace_id", default="")
span_id_var: ContextVar[str] = ContextVar("span_id", default="")

# W13：run 的主体维度与逻辑回放点。与 request_id / trace_id 分开的原因一样——
# 它们是**分组维度**（同一会话可能跨多次请求），不是一次请求的身份。
# 只由应用边界（server/middleware.py）写入，业务代码不各自去读 header。
session_id_var: ContextVar[str] = ContextVar("session_id", default="")
user_id_var: ContextVar[str] = ContextVar("user_id", default="")
tenant_id_var: ContextVar[str] = ContextVar("tenant_id", default="")
checkpoint_id_var: ContextVar[str] = ContextVar("checkpoint_id", default="")

_LOG = logging.getLogger("agent_framework.request")
_ROUTER_LOG = logging.getLogger("agent_framework.router")
_CANDIDATE_LOG = logging.getLogger("agent_framework.llm.candidate")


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
# 进程级 prompt 版本表（W12）
# --------------------------------------------------------------------------- #
#
# 为什么不放 contextvar：prompt 版本在进程启动时由 pin 定死，整个生命周期不变，
# 是**进程属性**而不是请求属性。做成 contextvar 会诱使有人「按请求切 prompt」，
# 那样一致性校验与成本归因全部失效。
#
# 为什么由应用边界注册而不是让 emit 自己去扫目录：`observability` 是 W1 的根，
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
    """把当前 trace 绑到一个回放点（§3.1）。

    当前生产路径用 `trace_id:turn` 作逻辑 id；接 `memory/short_term.py` 的真实
    `Checkpoint` 时换成真实 id 即可，字段口径（`state.checkpoint_id`）不变。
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


@dataclass(slots=True)
class RequestLog:
    """一次请求的完整记录。字段与 architecture §5 对齐。

    `usage_estimated` 是第 18 个字段：字段从 17 变 18 是允许的（信息更全），
    漏掉一个才不允许——没有它就分不清"成本低"和"厂商没给 usage"。
    """

    request_id: str = ""
    task: str = ""
    tier: str = ""
    provider: str = ""
    model: str = ""
    fallback_from: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    currency: str = "USD"
    latency_ms: float = 0.0
    first_token_ms: float | None = None
    retry_count: int = 0
    finish_reason: str = "unknown"
    error_code: str | None = None
    stream: bool = False
    usage_estimated: bool = False

    # W2 D3 追加的两个字段（只加不改：W1 那 18 个字段的语义一个字都没动，
    # 否则 W11 的成本看板与历史日志会变成两套口径）。
    trace_id: str = ""
    span_id: str = ""

    # W11 D5 追加：这条请求的答案来自语义缓存。
    #
    # 为什么必须单独一个字段：命中缓存的日志 `cost=0 & usage=0`，与
    # "mock 厂商"、"厂商没给 usage 于是估算成 0" 在数值上完全一样。
    # 没有这个字段，成本看板会把"缓存省了多少钱"和"这笔钱根本没算清"
    # 加进同一个格子，而这两件事的处置完全相反。
    cache_hit: bool = False

    # W12 追加：这条请求用的是哪几份 prompt（`id → id@version#digest`）。
    #
    # 为什么不只写进评测报告：报告只覆盖「评测那一刻」，而线上被追问的是
    # 「上周三那条答错的 trace 用的是哪版 prompt」。只有日志里带版本，
    # 才能从一条 trace 反查到版本、再反查到当时的评测与回滚目标。
    #
    # 带指纹而不只是版本号：版本号被复用（改了内容没升版）时，日志里两个
    # `w4-v1` 无法区分，而指纹是唯一证据。
    prompt_versions: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["request_id"] = self.request_id or "-"
        payload["trace_id"] = self.trace_id or "-"
        payload["span_id"] = self.span_id or "-"
        # 稳定排序：同一套资产两次跑出的日志要逐字节可比，否则 diff 全是噪声。
        # 空字典原样保留——「没注册」本身就是要被看见的信号，不该伪装成 "-"。
        payload["prompt_versions"] = dict(sorted(self.prompt_versions.items()))

        return payload


def emit(record: RequestLog, *, logger: logging.Logger | None = None) -> None:
    """输出一条结构化日志。

    W1 直接打 JSON 到 logging；W3 接 Langfuse 时只换 exporter，字段不动。

    trace_id / span_id 在这里统一补：调用方（client.py 的 6 处 emit）
    不用各自去读 contextvar，少写一处就少一个"日志里 trace 断掉"的可能。

    prompt 版本同理：在**这里**补而不是让 6 处调用点各自填。少填一处，
    那条 trace 就再也反查不到它跑的是哪版 prompt——而它恰好可能是出问题的那条。
    """

    target = logger or _LOG

    if not record.trace_id:
        record.trace_id = current_trace_id()

    if not record.span_id:
        record.span_id = current_span_id()

    if not record.prompt_versions:
        record.prompt_versions = current_prompt_versions()

    target.info(json.dumps(record.as_dict(), ensure_ascii=False, default=str, sort_keys=True))


def emit_candidate_failure(alias: str, attempt: int, code: str, message: str) -> None:
    """候选失败单独打 WARNING，**不**计入 RequestLog。

    一个请求可能试 3 个候选，但只允许产出一条 RequestLog（architecture §5），
    否则 W11 统计请求量与成本时会翻倍。
    """

    _CANDIDATE_LOG.warning(
        "candidate failed alias=%s attempt=%d code=%s message=%s",
        alias,
        attempt,
        code,
        message,
    )


def router_log() -> logging.Logger:
    """router 的回落提示走这里（未知 task 静默回落比报错更危险）。"""

    return _ROUTER_LOG


def get_request_logger() -> logging.Logger:
    """`RequestLog` 的输出通道。

    暴露它是为了让**读取方**（Day5 的基线脚本、W11 的成本看板 exporter）能挂
    handler 消费同一条日志，而不是各自 `time.monotonic()` 另造一套指标口径。
    写入口仍然是 `emit()`，这里只给读。
    """

    return _LOG


_FRAMEWORK_LOGGER = "agent_framework"


def configure_logging(level: int = logging.INFO) -> None:
    """让框架自己的结构化日志真正可见（幂等）。

    不配会怎样：root logger 默认 `WARNING`，而 `RequestLog` 是 `INFO`，
    于是"代码里 emit 了"与"日志里看得到"完全是两件事。这个缺陷很阴——
    Gate 验收项「`first_token_ms` 有数值入日志」看起来通过了（代码确实调了 emit），
    但 `uvicorn` 起来后一行都没有，直到 W11 做成本看板才发现历史数据是空的。
    Day5 真机联调时才暴露，所以修在这里。

    两条克制：

    - 只调 `agent_framework` 这一棵树的级别，不动 root、不动别人的 logger；
    - 宿主已经配了输出通道（pytest 的 caplog、生产的 JSON 日志采集）时**只调级别**，
      不抢输出，避免同一条日志被打两遍。
    """

    logger = logging.getLogger(_FRAMEWORK_LOGGER)
    logger.setLevel(level)

    if any(getattr(handler, "_agent_framework_owned", False) for handler in logger.handlers):
        return

    if logging.getLogger().handlers:
        return

    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    setattr(handler, "_agent_framework_owned", True)  # noqa: B010 - 打标记用于幂等判断
    logger.addHandler(handler)


def compute_cost(pricing: Pricing, usage: Usage) -> float:
    """成本 = 输入价 × 输入 token + 输出价 × 输出 token。

    - 用 `per`（每百万）除，不假设单位；
    - 保留 6 位小数：单次成本常在 0.0001 量级，按 2 位圆整会抹成 0，
      而"成本恒为 0"会让 W11 的熔断器彻底失效。
    """

    raw = (usage.input_tokens * pricing.input + usage.output_tokens * pricing.output) / pricing.per

    return round(raw, 6)


def mask_secret(value: str | None) -> str:
    """sk-abcdef...wxyz → `sk-***wxyz`；过短一律 `***`。

    日志里只允许出现这个形态：前缀用于判断"配错的是哪家"，尾 4 位用于对账。
    """

    if not value:
        return "***"

    if len(value) < 8:
        return "***"

    return f"{value[:3]}***{value[-4:]}"


@dataclass(slots=True)
class CostSummary:
    """便于测试与后续看板复用的成本摘要。"""

    cost: float
    currency: str
    usage: Usage = field(default_factory=Usage)
