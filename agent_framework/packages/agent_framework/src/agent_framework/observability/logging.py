"""结构化日志与成本口径。

两件事，各自只写一份：

1. 每个请求产出**一条**固定字段的 JSON 日志。字段名一旦定下，成本看板直接读它，
   所以只加不改——加字段是信息更全，改语义会让历史数据变成两套口径。
2. 成本计算与密钥打码这两个"错了很难发现"的逻辑放这里。

与 `context.py` 的分工：那边管身份怎么传，这里管身份怎么落成一条可聚合的记录。
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any

from ..config import Pricing
from ..llm.types import Usage
from .context import (
    current_prompt_versions,
    current_span_id,
    current_trace_id,
)

_LOG = logging.getLogger("agent_framework.request")
_ROUTER_LOG = logging.getLogger("agent_framework.router")
_CANDIDATE_LOG = logging.getLogger("agent_framework.llm.candidate")


@dataclass(slots=True)
class RequestLog:
    """一次请求的完整记录。

    `usage_estimated` 是必须保留的字段：没有它就分不清"成本低"和"厂商没给 usage"。

    `cache_hit` 同理。命中缓存的日志 `cost=0 & usage=0`，与"mock 厂商"、
    "厂商没给 usage 于是估算成 0" 在数值上完全一样。没有这个字段，成本看板会把
    "缓存省了多少钱"和"这笔钱根本没算清"加进同一个格子，而这两件事的处置完全相反。

    `prompt_versions` 带指纹而不只是版本号：版本号被复用（改了内容没升版）时，
    两个 `w4-v1` 无法区分，而指纹是唯一证据。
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

    trace_id: str = ""
    span_id: str = ""
    cache_hit: bool = False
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

    trace_id / span_id 在这里统一补：调用方不用各自去读 contextvar，
    少写一处就少一个"日志里 trace 断掉"的可能。

    prompt 版本同理：在**这里**补而不是让每个调用点各自填。少填一处，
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

    一个请求可能试 3 个候选，但只允许产出一条 RequestLog，
    否则统计请求量与成本时会翻倍。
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

    暴露它是为了让**读取方**（基线脚本、成本看板 exporter）能挂 handler
    消费同一条日志，而不是各自 `time.monotonic()` 另造一套指标口径。
    写入口仍然是 `emit()`，这里只给读。
    """

    return _LOG


_FRAMEWORK_LOGGER = "agent_framework"


def configure_logging(level: int = logging.INFO) -> None:
    """让框架自己的结构化日志真正可见（幂等）。

    不配会怎样：root logger 默认 `WARNING`，而 `RequestLog` 是 `INFO`，
    于是"代码里 emit 了"与"日志里看得到"完全是两件事。这个缺陷很阴——
    验收项「`first_token_ms` 有数值入日志」看起来通过了（代码确实调了 emit），
    但服务起来后一行都没有。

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
      而"成本恒为 0"会让熔断器彻底失效。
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
