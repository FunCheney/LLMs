"""脱敏：L0–L3 四级数据分级。

**脱敏必须发生在进入导出队列之前**，而不是导出时。理由：正文一旦进了内存队列，
所有 exporter、所有内存 recorder、所有日志 handler 都能拿到它——在导出层过滤
只保护了"最终写出去的那一份"，保护不了中间态。

| 级别 | 数据 | 默认策略 |
|---|---|---|
| L0 | 延迟、Token、状态码 | 允许记录 |
| L1 | 模型版本、工具名、Prompt 版本 | 允许记录 |
| L2 | 用户输入、模型输出、工具结果、记忆 | 受控采集、加密、限期保存 |
| L3 | API Key、密码、访问令牌 | **禁止记录** |

L3 没有"脱敏后记录"这个选项——它根本不进采集。`mask_secret` 那种
`sk-***wxyz` 形态只用于**已经泄露到日志里的**凭据做对账，不是 L3 的采集方式。

**异常消息、工具返回与嵌套对象都要处理**：只看顶层字符串会漏掉
`{"error": {"detail": {"api_key": "..."}}}` 这种形状。
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

__all__ = [
    "DataLevel",
    "Redactor",
    "RedactionPolicy",
    "classify_key",
    "fingerprint",
    "redact_value",
]

_LOG = logging.getLogger("agent_framework.observability.redaction")

# 凭据的键名形态。命中即 L3，直接丢弃——不脱敏、不指纹、什么都不留。
_SECRET_KEY_PATTERN = re.compile(
    r"(api[_-]?key|secret|password|passwd|authorization|credential|private[_-]?key"
    r"|access[_-]?key|session[_-]?key|bearer)",
    re.IGNORECASE,
)

# 单独处理 token：`_tokens`（复数）/ `token_count` 是计量，`access_token` 是凭据。
# 只认复数与计数形态——单数 `_token` 结尾一律按凭据处理，宁可多拦不可漏。
# 合并成一条正则会把 token 用量统计整片抹掉——成本看板直接归零，比泄露更隐蔽。
_TOKEN_MEASURE_PATTERN = re.compile(r"(_tokens|token_count|_token_count)$", re.IGNORECASE)
_TOKEN_SECRET_PATTERN = re.compile(r"(^|[._-])token($|[._-])", re.IGNORECASE)

# 正文类键名。命中即 L2，默认只留长度与指纹。
#
# **只匹配最后一个路径段**：语义属性是点分命名（`gen_ai.usage.input_tokens`），
# 对整串匹配会让 `input` 命中 `input_tokens`，把纯数值指标当正文脱敏掉——
# 那样成本与 token 统计会凭空归零，是比泄露更隐蔽的故障。
_CONTENT_KEY_PATTERN = re.compile(
    r"^(content|text|message|prompt|answer|input|output|observation|query|goal|task"
    r"|document|chunk|memory|history|tool_result|arguments|args)$",
    re.IGNORECASE,
)

# 计量类后缀。命中即 L0，优先于正文与 token 规则。
# `input_tokens` / `output_tokens` / `latency_ms` 是数字不是内容。
_MEASURE_SUFFIX_PATTERN = re.compile(
    r"(_tokens|_ms|_seconds|_count|_total|_ratio|_rate|_bytes|_size|_index|_no"
    r"|_id|_status|_code|_version|_digest|_tag|_kind|_type|_name)$",
    re.IGNORECASE,
)


class DataLevel(IntEnum):
    """数据敏感级别。数值越大越敏感。"""

    L0_METADATA = 0
    L1_IDENTITY = 1
    L2_CONTENT = 2
    L3_SECRET = 3


def classify_key(key: str) -> DataLevel:
    """按键名判定级别。键名判定不了时按 L1 处理（值本身不是正文）。

    判定顺序刻意是：凭据 → token 计量 → 计量后缀 → 正文 → 默认。

    token 的两条规则必须分开：`input_tokens` 是用量，`access_token` 是凭据。
    合并成一条正则会让成本统计整片归零——而归零的看板看起来一切正常。
    """

    segment = key.rsplit(".", 1)[-1]

    if _SECRET_KEY_PATTERN.search(key):
        return DataLevel.L3_SECRET

    if _TOKEN_MEASURE_PATTERN.search(segment):
        return DataLevel.L0_METADATA

    if _TOKEN_SECRET_PATTERN.search(key):
        return DataLevel.L3_SECRET

    if _MEASURE_SUFFIX_PATTERN.search(segment):
        return DataLevel.L0_METADATA

    if _CONTENT_KEY_PATTERN.match(segment):
        return DataLevel.L2_CONTENT

    return DataLevel.L1_IDENTITY


def fingerprint(value: str, key: bytes | None = None) -> str:
    """受控内容标签。

    用 HMAC 而不是裸 SHA-256：裸哈希对短文本（"是"、"1"）可枚举，
    攻击者能反推原文。有 key 就不行。

    **指纹只能支持比较，不能复原输入**。跨密钥版本不能直接判内容变化。
    """

    digest = hmac.new(key or b"", value.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest[:16]


@dataclass(frozen=True, slots=True)
class RedactionPolicy:
    """采集策略。

    `capture_content` 默认关闭。打开它需要额外授权，且只影响 L2——
    L3 无论如何都不采集。
    """

    capture_content: bool = False
    key: bytes = b""
    max_depth: int = 6
    max_items: int = 64
    max_string: int = 512


class Redactor:
    """按策略把任意结构压成可安全落盘的形式。

    处理三种形状：标量、映射、序列。**嵌套深度与元素数量都封顶**——
    工具返回一个 10MB 的列表时，不能让观测系统跟着 OOM。
    """

    def __init__(self, policy: RedactionPolicy | None = None) -> None:
        self.policy = policy or RedactionPolicy()
        self.errors = 0

    def redact(self, value: Any, *, key: str = "", depth: int = 0) -> Any:
        try:
            return self._redact(value, key=key, depth=depth)
        except Exception:  # noqa: BLE001 - 脱敏失败绝不能影响主流程
            self.errors += 1
            _LOG.warning("redaction failed key=%s", key, exc_info=True)
            return {"redaction_error": True}

    def _redact(self, value: Any, *, key: str, depth: int) -> Any:
        if depth > self.policy.max_depth:
            return {"truncated": "max_depth"}

        level = classify_key(key) if key else DataLevel.L0_METADATA

        if level is DataLevel.L3_SECRET:
            # L3 不留任何痕迹。"已脱敏"这个信号本身也是信息。
            return "[redacted:l3]"

        if isinstance(value, Mapping):
            items = list(value.items())
            out: dict[str, Any] = {}
            for name, item in items[: self.policy.max_items]:
                out[str(name)] = self._redact(item, key=str(name), depth=depth + 1)
            if len(items) > self.policy.max_items:
                out["_truncated_items"] = len(items) - self.policy.max_items
            return out

        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            items = list(value)
            out_list = [
                self._redact(item, key=key, depth=depth + 1)
                for item in items[: self.policy.max_items]
            ]
            if len(items) > self.policy.max_items:
                out_list.append({"_truncated_items": len(items) - self.policy.max_items})
            return out_list

        if isinstance(value, str):
            if level is DataLevel.L2_CONTENT and not self.policy.capture_content:
                return {
                    "len": len(value),
                    "tag": fingerprint(value, self.policy.key),
                }
            if len(value) > self.policy.max_string:
                return value[: self.policy.max_string] + "...[truncated]"
            return value

        if isinstance(value, (int, float, bool)) or value is None:
            # 数值、布尔、None 是 L0，原样保留。
            return value

        # 剩下的是不可安全序列化的对象（异常、自定义类、生成器）。
        # 用类型名 + 受控长度代替，绝不 str() 它——`str(exc)` 可能带正文与凭据。
        return {"type": type(value).__name__}


def redact_value(value: Any, policy: RedactionPolicy | None = None) -> Any:
    """便捷入口。生产装配应复用同一个 `Redactor` 实例以保留错误计数。"""

    return Redactor(policy).redact(value)
