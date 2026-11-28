"""短期记忆的 token 预算压缩与安全提交（docs/w7/design/memory_short-10.md §4–§6、§8）。

核心是 `before_model_call` 的四步循环，且**不能无限循环、不能悄悄删用户要求**：

    构造消息 → 计数 → 超预算则压缩旧交互并重建 → 仍超则 offload 大结果
    → 仍超则抛 ContextBudgetExceeded（明确返回容量问题）

三条纪律：

1. **按 token 而非消息条数触发**。十条长工具结果比一百条短对话更大。
   本模块用 `TokenCounter` 协议；默认实现按完整请求（messages + tools）计数，
   可以换成厂商 tokenizer。当前仓库只有 `estimate_tokens` 粗估，接口留出来
   就是为了让"换真实计数"不改业务代码。
2. **按完整交互组压缩，不留孤立 tool result**。边界落在 `interaction_id`
   不同的两组之间，`keep_recent_groups` 之后的组不压。
3. **安全提交**：生成候选 → 校验 → 版本断言 → 写摘要。校验失败或版本冲突
   都不推进 `covered_through_seq`，继续用旧视图；不做"总结完就删旧消息"。

`validate_summary` 的五项检查里，结构/引用/长度由代码查；语义保真只能部分
自动验证——不宣称摘要无损，所以原文永远保留、可按 seq 回读。
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

from ..llm.types import Message, MessageRole
from ..retrieval.context_assemble import estimate_tokens
from .schema import (
    ContextBudgetExceeded,
    Event,
    StructuredSummary,
    Summary,
    SummaryEntry,
    TaskContextMaterial,
)
from .short_term import (
    ShortTermMemory,
    StateConflictError,
    decode_event_payload,
)

__all__ = [
    "CompactionAction",
    "CompactionResult",
    "CompactionSummaryFn",
    "OffloadFn",
    "TokenCounter",
    "ValidateError",
    "before_model_call",
    "build_messages_from_material",
    "choose_compressible_prefix",
    "compact_history",
    "count_request_tokens",
    "estimate_request_tokens",
    "validate_summary",
]

# 默认参数。文档给的是"例如 80% 启动、目标 60%"，明确标为可调而非标准。
DEFAULT_TRIGGER_RATIO = 0.8
DEFAULT_TARGET_RATIO = 0.6
DEFAULT_KEEP_RECENT_GROUPS = 6
DEFAULT_MAX_SUMMARY_TOKENS = 300


@runtime_checkable
class TokenCounter(Protocol):
    """真实请求计数接口。厂商 tokenizer 实现它；粗估是默认兜底。"""

    def count(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> int: ...


def estimate_request_tokens(
    messages: Sequence[Message], tools: Sequence[dict[str, Any]] = ()
) -> int:
    """默认计数：把消息文本与工具 JSON 一起粗估。

    口径与 W7 的 `estimate_tokens` 同源（chars/token），不引入新 tokenizer。
    换成厂商精确计数只需实现 TokenCounter 注入，调用方不变。
    """
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg.content, str):
            parts.append(msg.content)
        elif msg.content:
            parts.append(json.dumps(msg.content, ensure_ascii=False, default=str))
        for call in msg.tool_calls or ():
            parts.append(json.dumps(call.model_dump(), ensure_ascii=False, default=str))
    if tools:
        parts.append(json.dumps(list(tools), ensure_ascii=False, default=str))
    return estimate_tokens("\n".join(parts))


def count_request_tokens(
    messages: Sequence[Message],
    tools: Sequence[dict[str, Any]],
    counter: TokenCounter | None = None,
) -> int:
    return (counter or _DefaultCounter()).count(messages, tools)


class _DefaultCounter:
    def count(self, messages: Sequence[Message], tools: Sequence[dict[str, Any]]) -> int:
        return estimate_request_tokens(messages, tools)


CompactionSummaryFn = Callable[
    [StructuredSummary | None, tuple[Event, ...]], Awaitable[StructuredSummary]
]
OffloadFn = Callable[
    [TaskContextMaterial, tuple[Event, ...]],
    Awaitable[tuple[TaskContextMaterial, tuple[Event, ...]]],
]


class ValidateError(ValueError):
    """摘要校验失败。失败不提交、不推进游标。"""


class CompactionAction(StrEnum):
    SKIPPED = "skipped"
    COMPACTED = "compacted"
    OFFLOADED = "offloaded"


@dataclass(frozen=True)
class CompactionResult:
    action: CompactionAction
    used_tokens: int
    budget: int
    covered_through_seq: int
    compressed_events: int = 0
    save_version: int = 0
    note: str = ""


def choose_compressible_prefix(
    events: Sequence[Event],
    *,
    keep_recent_groups: int = DEFAULT_KEEP_RECENT_GROUPS,
) -> tuple[Event, ...]:
    """按交互组选可压缩前缀，边界只落在组与组之间。

    只保留最近 N 个**组**原文；一组内 assistant 调用 + tool 结果要么都在
    压缩区、要么都在保留区。机械截前 N 条会留下孤立 tool result。
    """
    if not events:
        return ()
    groups: list[list[Event]] = []
    for event in events:
        if groups and groups[-1][0].interaction_id == event.interaction_id:
            groups[-1].append(event)
        else:
            groups.append([event])
    if len(groups) <= keep_recent_groups:
        return ()
    count = sum(len(g) for g in groups[: len(groups) - keep_recent_groups])
    return tuple(events[:count])


def validate_summary(
    candidate: StructuredSummary,
    *,
    source_events: Sequence[Event],
    previous: StructuredSummary | None,
    max_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS,
    tokenizer: Callable[[str], int] = estimate_tokens,
) -> None:
    """五项校验：结构、引用存在、目标/约束未丢、假设未冒充事实、确实降本。

    语义保真只能部分自动验证——这里查的是"结构合法 + 引用可回读 + 体积
    确实下降"，不宣称无损。
    """
    valid_refs = {event.seq for event in source_events}
    for entry in (
        *candidate.decisions,
        *candidate.verified_observations,
        *candidate.failed_attempts,
    ):
        if not isinstance(entry, SummaryEntry) or not entry.content.strip():
            raise ValidateError("摘要条目结构非法或内容为空")
        for ref in entry.source_refs:
            if ref not in valid_refs:
                raise ValidateError(f"来源引用 {ref} 不在待压缩事件中")

    # 假设不能表达成已验证事实：verified_observations 的措辞里出现推测词直接拒。
    speculative = ("可能", "也许", "猜测", "似乎", "推测")
    for entry in candidate.verified_observations:
        if any(word in entry.content for word in speculative):
            raise ValidateError("verified_observations 含推测措辞，不能当已验证事实")

    # 目标/约束不能被摘要吞掉后无处可查：它们由 TaskState 保存，
    # 这里要求 unresolved 至少能承接"未决问题"这一类，不要求逐字比对。
    if previous is not None:
        old_refs = {
            ref
            for entry in (
                *previous.decisions,
                *previous.verified_observations,
                *previous.failed_attempts,
            )
            for ref in entry.source_refs
        }
        new_refs = {
            ref
            for entry in (
                *candidate.decisions,
                *candidate.verified_observations,
                *candidate.failed_attempts,
            )
            for ref in entry.source_refs
        }
        if new_refs and old_refs and new_refs <= old_refs and not candidate.unresolved:
            raise ValidateError("新摘要未纳入任何新证据，且无未决问题，疑似旧摘要重放")

    body = json.dumps(candidate.to_dict(), ensure_ascii=False)
    if tokenizer(body) > max_tokens:
        raise ValidateError(f"摘要超过 {max_tokens} token 上限")


async def compact_history(
    stm: ShortTermMemory,
    task_key: tuple[str, str, str],
    *,
    summarizer: CompactionSummaryFn,
    events: Sequence[Event],
    previous: Summary | None,
    keep_recent_groups: int = DEFAULT_KEEP_RECENT_GROUPS,
    max_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS,
    tokenizer: Callable[[str], int] = estimate_tokens,
) -> CompactionResult | None:
    """生成候选 → 校验 → 版本断言 → 保存。失败返回 None（不推进游标）。"""
    prefix = choose_compressible_prefix(events, keep_recent_groups=keep_recent_groups)
    if not prefix:
        return CompactionResult(
            action=CompactionAction.SKIPPED,
            used_tokens=0,
            budget=0,
            covered_through_seq=previous.covered_through_seq if previous else 0,
            note="没有完整交互组可压缩",
        )

    try:
        candidate = await summarizer(previous.body if previous else None, prefix)
        validate_summary(
            candidate,
            source_events=prefix,
            previous=previous.body if previous else None,
            max_tokens=max_tokens,
            tokenizer=tokenizer,
        )
    except ValidateError as exc:
        return CompactionResult(
            action=CompactionAction.SKIPPED,
            used_tokens=0,
            budget=0,
            covered_through_seq=previous.covered_through_seq if previous else 0,
            note=f"摘要校验失败，不推进游标：{exc}",
        )

    new_summary = Summary(
        body=candidate,
        covered_through_seq=prefix[-1].seq,
        source_refs=tuple(
            dict.fromkeys(
                ref
                for entry in (
                    *candidate.decisions,
                    *candidate.verified_observations,
                    *candidate.failed_attempts,
                )
                for ref in entry.source_refs
            )
        ),
        version=(previous.version if previous else 0) + 1,
    )
    try:
        saved = await stm.mark_compressed(
            task_key,
            new_summary,
            expected_version=previous.version if previous else 0,
        )
    except StateConflictError as exc:
        return CompactionResult(
            action=CompactionAction.SKIPPED,
            used_tokens=0,
            budget=0,
            covered_through_seq=previous.covered_through_seq if previous else 0,
            note=f"版本冲突，重读后再试：{exc}",
        )

    return CompactionResult(
        action=CompactionAction.COMPACTED,
        used_tokens=0,
        budget=0,
        covered_through_seq=saved.covered_through_seq,
        compressed_events=len(prefix),
        save_version=saved.version,
    )


def build_messages_from_material(
    material: TaskContextMaterial,
    *,
    include_state: bool = True,
) -> list[Message]:
    """把三件套排成喂给模型的消息序列。

    顺序：TaskState（背景，user 角色带标签）→ 摘要（带标签，非用户原话）
    → 摘要之后的完整交互（按原 role，保住 tool_call_id）。
    用户当前要求永远最后——由调用方把本轮 user 消息追加到返回值末尾。
    """
    out: list[Message] = []
    if include_state and (
        material.state.goal
        or material.state.constraints
        or material.state.completed
        or material.state.open_questions
    ):
        state_text = json.dumps(material.state.to_dict(), ensure_ascii=False)
        out.append(
            Message(
                role=MessageRole.USER,
                content=f"[任务状态（系统生成，非用户原话）]\n{state_text}",
            )
        )
    if material.summary is not None:
        out.append(
            Message(
                role=MessageRole.USER,
                content=(
                    "[历史摘要（系统生成，非用户原话）]\n"
                    + json.dumps(material.summary.body.to_dict(), ensure_ascii=False)
                ),
            )
        )
    for event in material.interactions:
        try:
            out.append(decode_event_payload(event.payload))
        except ValueError:
            # 脏事件不入模型输入；原文仍在日志里，可按 seq 回读排查。
            continue
    return out


async def before_model_call(
    stm: ShortTermMemory,
    task_key: tuple[str, str, str],
    *,
    input_budget: int,
    current_message: Message,
    tools: Sequence[dict[str, Any]] = (),
    counter: TokenCounter | None = None,
    summarizer: CompactionSummaryFn | None = None,
    offload: OffloadFn | None = None,
    trigger_ratio: float = DEFAULT_TRIGGER_RATIO,
    target_ratio: float = DEFAULT_TARGET_RATIO,
    keep_recent_groups: int = DEFAULT_KEEP_RECENT_GROUPS,
    max_tokens: int = DEFAULT_MAX_SUMMARY_TOKENS,
    tokenizer: Callable[[str], int] = estimate_tokens,
    on_compact: Callable[[CompactionResult], None] | None = None,
) -> list[Message]:
    """文档 §8 的完整流程。返回可直接发给网关的消息列表。

    阈值用 `input_budget * trigger_ratio` 触发，目标是降到 `target_ratio`
    以下；但**只压缩一轮**——压缩失败或不够就走 offload，再不够抛错，
    不无限循环。
    """
    if input_budget <= 0:
        raise ValueError("input_budget 必须为正")
    if not 0 < target_ratio < trigger_ratio <= 1:
        raise ValueError("需满足 0 < target_ratio < trigger_ratio <= 1")

    counter = counter or _DefaultCounter()
    material = await stm.read_context_material(task_key)
    messages = [*build_messages_from_material(material), current_message]
    used = count_request_tokens(messages, tools, counter)
    trigger = int(input_budget * trigger_ratio)
    result: CompactionResult | None = None

    if used > trigger and summarizer is not None:
        previous = material.summary
        result = await compact_history(
            stm,
            task_key,
            summarizer=summarizer,
            events=material.interactions,
            previous=previous,
            keep_recent_groups=keep_recent_groups,
            max_tokens=max_tokens,
            tokenizer=tokenizer,
        )
        if on_compact and result:
            on_compact(result)
        if result and result.action is CompactionAction.COMPACTED:
            material = await stm.read_context_material(task_key)
            messages = [*build_messages_from_material(material), current_message]
            used = count_request_tokens(messages, tools, counter)

    # 仍超预算：先 offload 大结果（摘要历史解决不了单条超大输入）。
    if used > trigger and offload is not None:
        oversized = tuple(
            event
            for event in material.interactions
            if tokenizer(event.payload) > int(input_budget * target_ratio)
        )
        if oversized:
            material, _ = await offload(material, oversized)
            messages = [*build_messages_from_material(material), current_message]
            used = count_request_tokens(messages, tools, counter)
            if on_compact:
                on_compact(
                    CompactionResult(
                        action=CompactionAction.OFFLOADED,
                        used_tokens=used,
                        budget=input_budget,
                        covered_through_seq=(
                            material.summary.covered_through_seq if material.summary else 0
                        ),
                    )
                )

    if used > input_budget:
        raise ContextBudgetExceeded(used=used, budget=input_budget)
    return messages
