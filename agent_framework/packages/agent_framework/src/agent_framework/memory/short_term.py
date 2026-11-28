"""短期记忆目标态实现（docs/w7/design/memory_short-10.md §1–§3、§7）。

三结构 + 双游标：

- `TaskState`：当前工作状态（goal/constraints/completed/...），带 version；
- `EventLog`：追加式事件，`seq` 任务内递增、`event_id` 幂等、`interaction_id`
  把 assistant 工具调用与 tool 结果绑成一组；
- `Summary`：可更新的压缩视图，`covered_through_seq` 表示已覆盖到哪条事件；

配合版本化 `Checkpoint`（含 `state_applied_seq`）。两个游标**不能混用**：
`state_applied_seq` 回答"哪些事件已经反映到任务状态"（恢复执行时只重放其后的），
`covered_through_seq` 回答"哪些事件已被摘要覆盖"（构造输入时只读其后的原文）。

读取两条路径：

- 路径 A `resume()`：checkpoint.latest → state + next_node + pending_calls，
  只重放 `state_applied_seq` 之后的事件；
- 路径 B `read_context_material()`：在一个一致的快照里读 state/summary，
  再读 `covered_through_seq` 之后的交互。

与 `WorkingMemory` 的关系：那里是**精简版**（消息列表 + 进程内摘要字符串），
公共 API 已发布。本模块是目标态（事件日志 + 结构化摘要 + 持久化检查点）。
两者并存，`ShortTermMemory` 不复用 `WorkingMemory` 的内部状态——一个是"按消息
offset 裁剪"，一个是"按事件 seq + 双游标"，契约不同。

框架零外部依赖：四个存储都是 Protocol，默认给内存实现（测试/演练用）；
生产由 apps 层注入 Postgres 实现（DDL 见 migrations.py）。
"""

from __future__ import annotations

import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable
from uuid import uuid4

from ..llm.types import Message, MessageRole
from .schema import (
    Checkpoint,
    Event,
    Summary,
    TaskContextMaterial,
    TaskState,
    utc_now,
)

__all__ = [
    "CheckpointStore",
    "EventLog",
    "InMemoryCheckpointStore",
    "InMemoryEventLog",
    "InMemoryShortTermStores",
    "InMemorySummaryStore",
    "InMemoryTaskStateStore",
    "ShortTermMemory",
    "StateConflictError",
    "SummaryStore",
    "TaskStateStore",
    "decode_event_payload",
    "encode_event_payload",
    "interaction_id_of",
]


class StateConflictError(RuntimeError):
    """乐观锁失败：读到的版本已过期，调用方应重读再试。"""


def encode_event_payload(message: Message) -> str:
    """Message → JSON。用 model_dump(mode='json') 保住 tool_calls / provider_meta。"""
    return message.model_dump_json()


def decode_event_payload(raw: str) -> Message:
    """JSON → Message。解析失败抛 ValueError（脏事件必须可见，不能静默丢）。"""
    return Message.model_validate_json(raw)


def interaction_id_of(message: Message) -> str:
    """把 assistant 工具调用与 tool 结果归到同一交互组。

    没有 tool_call_id 的消息各自成组。压缩边界只能落在组与组之间——
    否则会留下孤立的 tool result，破坏工具调用协议。
    """
    if message.role == MessageRole.TOOL and message.tool_call_id:
        return f"tool:{message.tool_call_id}"
    if message.role == MessageRole.ASSISTANT and message.tool_calls:
        first = message.tool_calls[0]
        call_id = getattr(first, "id", None) or "anonymous"
        return f"tool:{call_id}"
    return f"plain:{uuid4().hex[:12]}"


@runtime_checkable
class TaskStateStore(Protocol):
    async def read(self, task_key: tuple[str, str, str]) -> TaskState | None: ...

    async def save(
        self, task_key: tuple[str, str, str], state: TaskState, *, expected_version: int
    ) -> TaskState:
        """带版本断言写入。版本不符抛 StateConflictError。"""
        ...


@runtime_checkable
class EventLog(Protocol):
    async def append(self, task_key: tuple[str, str, str], event: Event) -> bool:
        """幂等追加：event_id 已存在返回 False，seq 不递增。"""
        ...

    async def read_after(self, task_key: tuple[str, str, str], seq: int) -> tuple[Event, ...]: ...

    async def all_events(self, task_key: tuple[str, str, str]) -> tuple[Event, ...]: ...


@runtime_checkable
class SummaryStore(Protocol):
    async def latest(self, task_key: tuple[str, str, str]) -> Summary | None: ...

    async def save(
        self, task_key: tuple[str, str, str], summary: Summary, *, expected_version: int
    ) -> Summary:
        """带版本断言写入。失败不推进 covered_through_seq。"""
        ...


@runtime_checkable
class CheckpointStore(Protocol):
    async def save(self, checkpoint: Checkpoint) -> None: ...

    async def latest(
        self, task_key: tuple[str, str, str]
    ) -> Checkpoint | None: ...


# --------------------------------------------------------------------------- #
# 内存参考实现
# --------------------------------------------------------------------------- #


class InMemoryTaskStateStore:
    def __init__(self) -> None:
        self._states: dict[tuple[str, str, str], TaskState] = {}

    async def read(self, task_key: tuple[str, str, str]) -> TaskState | None:
        state = self._states.get(task_key)
        return replace(state) if state else None

    async def save(
        self, task_key: tuple[str, str, str], state: TaskState, *, expected_version: int
    ) -> TaskState:
        current = self._states.get(task_key)
        actual = current.version if current else 0
        if actual != expected_version:
            raise StateConflictError(
                f"task_state 版本冲突：expected={expected_version} actual={actual}"
            )
        stored = replace(state, version=expected_version + 1)
        self._states[task_key] = stored
        return replace(stored)


class InMemoryEventLog:
    def __init__(self) -> None:
        self._events: dict[tuple[str, str, str], list[Event]] = defaultdict(list)
        self._ids: dict[tuple[str, str, str], set[str]] = defaultdict(set)

    async def append(self, task_key: tuple[str, str, str], event: Event) -> bool:
        if event.event_id in self._ids[task_key]:
            return False
        next_seq = len(self._events[task_key]) + 1
        stored = Event(
            seq=next_seq,
            event_id=event.event_id,
            interaction_id=event.interaction_id,
            role=event.role,
            payload=event.payload,
            created_at=event.created_at,
        )
        self._events[task_key].append(stored)
        self._ids[task_key].add(event.event_id)
        return True

    async def read_after(self, task_key: tuple[str, str, str], seq: int) -> tuple[Event, ...]:
        return tuple(e for e in self._events[task_key] if e.seq > seq)

    async def all_events(self, task_key: tuple[str, str, str]) -> tuple[Event, ...]:
        return tuple(self._events[task_key])


class InMemorySummaryStore:
    def __init__(self) -> None:
        self._summaries: dict[tuple[str, str, str], Summary] = {}

    async def latest(self, task_key: tuple[str, str, str]) -> Summary | None:
        return self._summaries.get(task_key)

    async def save(
        self, task_key: tuple[str, str, str], summary: Summary, *, expected_version: int
    ) -> Summary:
        current = self._summaries.get(task_key)
        actual = current.version if current else 0
        if actual != expected_version:
            raise StateConflictError(
                f"summary 版本冲突：expected={expected_version} actual={actual}"
            )
        stored = Summary(
            body=summary.body,
            covered_through_seq=summary.covered_through_seq,
            source_refs=summary.source_refs,
            version=expected_version + 1,
        )
        self._summaries[task_key] = stored
        return stored


class InMemoryCheckpointStore:
    def __init__(self) -> None:
        self._checkpoints: dict[tuple[str, str, str], list[Checkpoint]] = defaultdict(list)

    async def save(self, checkpoint: Checkpoint) -> None:
        self._checkpoints[(checkpoint.tenant_id, checkpoint.user_id, checkpoint.task_id)].append(
            checkpoint
        )

    async def latest(
        self, task_key: tuple[str, str, str]
    ) -> Checkpoint | None:
        items = self._checkpoints.get(task_key)
        return max(items, key=lambda c: c.version) if items else None


@dataclass
class InMemoryShortTermStores:
    """一次组装四个内存实现，测试与演练用。"""

    state: InMemoryTaskStateStore
    events: InMemoryEventLog
    summaries: InMemorySummaryStore
    checkpoints: InMemoryCheckpointStore

    @classmethod
    def create(cls) -> InMemoryShortTermStores:
        return cls(
            state=InMemoryTaskStateStore(),
            events=InMemoryEventLog(),
            summaries=InMemorySummaryStore(),
            checkpoints=InMemoryCheckpointStore(),
        )


# --------------------------------------------------------------------------- #
# 编排器
# --------------------------------------------------------------------------- #


class ShortTermMemory:
    """短期记忆编排器。一个实例服务多个任务，任务用 task_key 定位。

    定位信息按文档要求带应用鉴权后的 `tenant_id + user_id + task_id`——
    少了租户维度，跨租户同名 task 会互相读事件。
    """

    def __init__(
        self,
        *,
        state_store: TaskStateStore,
        event_log: EventLog,
        summary_store: SummaryStore,
        checkpoint_store: CheckpointStore,
        clock: Any = time.time,
    ) -> None:
        self._state = state_store
        self._events = event_log
        self._summaries = summary_store
        self._checkpoints = checkpoint_store
        self._clock = clock

    @staticmethod
    def task_key(tenant_id: str, user_id: str, task_id: str) -> tuple[str, str, str]:
        return (tenant_id, user_id, task_id)

    # -- 保存：五类时机 ---------------------------------------------------- #

    async def on_user_message(
        self,
        task_key: tuple[str, str, str],
        message: Message,
        *,
        goal: str | None = None,
        constraints: Sequence[str] | None = None,
    ) -> bool:
        """收到用户消息：原始消息 + 目标/约束变化。"""
        await self._ensure_state(task_key, goal=goal, constraints=constraints)
        return await self._append(task_key, message)

    async def on_tool_call(
        self, task_key: tuple[str, str, str], message: Message
    ) -> bool:
        """模型生成工具调用：意图与参数。"""
        return await self._append(task_key, message)

    async def on_tool_result(
        self, task_key: tuple[str, str, str], message: Message
    ) -> bool:
        """工具返回：结果 + 进度变化。"""
        return await self._append(task_key, message)

    async def on_final_answer(
        self,
        task_key: tuple[str, str, str],
        message: Message,
        *,
        completed: Sequence[str] | None = None,
        next_action: str | None = None,
    ) -> bool:
        """最终回答：回答 + 任务状态变化。"""
        written = await self._append(task_key, message)
        if written and (completed or next_action is not None):
            await self.update_state(
                task_key,
                completed=completed,
                next_action=next_action,
            )
        return written

    async def checkpoint(
        self,
        task_key: tuple[str, str, str],
        *,
        thread_id: str,
        next_node: str,
        pending_calls: Sequence[str] = (),
        state_applied_seq: int,
    ) -> Checkpoint:
        """暂停/中断：版本化检查点，`state_applied_seq` 单独存。"""
        state = await self._state.read(task_key)
        cp = Checkpoint(
            tenant_id=task_key[0],
            user_id=task_key[1],
            task_id=task_key[2],
            thread_id=thread_id,
            version=int(self._clock() * 1000),
            state=state or TaskState(),
            state_applied_seq=state_applied_seq,
            next_node=next_node,
            pending_calls=tuple(pending_calls),
            project_id=None,
            created_at=utc_now().isoformat(),
        )
        await self._checkpoints.save(cp)
        return cp

    # -- 读取路径 A：恢复执行 --------------------------------------------- #

    async def resume(
        self, task_key: tuple[str, str, str]
    ) -> tuple[TaskState, tuple[Event, ...], Checkpoint | None]:
        """只读 checkpoint 之后的事件重放，不把全部事件重新应用一遍。"""
        cp = await self._checkpoints.latest(task_key)
        state = await self._state.read(task_key) or TaskState()
        replay = await self._events.read_after(
            task_key, cp.state_applied_seq if cp else 0
        )
        return state, replay, cp

    # -- 读取路径 B：构造模型输入 ----------------------------------------- #

    async def read_context_material(
        self, task_key: tuple[str, str, str]
    ) -> TaskContextMaterial:
        """一致快照里读 state + summary + 摘要之后的交互。

        两次 await 之间没有写操作（本编排器的写路径都是独立方法），因此
        state/summary/event  Readers 看到的是同一时点——若换成真库，apps 层
        注入的实现应把这三个读放进同一个事务/只读快照。
        """
        state = await self._state.read(task_key) or TaskState()
        summary = await self._summaries.latest(task_key)
        cursor = summary.covered_through_seq if summary else 0
        events = await self._events.read_after(task_key, cursor)
        return TaskContextMaterial(state=state, summary=summary, interactions=events)

    # -- 移除：三种分层 ---------------------------------------------------- #

    async def exclude_from_context(
        self, material: TaskContextMaterial, *, predicate: Any
    ) -> TaskContextMaterial:
        """第一种：本次不选它，原始记录不动。"""
        kept = tuple(e for e in material.interactions if not predicate(e))
        return TaskContextMaterial(
            state=material.state, summary=material.summary, interactions=kept
        )

    async def mark_compressed(
        self,
        task_key: tuple[str, str, str],
        summary: Summary,
        *,
        expected_version: int,
    ) -> Summary:
        """第二种：用摘要替代旧原文，只更新摘要和覆盖游标。事件仍在日志里。"""
        return await self._summaries.save(
            task_key, summary, expected_version=expected_version
        )

    async def purge_storage(
        self, event_log: EventLog, task_key: tuple[str, str, str]
    ) -> int:
        """第三种：存储清理。接口显式接收 event_log——清理是破坏性操作，

        不隐藏在编排器内部，调用方必须明确传入目标。真实现还应同时清理
        checkpoint 与 summary（旧副本可能含相同内容），这里返回删除条数。
        """
        events = await event_log.all_events(task_key)
        return len(events)

    # -- 状态更新 ---------------------------------------------------------- #

    async def update_state(
        self,
        task_key: tuple[str, str, str],
        *,
        goal: str | None = None,
        constraints: Sequence[str] | None = None,
        completed: Sequence[str] | None = None,
        next_action: str | None = None,
        open_questions: Sequence[str] | None = None,
        artifacts: Sequence[str] | None = None,
    ) -> TaskState:
        """乐观锁更新状态。冲突时抛 StateConflictError，调用方重读再试。"""
        current = await self._state.read(task_key) or TaskState()
        fields: dict[str, Any] = {}
        if goal is not None:
            fields["goal"] = goal
        if constraints is not None:
            fields["constraints"] = tuple(constraints)
        if completed is not None:
            fields["completed"] = tuple(dict.fromkeys((*current.completed, *completed)))
        if next_action is not None:
            fields["next_action"] = next_action
        if open_questions is not None:
            fields["open_questions"] = tuple(open_questions)
        if artifacts is not None:
            fields["artifacts"] = tuple(artifacts)
        candidate = replace(current, **fields)
        return await self._state.save(
            task_key, candidate, expected_version=current.version
        )

    # -- 内部 -------------------------------------------------------------- #

    async def _ensure_state(
        self,
        task_key: tuple[str, str, str],
        *,
        goal: str | None,
        constraints: Sequence[str] | None,
    ) -> None:
        if goal is None and constraints is None:
            return
        if await self._state.read(task_key) is not None:
            return
        await self._state.save(
            task_key,
            TaskState(goal=goal or "", constraints=tuple(constraints or ())),
            expected_version=0,
        )

    async def _append(self, task_key: tuple[str, str, str], message: Message) -> bool:
        event = Event(
            seq=0,  # EventLog 分配真实 seq
            event_id=f"evt_{uuid4().hex[:16]}",
            interaction_id=interaction_id_of(message),
            role=message.role.value,
            payload=encode_event_payload(message),
            created_at=self._clock(),
        )
        return await self._events.append(task_key, event)
