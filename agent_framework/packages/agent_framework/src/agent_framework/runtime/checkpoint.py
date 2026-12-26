"""Agent 事件流与断点投影（W17）。

## 一条事件流，两个消费者

W11 的 `Run` / `ResumableRunner` 是一套完整的断点机制，但从没接进执行内核；
W13 的四级 Span 树只解决"看得到"，不解决"停得下、接得上"。这里补的是两者
之间缺的那一段：**执行过程中发事件，Checkpoint 投影器消费事件落盘，SSE 也
消费同一批事件推给前端**。不再造第二套事件——两套事件必然在"审批等了多久"
这类问题上给出两个答案。

## 跳过与重跑的判据

- 已完成步（`(tool, args_digest)` 命中）：**跳过**，返回 `replayed=True` 的
  `StepRecord`。不为省钱，是为了副作用与账单都不重复。
- `RUNNING` / `WAITING_TOOL` 的步：进程死掉时结果未知，**重跑**，由 W8 幂等键兜。
- `WAITING_APPROVAL` 的步：**绝不自动执行**（W10 红线）。续跑在这里停住等人。

## 取消

取消不另建一张表：`Run.cancel()` 把状态改成 `CANCELLED` 并留下事件。投影器在
下一个 `tool_started` 上发现这个状态就抛 `RunCancelled`，于是"正在跑的一步"
跑完、后面的不再启动——不是硬杀协程（硬杀会让副作用结果未知且无从恢复）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Protocol

from ..observability import current_scope
from ..observability.recorder import checkpoint_saved
from .model import Run, RunState, is_terminal, utcnow
from .resume import interrupted_steps

__all__ = [
    "AgentEvent",
    "AgentEventSink",
    "AgentEventType",
    "CheckpointStore",
    "FanoutSink",
    "InMemoryCheckpointStore",
    "RunCancelled",
    "RunProjector",
    "build_checkpoint_store",
    "as_event_payload",
    "event_of",
    "replay_keys",
    "step_key",
]


class AgentEventType(StrEnum):
    """执行内核对外可见的事件种类。

    刻意不复用 `StreamEventType`：那是**模型层**的一次调用（text_delta /
    tool_call），这里是 **agent 层**的一次步骤（准备工具、等人审批、整轮结束）。
    混在一个枚举里，前端就得靠 `data` 猜事件层级。
    """

    RUN_STARTED = "run_started"
    THINKING = "thinking"
    TOOL_STARTED = "tool_started"
    APPROVAL_REQUIRED = "approval_required"
    STEP_REPLAYED = "step_replayed"
    TOOL_FINISHED = "tool_finished"
    RUN_FINISHED = "run_finished"


@dataclass(frozen=True, slots=True)
class AgentEvent:
    """一次 agent 层事件。`data` 只放可 JSON 化的元数据，不放正文/参数原文。"""

    type: AgentEventType
    run_id: str = ""
    step_id: str = ""
    tool: str = ""
    status: str = ""
    text: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    at: datetime = field(default_factory=utcnow)

    def as_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "run_id": self.run_id,
            "step_id": self.step_id,
            "tool": self.tool,
            "status": self.status,
            "text": self.text,
            "data": dict(self.data),
            "at": self.at.isoformat(),
        }


class AgentEventSink(Protocol):
    """事件消费者。异步签名：SSE 那一侧要往队列里放，不能阻塞事件循环。"""

    async def __call__(self, event: AgentEvent) -> None: ...


@dataclass(slots=True)
class FanoutSink:
    """一对多分发。`None` 直接过滤掉，让调用方可以无条件构造。"""

    sinks: tuple[AgentEventSink, ...]

    @classmethod
    def of(cls, *sinks: AgentEventSink | None) -> FanoutSink:
        return cls(tuple(sink for sink in sinks if sink is not None))

    async def __call__(self, event: AgentEvent) -> None:
        for sink in self.sinks:
            # 这里触发 projector.__call__
            await sink(event)


class CheckpointStore(Protocol):
    """断点存储。`JsonRunStore` 与 `InMemoryCheckpointStore` 都满足它。"""

    def save(self, run: Run) -> Any: ...

    def load(self, run_id: str) -> Run: ...

    def exists(self, run_id: str) -> bool: ...

    def cancel(self, run_id: str) -> Run: ...


@dataclass(slots=True)
class InMemoryCheckpointStore:
    """进程内断点存储。生产可换 PG/Redis，只要实现同一个协议。

    存与取都做一次 `Run.from_dict` 往返：调用方手里的 `Run` 与存储里的必须是
    两份对象，否则一处误改会静默污染另一处——这类 bug 在事件流上表现为
    "历史被改写"，而 `JsonRunStore` 的文件往返天然没有这个问题。
    """

    _runs: dict[str, Run] = field(default_factory=dict)

    def save(self, run: Run) -> None:
        self._runs[run.run_id] = Run.from_dict(run.as_dict())

    def load(self, run_id: str) -> Run:
        stored = self._runs.get(run_id)
        if stored is None:
            raise KeyError(f"未知 run_id {run_id!r}")
        return Run.from_dict(stored.as_dict())

    def exists(self, run_id: str) -> bool:
        return run_id in self._runs

    def cancel(self, run_id: str) -> Run:
        run = self.load(run_id)
        if not is_terminal(run.state):
            run.cancel(reason="api cancel")
            self.save(run)
        return run


def build_checkpoint_store(
    backend: str = "memory", *, directory: Any = None
) -> CheckpointStore:
    """按配置建断点存储（W18 / P0-4）。

    - `memory`（默认）：`InMemoryCheckpointStore`，进程重启即丢，W17 行为；
    - `file`：`resume.JsonRunStore(directory)`，一 run 一 JSON 文件，进程重启后
      凭 `run_id` 继续。它已满足 `CheckpointStore` 协议（save/load/exists/cancel），
      这里不另造实现，只做装配——避免两套存储又漂移出两套续跑判据。

    **刻意不接 W7 的 `PgCheckpointStore`**：那个类存的是记忆系统的
    `mf_checkpoints`（图状态快照），签名是 `async save(Checkpoint)`，与本协议的
    `save(Run)` 既不同型也不同语义。名字相近不是同一套东西，混用会让 agent run
    的断点写进记忆表。

    `backend` 拼错不静默退回内存（那会让"我以为落盘了"在重启后暴露）：直接抛
    `ValueError`。
    """
    if backend == "memory":
        return InMemoryCheckpointStore()
    if backend == "file":
        # 局部导入：resume.py 依赖 model，不与本模块形成顶层循环。
        from pathlib import Path

        from .resume import JsonRunStore

        if directory is None:
            raise ValueError("backend='file' 必须提供 directory")
        return JsonRunStore(root=Path(directory))
    raise ValueError(f"未知 checkpoint backend {backend!r}（可选 memory / file）")


class RunCancelled(RuntimeError):
    """投影器观察到 `Run` 已被取消，后续步骤不再启动。"""


# W11 的 `derive_state()` 只看**已有**步骤。步骤是边跑边加的，于是"第一个工具
# 成功"那一瞬间 run 会被推导成 COMPLETED，第二个工具再启动就是终态复活——
# 非法迁移。加一条常驻的"整轮执行"步当锚：它在 RUN_FINISHED 之前一直 RUNNING，
# 于是 run 的状态跟着整轮走，而不是跟着当前已发现的步数走。
_RUN_STEP_ID = "__agent_run__"


def replay_keys(run: Run) -> frozenset[str]:
    """已完成步的 `(tool, args_digest)` 集合——续跑时据此跳过。

    只用**已成功**的步：失败的步即使有 attempt 也不能跳过，否则一次失败会被
    永久固化成"已完成"，任务再也前进不了。
    """

    keys: set[str] = set()
    for step in run.steps:
        if step.step_id == _RUN_STEP_ID or step.state is not RunState.COMPLETED:
            continue
        attempt = step.last_attempt()
        digest = attempt.args_digest if attempt is not None else None
        keys.add(f"{step.tool or ''}:{digest or ''}")
    return frozenset(keys)


def step_key(tool: str, args_digest: str) -> str:
    """与 `replay_keys` 同一口径。`StepRunner` 用它判断"这步做过了没"。"""

    return f"{tool}:{args_digest}"


@dataclass(slots=True)
class RunProjector:
    """
        把 `AgentEvent` 投影进 `Run` 的事件流，并逐步落盘。
        执行流程如下：
            ① 构造投影器
               projector, skip = RunProjector.start(self.checkpoint, resolved_run_id, task, resume=resume)
               └─ 返回 RunProjector 实例（类中定义了 async def __call__）

            ② 注册为事件消费者
               sink = FanoutSink.of(request_sink, projector)
               └─ FanoutSink.of 把非 None 的 sink 存进 self.sinks 元组
                  → sinks = (request_sink, projector)

            ③ 运行时发射事件
               await self._emit(sink, AgentEvent(type=RUN_STARTED, ...))
               └─ _emit 最终执行 await sink(event)

            ④ FanoutSink 扇出
               FanoutSink.__call__(self, event):
                   for s in self.sinks:
                       await s(event)
               └─ 遍历到 projector 时执行 await projector(event)

            ⑤ 触发 RunProjector.__call__
               RunProjector.__call__(self, event)

    """

    run: Run
    store: CheckpointStore
    resumed: bool = False
    _action_steps: dict[str, str] = field(default_factory=dict, repr=False)
    _started: dict[str, datetime] = field(default_factory=dict, repr=False)



    @classmethod
    def start(
        cls,
        store: CheckpointStore,
        run_id: str,
        task: str,
        *,
        resume: bool = False,
    ) -> tuple[RunProjector, frozenset[str]]:
        """新建或续跑，返回 `(投影器, 跳过键集合)`。"""

        if resume and store.exists(run_id):
            run = store.load(run_id)
            skip = replay_keys(run)
            for step in interrupted_steps(run):
                if step.step_id == _RUN_STEP_ID:
                    continue  # 整轮锚点不是一次工具调用，重开即可
                if step.state is RunState.RUNNING:
                    # RUNNING → TOOL_FAILED 不是一条合法边：先回到 waiting_tool
                    # （"外部调用结果未知"），再落可重试态。
                    run.mark_step(
                        step.step_id, RunState.WAITING_TOOL, reason="结果未知，准备重跑"
                    )
                run.mark_step(
                    step.step_id,
                    RunState.TOOL_FAILED,
                    reason="进程重启：上次调用结果未知，需重跑（幂等键兜副作用）",
                )
            if run.find_step(_RUN_STEP_ID) is None and not is_terminal(run.state):
                run.add_step(_RUN_STEP_ID, goal="agent 整轮执行")
                run.mark_step(_RUN_STEP_ID, RunState.RUNNING, reason="resumed")
            run.note("resumed", data={"skipped": sorted(skip)})
            store.save(run)
            return cls(run=run, store=store, resumed=True), skip

        run = Run(run_id=run_id, goal=task)
        run.start()
        run.add_step(_RUN_STEP_ID, goal="agent 整轮执行")
        run.mark_step(_RUN_STEP_ID, RunState.RUNNING, reason="run active")
        run.note("run_created", data={"goal": task})
        store.save(run)
        return cls(run=run, store=store), frozenset()

    async def __call__(self, event: AgentEvent) -> None:
        # 每步都从 store 回读一次：取消可能来自另一个请求（HTTP cancel 端点），
        # 只看自己手里的 Run 会永远看不见，任务照样把后面的步骤跑完。
        try:
            latest = self.store.load(self.run.run_id)
        except KeyError:
            latest = None
        if latest is not None:
            self.run = latest
        if self.run.state is RunState.CANCELLED and event.type in {
            AgentEventType.TOOL_STARTED,
            AgentEventType.THINKING,
        }:
            raise RunCancelled(f"run {self.run.run_id} 已取消，后续步骤不再启动")

        if event.type is AgentEventType.TOOL_STARTED:
            self._on_tool_started(event)
        elif event.type is AgentEventType.APPROVAL_REQUIRED:
            self._on_approval(event)
        elif event.type is AgentEventType.TOOL_FINISHED:
            self._on_tool_finished(event)
        elif event.type is AgentEventType.RUN_FINISHED:
            self._on_run_finished(event)
        elif event.type is not AgentEventType.THINKING:
            # run_started / step_replayed 只是可见性事件，不改变状态；
            # 但仍落一条 note，让 GET 的时间线能看到前端当时看到了什么。
            self.run.note(event.type.value, step_id=event.step_id or None, data=event.data)

        self.store.save(self.run)
        scope = current_scope()
        linked = self._action_steps.get(scope.action_id, "") if scope else ""
        attempt = self.run.step(linked).last_attempt() if (
            linked and event.type is AgentEventType.TOOL_FINISHED
        ) else None
        checkpoint_saved(self.run.state.value, self.run.events[-1].seq if self.run.events else 0,
                         linked, attempt.n if attempt else None)

    # -- 内部 ------------------------------------------------------------- #

    def _ensure_step(self, event: AgentEvent) -> str:
        # ReAct 没有计划 step id，同一个工具会被调多次。只用工具名当 id 会让
        # 第二次调用撞上一个 COMPLETED 的步（非法迁移）——把参数指纹拼进去，
        # 既与 `replay_keys` 同一口径，也让"同工具不同参数"在时间线上分成两步。
        scope = current_scope()
        action = scope.action_id if scope else ""
        if action and action in self._action_steps:
            return self._action_steps[action]
        step_id = event.step_id
        if not step_id:
            digest = str(event.data.get("args_digest") or "")
            step_id = (
                f"{event.tool}:{digest}"
                if event.tool and digest
                else (event.tool or f"step-{len(self.run.steps) + 1}")
            )
        if action:
            # Repeated decisions may target a terminal step. Keep its history intact.
            previous = self.run.find_step(step_id)
            if previous is not None and is_terminal(previous.state):
                step_id = f"{step_id}#{len(self.run.steps) + 1}"
            self._action_steps[action] = step_id
        if self.run.find_step(step_id) is None:
            self.run.add_step(
                step_id,
                goal=event.text or event.tool or step_id,
                tool=event.tool or None,
            )
        return step_id

    def _on_tool_started(self, event: AgentEvent) -> None:
        # 续跑时上次的 TOOL_FAILED 还留在事件流里。新一步启动意味着整轮重新
        # 活跃，先把 run 拉回 RUNNING，否则后续 waiting_tool 会被旧状态卡住。
        if self.run.state is RunState.TOOL_FAILED:
            self.run.advance(RunState.RUNNING, reason="resume continues")
        step_id = self._ensure_step(event)
        step = self.run.step(step_id)
        if step.state is RunState.CREATED:
            self.run.mark_step(step_id, RunState.RUNNING, reason="start")
        elif step.state is RunState.TOOL_FAILED:
            self.run.mark_step(step_id, RunState.RUNNING, reason="resume retry")
        self._started[step_id] = event.at
        if event.tool:
            # 续跑残留的 TOOL_FAILED 优先级低于 WAITING_TOOL：不先把 run 拉回
            # RUNNING，就会撞上 TOOL_FAILED → WAITING_TOOL 这条不存在的边。
            if self.run.state is RunState.TOOL_FAILED:
                self.run.advance(RunState.RUNNING, reason="resume continues")
            self.run.mark_step(step_id, RunState.WAITING_TOOL, reason=event.tool)

    def _on_approval(self, event: AgentEvent) -> None:
        step_id = self._ensure_step(event)
        step = self.run.step(step_id)
        if step.state is RunState.CREATED:
            self.run.mark_step(step_id, RunState.RUNNING, reason="start")
        if step.state is RunState.RUNNING:
            self.run.mark_step(step_id, RunState.WAITING_APPROVAL, reason="等待人工审批")
        self.run.note(
            "approval_requested",
            step_id=step_id,
            data={"tool": event.tool, **event.data},
        )

    def _on_tool_finished(self, event: AgentEvent) -> None:
        step_id = self._ensure_step(event)
        step = self.run.step(step_id)
        if step.state is RunState.WAITING_TOOL:
            self.run.mark_step(step_id, RunState.RUNNING, reason="tool returned")
        if step.state not in {RunState.RUNNING, RunState.TOOL_FAILED}:
            return

        started = self._started.pop(step_id, event.at)
        latency = max(0.0, (event.at - started).total_seconds() * 1000)
        ok = event.status == "ok"
        self.run.record_attempt(
            step_id,
            started_at=started,
            finished_at=event.at,
            args_digest=str(event.data.get("args_digest") or "") or None,
            error_code=None if ok else str(event.status),
            latency_ms=latency,
            detail=event.text,
        )
        self.run.mark_step(
            step_id,
            RunState.COMPLETED if ok else RunState.FAILED,
            error_code=None if ok else event.status,
            reason=event.text,
        )

    def _on_run_finished(self, event: AgentEvent) -> None:
        if event.text:
            self.run.note("answer", data={"text": event.text})
        status = event.status
        anchor = self.run.find_step(_RUN_STEP_ID)
        if anchor is not None and anchor.state is RunState.RUNNING:
            self.run.mark_step(
                _RUN_STEP_ID,
                RunState.COMPLETED if status == "completed" else RunState.FAILED,
                reason=event.status,
            )
        if status == "completed" and self.run.state is not RunState.COMPLETED:
            self._advance(RunState.COMPLETED, event)
        elif status == "failed" and not is_terminal(self.run.state):
            self._advance(RunState.FAILED, event)
        else:
            self.run.note(
                "run_finished",
                data={"status": status, **event.data},
            )

    def _advance(self, target: RunState, event: AgentEvent) -> None:
        from .model import allowed_from_run  # 局部导入：避免与模块顶层重复

        if target in allowed_from_run(self.run.state):
            self.run.advance(target, reason=event.status)
        else:
            self.run.note(
                "run_finish_skipped",
                data={
                    "target": target.value,
                    "current": self.run.state.value,
                    "status": event.status,
                },
            )


def as_event_payload(event: AgentEvent) -> dict[str, Any]:
    """给 SSE 编码用的稳定载荷。与 `AgentEvent.as_dict()` 分开，
    因为协议层以后可能加字段而不想动内核的事件结构。"""

    payload: dict[str, Any] = {
        "type": event.type.value,
        "run_id": event.run_id,
        "status": event.status,
        "text": event.text,
        "data": dict(event.data),
    }
    for key in ("step_id", "tool"):
        value: Any = getattr(event, key)
        if value:
            payload[key] = value
    return payload


def event_of(mapping: Mapping[str, Any]) -> AgentEvent:
    """`as_event_payload` 的逆操作，给测试与回放用。"""

    return AgentEvent(
        type=AgentEventType(str(mapping["type"])),
        run_id=str(mapping.get("run_id") or ""),
        step_id=str(mapping.get("step_id") or ""),
        tool=str(mapping.get("tool") or ""),
        status=str(mapping.get("status") or ""),
        text=str(mapping.get("text") or ""),
        data=dict(mapping.get("data") or {}),
    )
