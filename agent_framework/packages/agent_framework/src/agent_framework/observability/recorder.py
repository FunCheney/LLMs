"""Per-invocation projection. Insertion order follows decisions, event order follows I/O."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from ..guardrails.hitl import ApprovalRequired
from .context import checkpoint_id_var, current_request_id, current_tenant_id
from .contracts import Execution, Recorder
from .events import Observation
from .metrics import (
    DURATION_BUCKETS,
    M_LLM_COST,
    M_LLM_DURATION,
    M_LLM_INPUT_TOKENS,
    M_LLM_OUTPUT_TOKENS,
    M_LLM_REQUESTS,
    M_LLM_UNKNOWN_COST,
    TOKEN_BUCKETS,
    default_registry,
)
from .scope import Scope, bind_scope, current_scope
from .semantics import (
    A_CHECKPOINT_ID,
    A_DECISION_COUNT,
    A_DECISION_SPAN_ID,
    A_DISPOSITION,
    A_EXECUTION_ID,
    A_EXECUTOR_CALLS,
    A_FINISH_REASON,
    A_KNOWN_COST_MICROS,
    A_MODEL_ATTEMPTS,
    A_MODEL_CALLS,
    A_RECORDING_FAILED,
    A_RESULT_STATUS,
    A_STOP_REASON,
    A_TOOL_SELECTED,
    A_UNKNOWN_COST_ATTEMPTS,
    AGENT_ACTION,
    AGENT_RUN,
    TOOL_STATUS,
    SpanKind,
)
from .snapshots import ContextSnapshot, ManifestPart, SnapshotManifest
from .store import NoopRecorder
from .tracing import Span, current_span, span
from .trajectory import Action, ModelAttempt, ModelCall, Node, Trajectory

_LOG = logging.getLogger(__name__)
_KEY = secrets.token_bytes(32)
_active: ContextVar[Recording | None] = ContextVar("recording", default=None)
# 快照元数据开关。关掉时不构造清单，也不影响发往模型的字节。
_snapshots: ContextVar[bool] = ContextVar("snapshot_metadata", default=True)


def active() -> Recording | None:
    return _active.get()


def now() -> datetime:
    return datetime.now(UTC)


class Recording:
    """Only shared within one execution. Mutations never yield to sibling tasks."""

    def __init__(self, sink: Recorder, run_id: str, subject: str, session_id: str | None) -> None:
        # 关联键：tenant + subject + run_id 做 HMAC，不落明文主体；execution_id 每次执行重发。
        # 两者随 Scope 绑进 ContextVar，供 Span 属性与 Observation 关联。
        key = json.dumps([current_tenant_id(), subject, run_id]).encode()
        # 运行关联键 + 执行 id
        self.scope = Scope(hmac.digest(_KEY, key, "sha256").hex(), uuid4().hex)
        # 落盘端：只提供 reserve/record 两个本地非阻塞方法；NoopRecorder 时整条采集短路。
        self.sink = sink
        # 逻辑运行 id：调用方传入或运行时生成，续跑的各段共享同一个值。
        self.run_id = run_id
        # 本次执行是首次还是续跑；初始为 new，runtime 起 projector 后据实改写。
        self.mode = "new"
        # session 的 HMAC 引用，不落原始 session_id；没有会话时为 None。
        self.session_ref = (
            hmac.digest(
                _KEY,
                json.dumps([current_tenant_id(), subject, "session", session_id]).encode(),
                "sha256",
            ).hex()
            if session_id
            else None
        )
        # 执行开始时刻（UTC），关闭时与 ended_at 配对写进 Execution。
        self.started_at = now()
        # 规划器类名，构造出 planner 后由 runtime 回填。
        self.planner = ""
        # TaskResult.status：程序有没有正常执行完；由 runtime 在 planner 返回后回填。
        self.status: str | None = None
        # TaskResult.stop_reason：Agent 为什么停止，如 max_tokens / cancelled。
        self.reason: str | None = None
        # 最近一次 checkpoint 保存的 run 状态与事件序号，用于把本段执行接到检查点。
        self.checkpoint_state: str | None = None
        self.checkpoint_seq: int | None = None
        # 决策节点，按 node_id 索引；插入顺序即决策顺序。
        self.nodes: dict[str, Node] = {}
        # 工具动作，按 action_id 索引，生命周期 selected → running → 终态。
        self.actions: dict[str, Action] = {}
        # 逻辑模型请求，按 call_id 索引；重试与降级都归在同一 call 下。
        self.calls: dict[str, ModelCall] = {}
        # 真实上游尝试，按发生顺序追加；成本与用量只从这里汇总。
        self.attempts: list[ModelAttempt] = []
        # 输入清单快照，按 snapshot_id 索引；一次 call 至多一份。
        self.snapshots: dict[str, ContextSnapshot] = {}
        # call_id → 已分配的 attempt 数。整条候选链连续编号，换 alias 不归零。
        self._attempt_seq: dict[str, int] = {}
        # 执行内不可变事实，按发生顺序编号；不参与 Trace 采样，NoopRecorder 时不产生。
        self.events: list[Observation] = []
        # 观测采集完整性：complete / partial；序号分配失败或决策覆盖缺失时降级。
        self.coverage = "complete"
        try:
            # 同一 run_key 下的第几段执行；续跑靠它分段，分配失败降级为 0 并标 partial。
            self.ordinal = sink.reserve(self.scope.run_key)
        except Exception:
            self.ordinal = 0
            self.coverage = "partial"
            _LOG.warning("execution ordinal unavailable")
        self.event("execution.started", self.scope)

    def event(self, kind: str, scope: Scope, status: str = "") -> None:
        if not isinstance(self.sink, NoopRecorder):
            self.events.append(
                Observation(
                    len(self.events) + 1, kind, now(), scope.node_id, scope.action_id, status
                )
            )

    def select(self, node: Scope, tool: str) -> Scope:
        scope = replace(node, action_id=uuid4().hex)
        self.actions[scope.action_id] = Action(scope.action_id, scope.node_id, tool)
        self.event("action.selected", scope)
        return scope

    def tag(self, kind: str, value: str) -> str:
        if isinstance(self.sink, NoopRecorder):
            return ""
        data = json.dumps([self.scope.run_key, kind, value]).encode()
        return hmac.digest(_KEY, data, "sha256").hex()

    def start_call(
        self,
        *,
        purpose: str,
        requested_model: str = "",
        stream: bool = False,
        node_id: str = "",
    ) -> str:
        """开一次逻辑模型请求。返回 call_id；无 Recording 时返回空串，调用方照常执行。

        `purpose` 让 Runtime 内部的辅助调用可与决策调用区分——否则辅助请求会被
        算成一次决策，"决策数"就不可信了。
        """

        if isinstance(self.sink, NoopRecorder):
            return ""
        call_id = uuid4().hex
        self.calls[call_id] = ModelCall(
            call_id=call_id,
            purpose=purpose,
            status="running",
            node_id=node_id,
            requested_model=requested_model,
            stream=stream,
        )
        self.event("call.started", replace(self.scope, node_id=node_id), purpose)
        default_registry().counter(M_LLM_REQUESTS, model=requested_model or "unknown")
        return call_id

    def end_call(self, call_id: str, status: str, *, cache_hit: bool = False) -> None:
        call = self.calls.get(call_id)
        if call is None:
            return
        self.calls[call_id] = replace(call, status=status, cache_hit=cache_hit)
        self.event("call.ended", replace(self.scope, node_id=call.node_id), status)

    def capture_snapshot(
        self,
        call_id: str,
        *,
        input_tag: str,
        provenance: str,
        parts: tuple[ManifestPart, ...],
        prompt_ref: str = "",
        tools_tag: str = "",
        estimated_tokens: int | None = None,
        exclusions: tuple[str, ...] | None = None,
        truncated: bool | None = None,
        compressed: bool | None = None,
    ) -> str:
        """冻结一次逻辑请求的输入清单。同一 call 至多一份；内容相同也不复用 id。

        快照声明的是 **Gateway 收到的规范化输入**，不声称复原厂商内部模板。
        重试与换模型复用同一份快照——它们的输入本来就是同一份。
        """

        if isinstance(self.sink, NoopRecorder) or not call_id or not _snapshots.get():
            return ""
        snapshot_id = uuid4().hex
        self.snapshots[snapshot_id] = ContextSnapshot(
            snapshot_id=snapshot_id,
            call_id=call_id,
            captured_at=now(),
            input_tag=input_tag,
            provenance=provenance,
            manifest=SnapshotManifest(
                parts=parts,
                exclusions=exclusions,
                truncated=truncated,
                compressed=compressed,
            ),
            prompt_ref=prompt_ref,
            tools_tag=tools_tag,
            estimated_tokens=estimated_tokens,
        )
        call = self.calls.get(call_id)
        if call is not None:
            self.calls[call_id] = replace(call, snapshot_id=snapshot_id)
        self.event("snapshot.captured", replace(self.scope, node_id=call.node_id if call else ""),
                   provenance)
        return snapshot_id

    def record_attempt(
        self,
        call_id: str,
        *,
        provider: str,
        model: str,
        status: str,
        span_id: str = "",
        error_code: str = "",
        latency_ms: float | None = None,
        usage_source: str = "unknown",
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: float | None = None,
    ) -> None:
        """记一次真实上游调用。拿不到 usage 时 cost 留 None，由汇总计入 unknown。"""

        if isinstance(self.sink, NoopRecorder) or not call_id:
            return
        attempt_no = self._attempt_seq.get(call_id, 0) + 1
        self._attempt_seq[call_id] = attempt_no
        self.attempts.append(
            ModelAttempt(
                call_id=call_id,
                attempt_no=attempt_no,
                provider=provider,
                model=model,
                status=status,
                usage_source=usage_source,
                span_id=span_id,
                error_code=error_code,
                latency_ms=round(latency_ms, 3) if latency_ms is not None else None,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd_micros=(
                    round(cost_usd * 1_000_000) if cost_usd is not None else None
                ),
            )
        )
        self.event("attempt.ended", replace(self.scope, node_id=self._node_of(call_id)),
                   status)
        # 指标与轨迹同源：这里拿到的就是去重后那一次真实尝试，不从 Span 反推。
        registry = default_registry()
        if latency_ms is not None:
            registry.observe(
                M_LLM_DURATION,
                latency_ms / 1000,
                buckets=DURATION_BUCKETS,
                model=model,
                provider=provider,
            )
        if input_tokens is not None:
            registry.observe(
                M_LLM_INPUT_TOKENS, float(input_tokens), buckets=TOKEN_BUCKETS, model=model
            )
        if output_tokens is not None:
            registry.observe(
                M_LLM_OUTPUT_TOKENS, float(output_tokens), buckets=TOKEN_BUCKETS, model=model
            )
        if cost_usd is None:
            # 未知成本单独计数，绝不并进已知总额。
            registry.counter(M_LLM_UNKNOWN_COST, model=model, provider=provider)
        else:
            registry.counter(M_LLM_COST, cost_usd, model=model, provider=provider)

    def _node_of(self, call_id: str) -> str:
        call = self.calls.get(call_id)
        return call.node_id if call else ""

    def finish_action(
        self,
        scope: Scope,
        status: str,
        code: str = "",
        replayed: bool = False,
        observation: str = "",
    ) -> None:
        """
            做什么：一次性把 Action 的 ended_at / status / code / replayed /
                observation_tag / representation 补齐，再追加一条不可变的
                action.ended Observation 事件（status 作为事件负载）。
            终态保证：异常路径也会调它——action_span 的 except 分支
                （ApprovalRequired→waiting_approval、CancelledError→interrupted、
                其他→error），以及 Recording.close() 给所有未结束动作补
                interrupted/skipped。所以每个动作都有且只有一个终态，不会悬空。
                注意这里的 status 是工具动作结果
                （ok/error/waiting_approval/replayed…），与 Execution 的 status
                （completed/aborted/failed）不是一个维度
        """
        action = self.actions[scope.action_id]
        self.actions[scope.action_id] = replace(
            action,
            ended_at=now(),
            status=status,
            code=code,
            replayed=replayed,
            observation_tag=self.tag("observation", observation) if observation else "",
            representation=(
                "placeholder"
                if replayed and not action.executor_called
                else "summary"
                if observation
                else ""
            ),
        )
        self.event("action.ended", scope, status)

    def close(self, root: Span, disposition: str, error: str | None) -> None:
        self._diagnose(root)
        for action in self.actions.values():
            if action.ended_at is None:
                self.finish_action(
                    replace(self.scope, node_id=action.node_id, action_id=action.action_id),
                    "interrupted" if action.started_at else "skipped",
                )
        if self.planner and not self.nodes and self.status is not None:
            self.coverage = "partial"
        self.event("execution.ended", self.scope, disposition)
        root.attributes[A_DISPOSITION] = disposition
        root.attributes[A_DECISION_COUNT] = len(self.nodes)
        root.attributes[A_TOOL_SELECTED] = len(self.actions)
        root.attributes[A_EXECUTOR_CALLS] = sum(a.executor_called for a in self.actions.values())
        # 模型调用与真实尝试分开：重试/降级会让两者不等，分开才数得出重试次数。
        root.attributes[A_MODEL_CALLS] = len(self.calls)
        root.attributes[A_MODEL_ATTEMPTS] = len(self.attempts)
        # 成本只汇总去重后的尝试。未知成本单独计数，绝不当作 0 混进已知总额。
        root.attributes[A_KNOWN_COST_MICROS] = sum(
            a.cost_usd_micros or 0 for a in self.attempts
        )
        root.attributes[A_UNKNOWN_COST_ATTEMPTS] = sum(
            1 for a in self.attempts if a.cost_usd_micros is None
        )
        if self.status is not None:
            root.attributes[A_RESULT_STATUS] = self.status
            root.attributes[A_STOP_REASON] = self.reason
        if disposition != "returned":
            root.attributes[A_FINISH_REASON] = (
                "error" if disposition == "exception" else "interrupted"
            )
        if isinstance(self.sink, NoopRecorder):
            return
        execution = Execution(
            run_id=self.run_id,
            run_key=self.scope.run_key,
            execution_id=self.scope.execution_id,
            ordinal=self.ordinal,
            mode=self.mode,
            request_id=current_request_id(),
            trace_id=root.trace_id,
            span_id=root.span_id,
            planner=self.planner,
            session_ref=self.session_ref,
            started_at=self.started_at,
            ended_at=now(),
            disposition=disposition,
            result_status=self.status,
            stop_reason=self.reason,
            error_code=error,
            checkpoint_state=self.checkpoint_state,
            checkpoint_seq=self.checkpoint_seq,
            coverage=self.coverage,
            trajectory=Trajectory(
                tuple(self.nodes.values()),
                tuple(self.actions.values()),
                tuple(self.events),
                tuple(self.calls.values()),
                tuple(self.attempts),
                tuple(self.snapshots.values()),
            ),
        )
        try:
            self.sink.record(execution)
        except Exception:
            root.attributes[A_RECORDING_FAILED] = True
            _LOG.warning("execution recording failed id=%s", self.scope.execution_id)

    def _diagnose(self, root: Span) -> None:
        """跑检测器并把 Finding 写进根 Span 属性。

        **只发现、记录、给证据，不阻断任何东西**。处置权在运行时策略层
        （`planner/controls.py`、`multi_agent/handoff.py`）——两个层次独立演进。

        检测器抛错只记日志：诊断失败最多少一条提示，绝不能影响主链路。
        """

        if isinstance(self.sink, NoopRecorder) or not self.actions:
            return
        try:
            from .detectors import build_detectors, run_detectors

            findings = run_detectors(
                build_detectors(),
                list(self.actions.values()),
                usage=None,
                snapshots=tuple(self.snapshots.values()),
            )
        except Exception:  # noqa: BLE001 - 诊断失败绝不影响主流程
            _LOG.warning("detectors failed id=%s", self.scope.execution_id, exc_info=True)
            return

        for finding in findings:
            root.attributes.update(finding.attributes)
            root.add_event(
                f"agent.{finding.detector}_detected",
                code=finding.code,
                severity=finding.severity,
                count=finding.count,
            )


@asynccontextmanager
async def execution_scope(recording: Recording) -> AsyncIterator[None]:
    """
    这是一个异步生成器（用 yield），通过 @asynccontextmanager 装饰后，
    成为异步上下文管理器。yield 前的代码是进入逻辑，yield 后的代码是退出逻辑。
    """
    _LOG.debug("execution scope recording=%s", recording.run_id)
    # 取当前追踪上下文中的 span
    parent = current_span()
    # reuse 为真当且仅当：存在父 span、父 span 名字是 AGENT_RUN、
    # 且父 span 上还没有 A_EXECUTION_ID 属性。
    reuse = (
        parent is not None and parent.name == AGENT_RUN and A_EXECUTION_ID not in parent.attributes
    )
    # 同步上下文管理器，把 recording.scope 绑定到当前执行上下文
    with bind_scope(recording.scope):
        # reuse 为真 → nullcontext(parent)，直接用父 span 作为 root，不再新建。
        # 否则 → 新建一个名为 AGENT_RUN、类型为 SpanKind.AGENT 的 span，作为 root
        async with nullcontext(parent) if reuse else span(AGENT_RUN, kind=SpanKind.AGENT) as root:
            assert root is not None
            # 把 recording.scope 的属性写进 root span 的 attributes，供追踪系统记录。
            root.attributes.update(recording.scope.attributes())
            # _active 是一个 ContextVar，把当前 recording 设为活跃录制对象，token 用于稍后恢复。
            token = _active.set(recording)
            # checkpoint_id_var 设空串，表示进入作用域时重置断点 ID。
            checkpoint = checkpoint_id_var.set("")
            # disposition 默认 "returned"，error 默认 None，是退出时记录结果用的。
            disposition = "returned"
            error = None
            try:
                # yield 处把控制权交回给 async with 块内的代码
                # （即上面 await self._execute(...) 那段）。
                # 当块内正常结束后，回到这里判断
                yield
                if recording.reason == "cancelled":
                    disposition = "cancelled"
                elif recording.status == "pending":
                    disposition = "waiting_approval"
            except BaseException as exc:
                error = type(exc).__name__
                if isinstance(exc, ApprovalRequired):
                    disposition = "waiting_approval"
                elif isinstance(exc, asyncio.CancelledError):
                    disposition = "interrupted"
                else:
                    disposition = "exception"
                raise
            finally:
                # 恢复 checkpoint_id_var 到进入前的值
                checkpoint_id_var.reset(checkpoint)
                # 恢复 _active 到进入前的值（避免污染外层上下文）
                _active.reset(token)
                # 调用 recording.close(root, disposition, error)，把 span、最终 disposition
                # 和错误信息交给 recording 收尾（可能是结束 span、写日志、落盘等）
                recording.close(root, disposition, error)


class DecisionNode:
    def __init__(
        self,
        phase: str,
        *,
        step: str = "",
        revision: int = 0,
        turn: int | None = None,
        batch: str = "",
    ) -> None:
        self.recording = active()
        self.scope: Scope | None = None
        self.action: Scope | None = None
        if self.recording is not None:
            r = self.recording
            self.scope = replace(r.scope, node_id=uuid4().hex)
            node = Node(
                self.scope.node_id, len(r.nodes) + 1, phase, now(), step, revision, turn, batch
            )
            r.nodes[node.node_id] = node
            r.event("node.started", self.scope)

    def finish(self, decision: str, *, tool: str = "", digest: str = "", error: str = "") -> None:
        r, scope = self.recording, self.scope
        if r is None or scope is None:
            return
        node = r.nodes[scope.node_id]
        if node.ended_at is not None:
            return
        op = current_span()
        r.nodes[scope.node_id] = replace(
            node,
            decision=decision,
            ended_at=now(),
            span_id=op.span_id if op else "",
            plan_digest=digest,
            error_code=error,
        )
        r.event("node.failed" if error else "node.decided", scope, error or decision)
        if tool:
            self.action = r.select(scope, tool)


@asynccontextmanager
async def decision_span(node: DecisionNode, name: str, **attrs: object) -> AsyncIterator[Span]:
    # 决策节点的 scope 绑定到上下文，和 execution_scope 里的
    # bind_scope(recording.scope) 是同一个模式。
    with bind_scope(node.scope):
        # 新建一个 span，名字是 "planner.propose_plan"，带传入的 attrs，产出 op。
        # 这与 execution_scope 里 span(AGENT_RUN, kind=SpanKind.AGENT) 是同一套原语
        async with span(name, kind=SpanKind.AGENT, attributes=attrs) as op:
            try:
                # 把 span 交给 _propose 的 async with 块使用
                # （虽然块内没直接用 op，但 span 生命周期已被管理）。
                yield op
            except BaseException as exc:
                # 把 node 标记为 "error"（记录异常类型名），并在 span 上写
                # A_FINISH_REASON = "error"，然后重新抛出。
                node.finish("error", error=type(exc).__name__)
                op.attributes[A_FINISH_REASON] = "error"
                raise


@contextmanager
def dispatch(scope: Scope | None, checkpoint: str) -> Iterator[None]:
    """Bind inside the job, not while constructing its coroutine.
        checkpoint_id_var.set(checkpoint) + bind_scope(scope)，退出时 reset 还原。
        也就是把 node_id / action_id / span_id / checkpoint_id 绑到当前执行上下文。
        ContextVar 依附于 asyncio task；多个工具并行时每个 execute_one 是独立 task。
        如果在外层构造协程列表时就绑定，所有任务会共享最后一份 scope 导致串号；
        必须进到任务内部再 with dispatch(...)，每个并行工具才拿到自己的
        action_id，同时共享同一个 Step（step_id）。scope 和 checkpoint 是在决策
        阶段随 decided.append((step, decision, node.action, current_checkpoint_id()))
        一起存下来的
    """
    token = checkpoint_id_var.set(checkpoint)
    try:
        with bind_scope(scope):
            yield
    finally:
        checkpoint_id_var.reset(token)


@asynccontextmanager
async def action_span(tool: str, step: str) -> AsyncIterator[Span | None]:
    """
        做什么：从 active() 取 Recording、current_scope() 取 Scope
                （任一为空就 yield None 直接短路，NoopRecorder 不产生任何开销）；
                在 with bind_scope(scope) 下 async with span(AGENT_ACTION,
                attributes=attrs) 开一个动作 Span，并把 r.actions[action_id]
                补上 span_id 和 started_at。
        关键设计：attrs 里有 A_DECISION_SPAN_ID 和 A_CHECKPOINT_ID，
                把决策 Span 与动作 Span 连成父子关系。
                决策与动作必须是两个 Span，合并会让决策耗时被工具耗时掩盖。
    """
    r, scope = active(), current_scope()
    if r is None or scope is None:
        yield None
        return
    if not scope.action_id:
        # A custom planner may invoke StepRunner without going through _ask_next.
        r.coverage = "partial"
        node = DecisionNode("custom", step=step)
        node.finish("tool", tool=tool)
        assert node.action is not None
        scope = node.action
    attrs = {
        A_DECISION_SPAN_ID: r.nodes[scope.node_id].span_id,
        A_CHECKPOINT_ID: checkpoint_id_var.get(),
    }
    with bind_scope(scope):
        async with span(AGENT_ACTION, attributes=attrs) as op:
            r.actions[scope.action_id] = replace(
                r.actions[scope.action_id], span_id=op.span_id, started_at=now()
            )
            try:
                yield op
            except BaseException as exc:
                if isinstance(exc, ApprovalRequired):
                    status = "waiting_approval"
                elif isinstance(exc, asyncio.CancelledError):
                    status = "interrupted"
                else:
                    status = "error"
                r.finish_action(scope, status, type(exc).__name__)
                raise
            finally:
                op.attributes[TOOL_STATUS] = r.actions[scope.action_id].status


def arguments_observed(digest: str) -> None:
    r, scope = active(), current_scope()
    if r and scope and scope.action_id:
        r.actions[scope.action_id] = replace(
            r.actions[scope.action_id], args_tag=r.tag("args", digest)
        )


@contextmanager
def snapshots_enabled(value: bool) -> Iterator[None]:
    """按执行开关快照元数据。关闭时不构造清单，也不改变发往模型的字节。"""

    token = _snapshots.set(value)
    try:
        yield
    finally:
        _snapshots.reset(token)


# 调用方（reasoner）已知的来源片段。有则用 segments 级，没有就老实降级为 messages。
_segments: ContextVar[tuple[ManifestPart, ...] | None] = ContextVar(
    "pending_segments", default=None
)


def content_tag(kind: str, value: str) -> str:
    """受控内容标签。供调用方给片段打标签，不暴露正文。"""

    recording = active()
    return recording.tag(kind, value) if recording is not None else ""


@contextmanager
def pending_segments(parts: tuple[ManifestPart, ...]) -> Iterator[None]:
    """声明本次调用的来源片段。仅影响观测，不改变发往模型的任何字节。"""

    token = _segments.set(parts)
    try:
        yield
    finally:
        _segments.reset(token)


def current_segments() -> tuple[ManifestPart, ...] | None:
    return _segments.get()


class ModelCallScope:
    """一次逻辑模型请求的采集句柄。Gateway 在熔断器**之前**创建它。

    缓存命中、熔断打开、路由失败都允许零尝试——所以 call 与 attempt 必须分开，
    否则"模型调用 1 次"和"上游请求 0 次"会被记成同一个数。
    """

    def __init__(self, *, purpose: str, requested_model: str = "", stream: bool = False) -> None:
        self.recording = active()
        self.scope = current_scope()
        self.call_id = ""
        if self.recording is not None:
            node_id = self.scope.node_id if self.scope else ""
            self.call_id = self.recording.start_call(
                purpose=purpose,
                requested_model=requested_model,
                stream=stream,
                node_id=node_id,
            )

    def snapshot(self, **kwargs: Any) -> str:
        """冻结输入清单。必须在真正发起上游请求之前调用。"""

        if self.recording is None or not self.call_id:
            return ""
        return self.recording.capture_snapshot(self.call_id, **kwargs)

    def attempt(self, **kwargs: Any) -> None:
        if self.recording is not None and self.call_id:
            self.recording.record_attempt(self.call_id, **kwargs)

    def close(self, status: str, *, cache_hit: bool = False) -> None:
        if self.recording is not None and self.call_id:
            self.recording.end_call(self.call_id, status, cache_hit=cache_hit)


def build_message_parts(
    messages: Sequence[Any], *, tag: Callable[[str, str], str] | None = None
) -> tuple[ManifestPart, ...]:
    """从最终消息构造 `messages` 级清单：角色、种类、长度标签。

    只用 Gateway 实际收到的 messages，不反推记忆/文档占比——
    从一段拼好的 user 文本猜来源是编数据，不是观测。
    """

    parts: list[ManifestPart] = []
    for index, message in enumerate(messages):
        role = str(getattr(message, "role", "") or "")
        content = getattr(message, "content", "")
        text = content if isinstance(content, str) else str(content)
        parts.append(
            ManifestPart(
                role=role,
                kind="system" if role == "system" else "message",
                tag=tag("message", f"{index}:{role}:{len(text)}") if tag else f"m{index}",
            )
        )
    return tuple(parts)


def executor_started() -> None:
    r, scope = active(), current_scope()
    if r and scope and scope.action_id:
        r.actions[scope.action_id] = replace(
            r.actions[scope.action_id], executor_called=True, status="running"
        )
        r.event("action.started", scope, "running")


def checkpoint_saved(state: str, seq: int, step_id: str = "", attempt: int | None = None) -> None:
    r, scope = active(), current_scope()
    if r and scope:
        r.checkpoint_state, r.checkpoint_seq = state, seq
        if step_id and scope.action_id:
            r.actions[scope.action_id] = replace(
                r.actions[scope.action_id], checkpoint_step_id=step_id, checkpoint_attempt=attempt
            )
            r.event("checkpoint.linked", scope)
