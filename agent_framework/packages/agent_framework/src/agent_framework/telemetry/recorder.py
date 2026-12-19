"""Per-invocation projection. Insertion order follows decisions, event order follows I/O."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from ..guardrails.hitl import ApprovalRequired
from ..observability import checkpoint_id_var, current_request_id, current_tenant_id
from ..semantics import (
    A_CHECKPOINT_ID,
    A_DECISION_COUNT,
    A_DECISION_SPAN_ID,
    A_DISPOSITION,
    A_EXECUTION_ID,
    A_EXECUTOR_CALLS,
    A_FINISH_REASON,
    A_RECORDING_FAILED,
    A_RESULT_STATUS,
    A_STOP_REASON,
    A_TOOL_SELECTED,
    AGENT_ACTION,
    AGENT_RUN,
    TOOL_STATUS,
    SpanKind,
)
from ..tracing import Span, current_span, span
from .contracts import Action, Execution, Node, Observation, Recorder, Trajectory
from .scope import Scope, bind_scope, current_scope
from .store import NoopRecorder

_LOG = logging.getLogger(__name__)
_KEY = secrets.token_bytes(32)
_active: ContextVar[Recording | None] = ContextVar("recording", default=None)


def active() -> Recording | None:
    return _active.get()


def now() -> datetime:
    return datetime.now(UTC)


class Recording:
    """Only shared within one execution. Mutations never yield to sibling tasks."""

    def __init__(self, sink: Recorder, run_id: str, subject: str, session_id: str | None) -> None:
        key = json.dumps([current_tenant_id(), subject, run_id]).encode()
        self.scope = Scope(hmac.digest(_KEY, key, "sha256").hex(), uuid4().hex)
        self.sink = sink
        self.run_id = run_id
        self.mode = "new"
        self.session_ref = (
            hmac.digest(
                _KEY,
                json.dumps([current_tenant_id(), subject, "session", session_id]).encode(),
                "sha256",
            ).hex()
            if session_id
            else None
        )
        self.started_at = now()
        self.planner = ""
        self.status: str | None = None
        self.reason: str | None = None
        self.checkpoint_state: str | None = None
        self.checkpoint_seq: int | None = None
        self.nodes: dict[str, Node] = {}
        self.actions: dict[str, Action] = {}
        self.events: list[Observation] = []
        self.coverage = "complete"
        try:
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

    def finish_action(
        self,
        scope: Scope,
        status: str,
        code: str = "",
        replayed: bool = False,
        observation: str = "",
    ) -> None:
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
                tuple(self.nodes.values()), tuple(self.actions.values()), tuple(self.events)
            ),
        )
        try:
            self.sink.record(execution)
        except Exception:
            root.attributes[A_RECORDING_FAILED] = True
            _LOG.warning("execution recording failed id=%s", self.scope.execution_id)


@asynccontextmanager
async def execution_scope(recording: Recording) -> AsyncIterator[None]:
    parent = current_span()
    reuse = (
        parent is not None and parent.name == AGENT_RUN and A_EXECUTION_ID not in parent.attributes
    )
    with bind_scope(recording.scope):
        async with nullcontext(parent) if reuse else span(AGENT_RUN, kind=SpanKind.AGENT) as root:
            assert root is not None
            root.attributes.update(recording.scope.attributes())
            token = _active.set(recording)
            checkpoint = checkpoint_id_var.set("")
            disposition = "returned"
            error = None
            try:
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
                checkpoint_id_var.reset(checkpoint)
                _active.reset(token)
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
    with bind_scope(node.scope):
        async with span(name, kind=SpanKind.AGENT, attributes=attrs) as op:
            try:
                yield op
            except BaseException as exc:
                node.finish("error", error=type(exc).__name__)
                op.attributes[A_FINISH_REASON] = "error"
                raise


@contextmanager
def dispatch(scope: Scope | None, checkpoint: str) -> Iterator[None]:
    """Bind inside the job, not while constructing its coroutine."""
    token = checkpoint_id_var.set(checkpoint)
    try:
        with bind_scope(scope):
            yield
    finally:
        checkpoint_id_var.reset(token)


@asynccontextmanager
async def action_span(tool: str, step: str) -> AsyncIterator[Span | None]:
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
