"""Immutable P0 projections. No prompts, tool arguments, answers or exception text."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class Node:
    node_id: str
    position: int
    phase: str
    started_at: datetime
    plan_step_id: str = ""
    plan_revision: int = 0
    turn: int | None = None
    batch_id: str = ""
    span_id: str = ""
    ended_at: datetime | None = None
    decision: str = ""
    plan_digest: str = ""
    error_code: str = ""


@dataclass(frozen=True, slots=True)
class Action:
    action_id: str
    node_id: str
    tool: str
    status: str = "selected"
    span_id: str = ""
    code: str = ""
    started_at: datetime | None = None
    ended_at: datetime | None = None
    checkpoint_step_id: str = ""
    checkpoint_attempt: int | None = None
    args_tag: str = ""
    observation_tag: str = ""
    representation: str = ""
    executor_called: bool = False
    replayed: bool = False


@dataclass(frozen=True, slots=True)
class Observation:
    seq: int
    kind: str
    at: datetime
    node_id: str = ""
    action_id: str = ""
    status: str = ""
    event_id: str = field(default_factory=lambda: uuid4().hex)
    version: int = 1


@dataclass(frozen=True, slots=True)
class Trajectory:
    nodes: tuple[Node, ...]
    actions: tuple[Action, ...]
    events: tuple[Observation, ...]


@dataclass(frozen=True, slots=True)
class Execution:
    run_id: str
    run_key: str
    execution_id: str
    ordinal: int
    mode: str
    request_id: str
    trace_id: str
    span_id: str
    planner: str
    session_ref: str | None
    started_at: datetime
    ended_at: datetime
    disposition: str
    result_status: str | None
    stop_reason: str | None
    error_code: str | None
    checkpoint_state: str | None
    checkpoint_seq: int | None
    coverage: str
    trajectory: Trajectory


class Recorder(Protocol):
    """Both methods must be local and non-blocking. Never perform network I/O here."""

    def reserve(self, run_key: str) -> int: ...
    def record(self, execution: Execution) -> None: ...
