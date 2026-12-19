"""Task-local correlation. No runtime, planner or exporter imports."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ..semantics import A_ACTION_ID, A_EXECUTION_ID, A_NODE_ID, A_RUN_KEY


@dataclass(frozen=True, slots=True)
class Scope:
    run_key: str
    execution_id: str
    node_id: str = ""
    action_id: str = ""

    def attributes(self) -> dict[str, str]:
        attrs = {A_RUN_KEY: self.run_key, A_EXECUTION_ID: self.execution_id}
        if self.node_id:
            attrs[A_NODE_ID] = self.node_id
        if self.action_id:
            attrs[A_ACTION_ID] = self.action_id
        return attrs


_scope: ContextVar[Scope | None] = ContextVar("agent_scope", default=None)


def current_scope() -> Scope | None:
    return _scope.get()


@contextmanager
def bind_scope(value: Scope | None) -> Iterator[None]:
    token = _scope.set(value)
    try:
        yield
    finally:
        _scope.reset(token)
