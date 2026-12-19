"""Non-vetoing lifecycle callbacks (ADR-W18-01)."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from ..observability.recorder import active
from ..observability.semantics import EVENT_HOOK_ERROR
from ..observability.tracing import add_event


class HookPoint(StrEnum):
    ON_RUN_START = "on_run_start"
    BEFORE_MODEL = "before_model"
    AFTER_MODEL = "after_model"
    BEFORE_TOOL = "before_tool"
    AFTER_TOOL = "after_tool"
    ON_ERROR = "on_error"
    ON_RUN_END = "on_run_end"


HOOK_POINTS = tuple(HookPoint)


@dataclass(frozen=True, slots=True)
class HookContext:
    point: HookPoint
    run_id: str = ""
    task: str = ""
    subject: str = ""
    step_id: str = ""
    tool: str = ""
    decision: Any = None
    record: Any = None
    error: Exception | None = None
    data: Mapping[str, Any] = field(default_factory=dict)


Hook = Callable[[HookContext], Awaitable[None]]


def make_hook_context(point: HookPoint, **kwargs: Any) -> HookContext:
    recording = active()
    if recording is not None:
        kwargs.setdefault("run_id", recording.run_id)
    return HookContext(point, **kwargs)


@dataclass(slots=True)
class HookReport:
    failures: list[tuple[str, str, str]] = field(default_factory=list)


class HookRegistry:
    def __init__(self) -> None:
        self._handlers: dict[HookPoint, list[Hook]] = {}

    def register(self, point: HookPoint | str, hook: Hook) -> None:
        self._handlers.setdefault(HookPoint(point), []).append(hook)

    async def emit(self, ctx: HookContext, *, report: HookReport | None = None) -> None:
        for hook in tuple(self._handlers.get(ctx.point, [])):
            try:
                # Frozen dataclasses can still contain mutable tool arguments.
                await hook(deepcopy(ctx))
            except Exception as exc:
                name = getattr(hook, "__name__", type(hook).__name__)
                code = type(exc).__name__
                if report is not None:
                    report.failures.append((ctx.point.value, name, code))
                add_event(EVENT_HOOK_ERROR, point=ctx.point.value, hook=name, error=code)
                logging.getLogger(__name__).warning(
                    "hook %s failed at %s: %s", name, ctx.point, code
                )
