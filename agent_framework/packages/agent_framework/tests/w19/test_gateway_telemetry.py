"""阶段 3：Gateway 快照、ModelCall / ModelAttempt 与成本口径。

这里守的是三条容易被悄悄做错的口径：
1. **逻辑调用 ≠ 真实尝试**。重试与降级会让两者不等；缓存命中允许零尝试。
2. **未知成本不是 0**。超时拿不到 usage 时记 unknown，而不是把总额拉低。
3. **快照只声明 Gateway 收到的输入**，不反推来源占比；证据不足要降级。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from agent_framework.llm.errors import UpstreamServerError, UpstreamTimeoutError
from agent_framework.llm.types import (
    FinishReason,
    LLMResponse,
    Message,
    MessageRole,
    StreamEvent,
    StreamEventType,
    Usage,
)
from agent_framework.observability import InMemoryRecorder
from agent_framework.observability.contracts import Execution
from agent_framework.observability.recorder import (
    Recording,
    execution_scope,
    pending_segments,
    snapshots_enabled,
)
from agent_framework.observability.snapshots import ManifestPart

sys.path.insert(0, str(Path(__file__).parent))
from gateway_helpers import (  # noqa: E402
    StubClient,
    build_test_gateway,
    make_catalog,
    make_settings,
    text_delta,
    user_call,
)


def _response(text: str = "ok", *, estimated: bool = False) -> LLMResponse:
    return LLMResponse(
        message=Message(role=MessageRole.ASSISTANT, content=text),
        finish_reason=FinishReason.STOP,
        usage=Usage(input_tokens=100, output_tokens=50, estimated=estimated),
    )


async def _record(recorder: InMemoryRecorder, coro: Any) -> Execution:
    """在一次 Execution 作用域内跑网关调用，返回落账的 Execution。"""

    recording = Recording(recorder, "run_1", "subject", None)
    async with execution_scope(recording):
        await coro
    assert recorder.executions
    return recorder.executions[-1]


# --------------------------------------------------------------------------- #
# call 与 attempt 的分离
# --------------------------------------------------------------------------- #


async def test_single_success_records_one_call_and_one_attempt() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert len(execution.trajectory.calls) == 1
    assert len(execution.trajectory.attempts) == 1
    call = execution.trajectory.calls[0]
    attempt = execution.trajectory.attempts[0]
    assert call.status == "ok"
    assert attempt.status == "ok"
    assert attempt.attempt_no == 1
    assert attempt.input_tokens == 100
    assert attempt.output_tokens == 50


async def test_retry_produces_one_call_but_two_attempts() -> None:
    """重试是同一次逻辑调用：call 数不变，attempt 数增加。"""

    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert len(execution.trajectory.calls) == 1, "重试不该产生第二个逻辑调用"
    assert len(execution.trajectory.attempts) == 2
    assert [a.attempt_no for a in execution.trajectory.attempts] == [1, 2]
    assert execution.trajectory.attempts[0].status == "error"
    assert execution.trajectory.attempts[1].status == "ok"


async def test_attempt_numbers_stay_continuous_across_fallback() -> None:
    """换 alias 不归零——否则"第几次尝试"在降级链上会重算出假象。"""

    failing = StubClient(
        chat_results=[UpstreamServerError("boom", provider="stub") for _ in range(3)]
    )
    healthy = StubClient(chat_results=[_response()])
    gateway = build_test_gateway(
        make_catalog(["primary", "backup"]),
        {"primary": failing, "backup": healthy},
        settings=make_settings(max_attempts=1),
    )
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert len(execution.trajectory.calls) == 1
    assert [a.attempt_no for a in execution.trajectory.attempts] == [1, 2]
    assert [a.model for a in execution.trajectory.attempts] == ["primary", "backup"]


async def test_failed_call_still_records_attempts_and_closes_as_error() -> None:
    client = StubClient(
        chat_results=[UpstreamServerError("boom", provider="stub") for _ in range(3)]
    )
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": client}, settings=make_settings(max_attempts=2)
    )
    recorder = InMemoryRecorder()
    with pytest.raises(UpstreamServerError):
        await _record(recorder, gateway.chat(user_call()))

    execution = recorder.executions[-1]
    assert execution.trajectory.calls[0].status == "error"
    assert len(execution.trajectory.attempts) == 2


# --------------------------------------------------------------------------- #
# 成本口径：未知 ≠ 0
# --------------------------------------------------------------------------- #


async def test_unknown_cost_is_counted_not_treated_as_zero() -> None:
    """超时尝试拿不到 usage。记 unknown，绝不能当成 0 拉低总额。"""

    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    usage = execution.usage
    assert usage.model_calls == 1
    assert usage.model_attempts == 2
    assert usage.unknown_cost_attempts == 1
    assert usage.known_usd_micros > 0, "成功那次必须贡献已知成本"


async def test_estimated_usage_is_marked_not_silently_trusted() -> None:
    client = StubClient(chat_results=[_response(estimated=True)])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert execution.trajectory.attempts[0].usage_source == "estimated"


async def test_reported_usage_is_marked_reported() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert execution.trajectory.attempts[0].usage_source == "reported"


# --------------------------------------------------------------------------- #
# ContextSnapshot
# --------------------------------------------------------------------------- #


async def test_snapshot_is_captured_once_per_logical_call() -> None:
    """重试与降级复用同一份快照：输入本来就是同一份。"""

    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    assert len(execution.trajectory.snapshots) == 1
    assert execution.trajectory.calls[0].snapshot_id
    assert execution.trajectory.attempts[0].span_id


async def test_snapshot_provenance_is_messages_without_segments() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call()))

    snapshot = execution.trajectory.snapshots[0]
    assert snapshot.provenance == "messages"
    assert snapshot.manifest.boundary == "gateway_input"
    assert all(part.role for part in snapshot.manifest.parts)


async def test_segments_raise_provenance_and_carry_source_kinds() -> None:
    """调用方声明来源片段时用 segments 级——这是排查"证据丢失"的关键。"""

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    parts = (
        ManifestPart(role="system", kind="system", tag="t1"),
        ManifestPart(role="user", kind="task", tag="t2"),
        ManifestPart(role="user", kind="observation", action_id="a1", representation="placeholder"),
    )

    async def run() -> None:
        with pending_segments(parts):
            await gateway.chat(user_call())

    execution = await _record(InMemoryRecorder(), run())

    snapshot = execution.trajectory.snapshots[0]
    assert snapshot.provenance == "segments"
    assert [p.kind for p in snapshot.manifest.parts] == ["system", "task", "observation"]
    assert snapshot.manifest.parts[2].representation == "placeholder"


async def test_snapshot_switch_off_changes_no_request_bytes() -> None:
    """关掉快照不改变发往模型的字节——观测开关不能改变业务行为。"""

    client = StubClient(chat_results=[_response()])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recorder = InMemoryRecorder()

    async def run() -> None:
        with snapshots_enabled(False):
            await gateway.chat(user_call())

    execution = await _record(recorder, run())

    assert execution.trajectory.snapshots == ()
    assert client.chat_calls == 1, "请求本身必须照常发出"


async def test_snapshot_content_is_never_stored() -> None:
    """快照只存角色、种类与受控标签，不存正文。"""

    secret = "用户手机号 13800000000"
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    execution = await _record(InMemoryRecorder(), gateway.chat(user_call(secret)))

    snapshot = execution.trajectory.snapshots[0]
    rendered = repr(snapshot)
    assert secret not in rendered
    assert "13800000000" not in rendered


# --------------------------------------------------------------------------- #
# 流式
# --------------------------------------------------------------------------- #


async def test_stream_records_one_call_for_all_deltas() -> None:
    """一次流式调用是一次逻辑请求，delta 不是请求。"""

    client = StubClient(
        stream_scripts=[[text_delta("a"), text_delta("b"), text_delta("c")]]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})

    async def run() -> None:
        async for _ in gateway.stream(user_call()):
            pass

    execution = await _record(InMemoryRecorder(), run())

    assert len(execution.trajectory.calls) == 1
    assert len(execution.trajectory.attempts) == 1
    assert execution.trajectory.calls[0].stream is True


async def test_stream_abandon_marks_call_interrupted() -> None:
    """消费方半途关闭是"中断"，不是"失败"——上游可能已经成功了一半。"""

    client = StubClient(
        stream_scripts=[[text_delta("a"), text_delta("b"), text_delta("c")]]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recorder = InMemoryRecorder()

    async def run() -> None:
        agen = gateway.stream(user_call())
        await agen.__anext__()
        await agen.aclose()

    await _record(recorder, run())

    execution = recorder.executions[-1]
    assert execution.trajectory.calls[0].status == "interrupted"


# --------------------------------------------------------------------------- #
# 零开销：没有 recorder 时不产生任何记录
# --------------------------------------------------------------------------- #


async def test_no_recorder_means_no_overhead_and_unchanged_result() -> None:
    client = StubClient(chat_results=[_response("答案")])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})

    outcome = await gateway.chat(user_call())

    assert outcome.response.message.content == "答案"
    assert client.chat_calls == 1


async def test_recording_failure_does_not_break_the_call() -> None:
    """观测故障不能拖垮业务调用。"""

    class _BrokenRecorder:
        def reserve(self, run_key: str) -> int:
            return 1

        def record(self, execution: Execution) -> None:
            raise RuntimeError("storage down")

    client = StubClient(chat_results=[_response("仍然成功")])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recording = Recording(_BrokenRecorder(), "run_1", "subject", None)  # type: ignore[arg-type]

    async with execution_scope(recording):
        outcome = await gateway.chat(user_call())

    assert outcome.response.message.content == "仍然成功"


async def test_noop_recorder_keeps_call_ids_empty() -> None:
    """默认 Noop 时 call_id 为空串，链路不构造任何清单。"""

    from agent_framework.observability.store import NoopRecorder

    client = StubClient(chat_results=[_response()])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recording = Recording(NoopRecorder(), "run_1", "subject", None)

    async with execution_scope(recording):
        await gateway.chat(user_call())

    assert recording.calls == {}
    assert recording.attempts == []
    assert recording.snapshots == {}


async def test_stream_event_type_is_unchanged() -> None:
    """观测接入不得改变流事件的形态。"""

    client = StubClient(stream_scripts=[[text_delta("x")]])
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})

    async def run() -> list[StreamEvent]:
        return [event async for event in gateway.stream(user_call())]

    events = await run()

    assert [e.type for e in events] == [StreamEventType.TEXT_DELTA]
