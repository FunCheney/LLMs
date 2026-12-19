"""阶段 4：持久化、读接口与授权。

这里守的是三条边界：
1. **写进去的能原样读回来**，包括"未知成本"这种容易被悄悄归零的字段。
2. **跨 run / 跨租户引用必须失败**，不能靠猜。
3. **读接口默认关闭**，记录器只供受信本地代码读取。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from agent_framework.llm.errors import UpstreamTimeoutError
from agent_framework.llm.types import (
    FinishReason,
    LLMResponse,
    Message,
    MessageRole,
    Usage,
)
from agent_framework.observability import InMemoryRecorder, SqliteRecorder
from agent_framework.observability.projections import (
    execution_summary,
    snapshot_dto,
    trajectory_dto,
)
from agent_framework.observability.recorder import (
    Recording,
    execution_scope,
    pending_segments,
)
from agent_framework.observability.snapshots import ManifestPart

sys.path.insert(0, str(Path(__file__).parent))
from gateway_helpers import (  # noqa: E402
    StubClient,
    build_test_gateway,
    make_catalog,
    user_call,
)


def _response(text: str = "ok") -> LLMResponse:
    return LLMResponse(
        message=Message(role=MessageRole.ASSISTANT, content=text),
        finish_reason=FinishReason.STOP,
        usage=Usage(input_tokens=100, output_tokens=50),
    )


async def _run(recorder: Any, gateway: Any, *, run_id: str = "run_1") -> None:
    recording = Recording(recorder, run_id, "subject", None)
    async with execution_scope(recording):
        await gateway.chat(user_call())


# --------------------------------------------------------------------------- #
# 持久化往返
# --------------------------------------------------------------------------- #


async def test_sqlite_round_trip_preserves_execution(tmp_path: Path) -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    assert execution.run_id == "run_1"
    assert execution.planner == ""
    assert len(execution.trajectory.calls) == 1
    assert len(execution.trajectory.attempts) == 1
    assert execution.trajectory.attempts[0].input_tokens == 100
    assert execution.trajectory.snapshots
    recorder.close()


async def test_sqlite_survives_new_connection(tmp_path: Path) -> None:
    """持久化的意义就在这里：换一个新实例（新进程）还能读回来。"""

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    db = tmp_path / "obs.db"
    first = SqliteRecorder(db)
    await _run(first, gateway)
    first.close()

    second = SqliteRecorder(db)
    (execution,) = second.executions_of("run_1")
    assert execution.trajectory.attempts[0].model == "primary"
    second.close()


async def test_ordinal_continues_after_reopen(tmp_path: Path) -> None:
    """重启后 ordinal 从库里恢复水位，不回退撞 UNIQUE(run_key, ordinal)。"""

    gateway = build_test_gateway(
        make_catalog(["primary"]),
        {"primary": StubClient(chat_results=[_response(), _response()])},
    )
    db = tmp_path / "obs.db"
    first = SqliteRecorder(db)
    await _run(first, gateway)
    first.close()

    second = SqliteRecorder(db)
    await _run(second, gateway)
    ordinals = [e.ordinal for e in second.executions_of("run_1")]
    assert ordinals == sorted(ordinals)
    assert len(set(ordinals)) == len(ordinals), "ordinal 必须唯一"
    second.close()


async def test_unknown_cost_survives_round_trip(tmp_path: Path) -> None:
    """未知成本不能被持久化层悄悄归零。"""

    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    assert execution.usage.unknown_cost_attempts == 1
    assert execution.trajectory.attempts[0].cost_usd_micros is None
    recorder.close()


async def test_segments_provenance_survives_round_trip(tmp_path: Path) -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    parts = (
        ManifestPart(role="system", kind="system", tag="t1"),
        ManifestPart(role="user", kind="observation", representation="placeholder"),
    )
    recording = Recording(recorder, "run_1", "subject", None)
    async with execution_scope(recording):
        with pending_segments(parts):
            await gateway.chat(user_call())

    (execution,) = recorder.executions_of("run_1")
    snapshot = execution.trajectory.snapshots[0]
    assert snapshot.provenance == "segments"
    assert [p.kind for p in snapshot.manifest.parts] == ["system", "observation"]
    assert snapshot.manifest.parts[1].representation == "placeholder"
    recorder.close()


async def test_scope_isolation_hides_other_tenant_runs(tmp_path: Path) -> None:
    """同一个 run_id 在不同 scope 下必须互相看不见。"""

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    db = tmp_path / "obs.db"
    tenant_a = SqliteRecorder(db, scope_id="tenant-a")
    await _run(tenant_a, gateway, run_id="shared")
    tenant_a.close()

    tenant_b = SqliteRecorder(db, scope_id="tenant-b")
    assert tenant_b.executions_of("shared") == ()
    tenant_b.close()


# --------------------------------------------------------------------------- #
# 投影
# --------------------------------------------------------------------------- #


async def test_execution_summary_reports_known_and_unknown_cost_separately() -> None:
    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recorder = InMemoryRecorder()
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    summary = execution_summary(execution)
    assert summary["usage"]["model_calls"] == 1
    assert summary["usage"]["model_attempts"] == 2
    assert summary["usage"]["unknown_cost_attempts"] == 1
    assert summary["usage"]["known_usd"] > 0


async def test_trajectory_dto_orders_nodes_by_logical_position() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = InMemoryRecorder()
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    dto = trajectory_dto(execution)
    positions = [n["position"] for n in dto["nodes"]]
    assert positions == sorted(positions)


async def test_trajectory_dto_paginates_nodes() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = InMemoryRecorder()
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    dto = trajectory_dto(execution, offset=0, limit=1)
    assert len(dto["nodes"]) <= 1
    assert dto["total_nodes"] == len(execution.trajectory.nodes)


async def test_snapshot_dto_exposes_structure_not_content() -> None:
    secret = "手机号 13800000000"
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = InMemoryRecorder()
    recording = Recording(recorder, "run_1", "subject", None)
    async with execution_scope(recording):
        await gateway.chat(user_call(secret))

    (execution,) = recorder.executions_of("run_1")
    dto = snapshot_dto(execution.trajectory.snapshots[0])
    rendered = repr(dto)
    assert secret not in rendered
    assert dto["manifest"]["boundary"] == "gateway_input"


async def test_attempt_dto_keeps_unknown_cost_as_null() -> None:
    """未知成本必须是 null——给 0 会被下游当成"这次没花钱"。"""

    client = StubClient(
        chat_results=[UpstreamTimeoutError("timeout", provider="stub"), _response()]
    )
    gateway = build_test_gateway(make_catalog(["primary"]), {"primary": client})
    recorder = InMemoryRecorder()
    await _run(recorder, gateway)

    (execution,) = recorder.executions_of("run_1")
    dto = trajectory_dto(execution)
    costs = [
        a["cost_usd"]
        for call in dto["unattached_calls"] + [
            c for node in dto["nodes"] for c in node["calls"]
        ]
        for a in call["attempts"]
    ]
    assert None in costs


# --------------------------------------------------------------------------- #
# 内存记录器
# --------------------------------------------------------------------------- #


async def test_in_memory_executions_of_filters_by_run_id() -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]),
        {"primary": StubClient(chat_results=[_response(), _response()])},
    )
    recorder = InMemoryRecorder()
    await _run(recorder, gateway, run_id="a")
    await _run(recorder, gateway, run_id="b")

    assert len(recorder.executions_of("a")) == 1
    assert len(recorder.executions_of("b")) == 1
    assert recorder.executions_of("missing") == ()


async def test_in_memory_capacity_is_bounded() -> None:
    """有界保留：不能无限制吃内存。"""

    gateway = build_test_gateway(
        make_catalog(["primary"]),
        {"primary": StubClient(chat_results=[_response() for _ in range(3)])},
    )
    recorder = InMemoryRecorder(capacity=2)
    for i in range(3):
        await _run(recorder, gateway, run_id=f"run_{i}")

    assert len(recorder.executions) == 2


def test_capacity_must_be_positive() -> None:
    with pytest.raises(ValueError):
        InMemoryRecorder(capacity=0)


# --------------------------------------------------------------------------- #
# 授权边界（端点层）
# --------------------------------------------------------------------------- #


def _client(tmp_path: Path, *, enabled: bool, principal: Any) -> Any:
    from agent_framework.server.errors import install_error_handlers
    from agent_framework.server.routes_agent import router
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    # 必须装框架的错误处理器：TaskNotFoundError → 404 是框架契约，
    # 裸 FastAPI 只会把它变成 500，测出来的就不是真实行为。
    install_error_handlers(app)
    app.include_router(router)

    class _Settings:
        telemetry_read_api_enabled = enabled

    app.state.settings = _Settings()
    app.state.recorder = SqliteRecorder(tmp_path / "obs.db")

    # 端点读的是 `request.state.principal`（由鉴权中间件写入），不是 app.state。
    @app.middleware("http")
    async def _inject_principal(request: Any, call_next: Any) -> Any:
        if principal is not None:
            request.state.principal = principal
        return await call_next(request)

    return TestClient(app)


async def test_read_api_is_disabled_by_default(tmp_path: Path) -> None:
    from agent_framework.retrieval.acl import Principal

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)
    recorder.close()

    client = _client(tmp_path, enabled=False, principal=Principal(subject_id="alice"))
    response = client.get("/v1/agent/runs/run_1/executions")
    assert response.status_code == 404


async def test_read_api_rejects_anonymous_principal(tmp_path: Path) -> None:
    from agent_framework.retrieval.acl import Principal

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)
    recorder.close()

    client = _client(tmp_path, enabled=True, principal=Principal.anonymous())
    response = client.get("/v1/agent/runs/run_1/executions")
    assert response.status_code == 404


async def test_read_api_rejects_missing_principal(tmp_path: Path) -> None:
    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)
    recorder.close()

    client = _client(tmp_path, enabled=True, principal=None)
    response = client.get("/v1/agent/runs/run_1/executions")
    assert response.status_code == 404


async def test_read_api_serves_authorized_principal(tmp_path: Path) -> None:
    from agent_framework.retrieval.acl import Principal

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)
    recorder.close()

    client = _client(tmp_path, enabled=True, principal=Principal(subject_id="alice"))
    response = client.get("/v1/agent/runs/run_1/executions")
    assert response.status_code == 200
    payload = response.json()
    assert payload["run_id"] == "run_1"
    assert payload["executions"][0]["usage"]["model_attempts"] == 1


async def test_cross_run_execution_reference_fails(tmp_path: Path) -> None:
    """execution_id 属于另一个 run 时必须 404，不能靠猜放行。"""

    from agent_framework.retrieval.acl import Principal

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway, run_id="run_1")
    (execution,) = recorder.executions_of("run_1")
    recorder.close()

    client = _client(tmp_path, enabled=True, principal=Principal(subject_id="alice"))
    response = client.get(
        f"/v1/agent/runs/other_run/executions/{execution.execution_id}/trajectory"
    )
    assert response.status_code == 404


async def test_unknown_run_id_is_not_found(tmp_path: Path) -> None:
    from agent_framework.retrieval.acl import Principal

    gateway = build_test_gateway(
        make_catalog(["primary"]), {"primary": StubClient(chat_results=[_response()])}
    )
    recorder = SqliteRecorder(tmp_path / "obs.db")
    await _run(recorder, gateway)
    recorder.close()

    client = _client(tmp_path, enabled=True, principal=Principal(subject_id="alice"))
    response = client.get("/v1/agent/runs/never_existed/executions")
    assert response.status_code == 404
