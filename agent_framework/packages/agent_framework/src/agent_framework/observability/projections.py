"""读模型与 DTO。只暴露受控字段，不回传正文、异常原文与内部 ID。

为什么不让端点直接返回 `Execution`：内部 ID（run_key / execution_id）与受控标签
是给排障用的，HTTP 层要按授权决定能看到什么。投影层是唯一做这个裁剪的地方，
端点不做二次判断——两处判断必然改一处漏一处。
"""

from __future__ import annotations

from typing import Any

from .contracts import Execution
from .snapshots import ContextSnapshot
from .trajectory import ModelAttempt, ModelCall, Node


def execution_summary(execution: Execution) -> dict[str, Any]:
    """一次执行的摘要。成本只给已知部分，并如实标注未知尝试数。"""

    usage = execution.usage
    return {
        "execution_id": execution.execution_id,
        "ordinal": execution.ordinal,
        "mode": execution.mode,
        "trace_id": execution.trace_id,
        "planner": execution.planner,
        "started_at": execution.started_at.isoformat(),
        "ended_at": execution.ended_at.isoformat(),
        "disposition": execution.disposition,
        "result_status": execution.result_status,
        "stop_reason": execution.stop_reason,
        "error_code": execution.error_code,
        "checkpoint_state": execution.checkpoint_state,
        "coverage": execution.coverage,
        "usage": {
            "model_calls": usage.model_calls,
            "model_attempts": usage.model_attempts,
            "known_usd": round(usage.known_usd, 6),
            "unknown_cost_attempts": usage.unknown_cost_attempts,
            "known_input_tokens": usage.known_input_tokens,
            "known_output_tokens": usage.known_output_tokens,
        },
    }


def node_dto(
    node: Node, actions: list[dict[str, Any]], calls: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "position": node.position,
        "phase": node.phase,
        "decision": node.decision,
        "plan_step_id": node.plan_step_id,
        "plan_revision": node.plan_revision,
        "turn": node.turn,
        "error_code": node.error_code,
        "started_at": node.started_at.isoformat(),
        "ended_at": node.ended_at.isoformat() if node.ended_at else None,
        "actions": actions,
        "calls": calls,
    }


def action_dto(action: Any) -> dict[str, Any]:
    return {
        "action_id": action.action_id,
        "tool": action.tool,
        "status": action.status,
        "code": action.code,
        "representation": action.representation,
        "executor_called": action.executor_called,
        "replayed": action.replayed,
        "started_at": action.started_at.isoformat() if action.started_at else None,
        "ended_at": action.ended_at.isoformat() if action.ended_at else None,
    }


def call_dto(call: ModelCall, attempts: list[ModelAttempt]) -> dict[str, Any]:
    return {
        "call_id": call.call_id,
        "purpose": call.purpose,
        "status": call.status,
        "requested_model": call.requested_model,
        "stream": call.stream,
        "cache_hit": call.cache_hit,
        "snapshot_id": call.snapshot_id,
        "attempts": [attempt_dto(a) for a in attempts],
    }


def attempt_dto(attempt: ModelAttempt) -> dict[str, Any]:
    return {
        "attempt_no": attempt.attempt_no,
        "provider": attempt.provider,
        "model": attempt.model,
        "status": attempt.status,
        "error_code": attempt.error_code,
        "latency_ms": attempt.latency_ms,
        "usage_source": attempt.usage_source,
        "input_tokens": attempt.input_tokens,
        "output_tokens": attempt.output_tokens,
        # 未知成本给 null，不给 0——0 会被下游当成"这次没花钱"。
        "cost_usd": (
            round(attempt.cost_usd_micros / 1_000_000, 6)
            if attempt.cost_usd_micros is not None
            else None
        ),
    }


def snapshot_dto(snapshot: ContextSnapshot) -> dict[str, Any]:
    """快照清单。只给来源结构，不给正文，也不给可反查的内容指纹。"""

    return {
        "snapshot_id": snapshot.snapshot_id,
        "call_id": snapshot.call_id,
        "captured_at": snapshot.captured_at.isoformat(),
        "provenance": snapshot.provenance,
        "key_version": snapshot.key_version,
        "estimated_tokens": snapshot.estimated_tokens,
        "manifest": {
            "version": snapshot.manifest.version,
            "boundary": snapshot.manifest.boundary,
            "truncated": snapshot.manifest.truncated,
            "compressed": snapshot.manifest.compressed,
            "exclusions": (
                list(snapshot.manifest.exclusions) if snapshot.manifest.exclusions else None
            ),
            "parts": [
                {
                    "role": p.role,
                    "kind": p.kind,
                    "representation": p.representation,
                    "action_id": p.action_id,
                }
                for p in snapshot.manifest.parts
            ],
        },
    }


def trajectory_dto(execution: Execution, *, offset: int = 0, limit: int = 50) -> dict[str, Any]:
    """按逻辑顺序还原轨迹。分页先选节点，再查子表——避免 JOIN 放大。"""

    traj = execution.trajectory
    nodes = traj.nodes[offset : offset + limit]
    by_node_actions: dict[str, list[dict[str, Any]]] = {}
    for action in traj.actions:
        by_node_actions.setdefault(action.node_id, []).append(action_dto(action))
    by_node_calls: dict[str, list[dict[str, Any]]] = {}
    attempts_by_call: dict[str, list[ModelAttempt]] = {}
    for attempt in traj.attempts:
        attempts_by_call.setdefault(attempt.call_id, []).append(attempt)
    for call in traj.calls:
        by_node_calls.setdefault(call.node_id, []).append(
            call_dto(call, attempts_by_call.get(call.call_id, []))
        )
    return {
        "execution_id": execution.execution_id,
        "total_nodes": len(traj.nodes),
        "offset": offset,
        "nodes": [
            node_dto(
                node,
                by_node_actions.get(node.node_id, []),
                by_node_calls.get(node.node_id, []),
            )
            for node in nodes
        ],
        # 无节点的调用（Runtime 内部辅助请求、CLI 直连网关）不能丢：
        # 丢掉它们会让"模型调用数"与轨迹里看到的不一致。
        "unattached_calls": by_node_calls.get("", []),
    }
