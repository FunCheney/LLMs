"""SQLite 单写者持久化。参考模型见 desgin/observability-eval/run-observability/schema.sql。

为什么不把轨迹塞进 Checkpoint：Checkpoint 是控制路径（决定下一步能做什么），
观测是只读投影。混在一起会让"能否恢复"依赖"观测是否写成功"，
也会让观测的数据保留策略被断点的生命周期绑架。

单写者假设：多进程同时写会撞 UNIQUE(run_key, ordinal)。生产换 PG 时由存储层
做原子认领与带版本写入，不要在这里用无锁 MAX+1 假装并发安全。
"""

from __future__ import annotations

import json
import logging
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from .contracts import Execution, ExecutionUsage
from .events import Observation
from .snapshots import ContextSnapshot, ManifestPart, SnapshotManifest
from .trajectory import Action, ModelAttempt, ModelCall, Node, Trajectory

_LOG = logging.getLogger(__name__)

_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS run_index (
    run_key TEXT PRIMARY KEY NOT NULL,
    scope_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    session_ref TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(scope_id, run_id)
);

CREATE TABLE IF NOT EXISTS execution (
    execution_id TEXT PRIMARY KEY NOT NULL,
    run_key TEXT NOT NULL REFERENCES run_index,
    ordinal INTEGER NOT NULL CHECK(ordinal > 0),
    mode TEXT NOT NULL CHECK(mode IN ('new','resume')),
    request_id TEXT, trace_id TEXT, span_id TEXT,
    planner TEXT NOT NULL, asset_digest TEXT,
    started_at TEXT NOT NULL, ended_at TEXT,
    disposition TEXT NOT NULL,
    result_status TEXT, stop_reason TEXT, error_code TEXT,
    checkpoint_state TEXT, checkpoint_seq INTEGER,
    coverage TEXT NOT NULL DEFAULT 'open',
    UNIQUE(run_key, ordinal)
);
CREATE INDEX IF NOT EXISTS execution_trace ON execution(trace_id, span_id);

CREATE TABLE IF NOT EXISTS observation (
    execution_id TEXT NOT NULL REFERENCES execution,
    seq INTEGER NOT NULL CHECK(seq > 0),
    event_id TEXT NOT NULL UNIQUE,
    version INTEGER NOT NULL DEFAULT 1,
    at TEXT NOT NULL, kind TEXT NOT NULL,
    node_id TEXT, span_id TEXT, fields TEXT NOT NULL,
    PRIMARY KEY(execution_id, seq)
);

CREATE TABLE IF NOT EXISTS node (
    execution_id TEXT NOT NULL REFERENCES execution,
    node_id TEXT NOT NULL,
    position INTEGER NOT NULL CHECK(position > 0),
    phase TEXT NOT NULL,
    plan_revision INTEGER, plan_step_id TEXT, turn INTEGER, batch_id TEXT,
    decision TEXT, plan_digest TEXT, span_id TEXT, error_code TEXT,
    started_at TEXT NOT NULL, ended_at TEXT,
    PRIMARY KEY(execution_id, node_id), UNIQUE(execution_id, position)
);

CREATE TABLE IF NOT EXISTS action (
    execution_id TEXT NOT NULL, action_id TEXT NOT NULL, node_id TEXT NOT NULL,
    slot INTEGER NOT NULL CHECK(slot > 0),
    checkpoint_step_id TEXT, checkpoint_attempt INTEGER,
    tool TEXT NOT NULL, args_tag TEXT, status TEXT NOT NULL,
    code TEXT, span_id TEXT, observation_tag TEXT, representation TEXT,
    executor_called INTEGER NOT NULL DEFAULT 0, replayed INTEGER NOT NULL DEFAULT 0,
    started_at TEXT, ended_at TEXT,
    PRIMARY KEY(execution_id, action_id), UNIQUE(execution_id, node_id, slot),
    FOREIGN KEY(execution_id, node_id) REFERENCES node
);

CREATE TABLE IF NOT EXISTS model_call (
    execution_id TEXT NOT NULL, call_id TEXT NOT NULL, node_id TEXT,
    purpose TEXT NOT NULL, requested_model TEXT, status TEXT NOT NULL,
    snapshot_id TEXT, stream INTEGER NOT NULL DEFAULT 0,
    cache_hit INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(execution_id, call_id)
);

CREATE TABLE IF NOT EXISTS context_snapshot (
    execution_id TEXT NOT NULL, snapshot_id TEXT NOT NULL, call_id TEXT NOT NULL,
    captured_at TEXT NOT NULL, input_tag TEXT NOT NULL, key_version TEXT NOT NULL,
    provenance TEXT NOT NULL, prompt_ref TEXT, tools_tag TEXT,
    estimated_tokens INTEGER, manifest TEXT NOT NULL, artifact_ref TEXT,
    PRIMARY KEY(execution_id, snapshot_id), UNIQUE(execution_id, call_id),
    FOREIGN KEY(execution_id, call_id) REFERENCES model_call
);

CREATE TABLE IF NOT EXISTS model_attempt (
    execution_id TEXT NOT NULL, call_id TEXT NOT NULL,
    attempt_no INTEGER NOT NULL CHECK(attempt_no > 0),
    provider TEXT NOT NULL, model TEXT NOT NULL, span_id TEXT,
    status TEXT NOT NULL, error_code TEXT, latency_ms REAL,
    input_tokens INTEGER, output_tokens INTEGER,
    usage_source TEXT NOT NULL,
    cost_usd_micros INTEGER, pricing_ref TEXT,
    PRIMARY KEY(execution_id, call_id, attempt_no),
    FOREIGN KEY(execution_id, call_id) REFERENCES model_call
);

-- 绝不把 action 与 attempt 直接 JOIN 求和：两者是一对多分支，JOIN 会放大成本。
CREATE VIEW IF NOT EXISTS execution_usage AS
SELECT e.execution_id, count(a.attempt_no) AS attempts,
       coalesce(sum(a.cost_usd_micros), 0) AS known_usd_micros,
       count(a.attempt_no) - count(a.cost_usd_micros) AS unknown_cost_attempts,
       sum(a.input_tokens) AS known_input_tokens,
       sum(a.output_tokens) AS known_output_tokens,
       e.coverage
FROM execution e LEFT JOIN model_attempt a USING(execution_id)
GROUP BY e.execution_id, e.coverage;
"""


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


def _parse(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _required(value: str | None) -> datetime:
    """必填时间戳。库里是 NOT NULL，读不回来就是数据损坏，直接抛而不是塞 None。"""

    parsed = _parse(value)
    if parsed is None:
        raise ValueError("missing required timestamp")
    return parsed


class SqliteRecorder:
    """持久化 Recorder。同一个实例只允许单写者。

    `record()` 在一个事务里写整棵执行树：要么全有要么全无，
    避免出现"有节点没有动作"的半截轨迹——那比没有轨迹更难查。
    """

    def __init__(self, path: str | Path, *, scope_id: str = "default") -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._scope_id = scope_id
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._ordinals: dict[str, int] = {}

    # -- Recorder 协议 ---------------------------------------------------- #

    def reserve(self, run_key: str) -> int:
        """分配 ordinal。启动时从库里恢复水位，避免重启后序号回退撞 UNIQUE。"""

        with self._lock:
            cached = self._ordinals.get(run_key)
            if cached is not None:
                return cached + 1
            row = self._conn.execute(
                "SELECT coalesce(max(ordinal), 0) AS n FROM execution WHERE run_key = ?",
                (run_key,),
            ).fetchone()
            nxt = int(row["n"]) + 1
            self._ordinals[run_key] = nxt
            return nxt

    def record(self, execution: Execution) -> None:
        _LOG.debug("SqliteRecorder record = %s", execution)
        with self._lock, self._conn:
            self._write(execution)

    def _write(self, execution: Execution) -> None:
        conn = self._conn
        conn.execute(
            "INSERT OR IGNORE INTO run_index"
            " (run_key, scope_id, run_id, session_ref, created_at)"
            " VALUES (?, ?, ?, ?, ?)",
            (
                execution.run_key,
                self._scope_id,
                execution.run_id,
                execution.session_ref,
                _iso(execution.started_at),
            ),
        )
        conn.execute(
            "INSERT OR REPLACE INTO execution"
            " (execution_id, run_key, ordinal, mode, request_id, trace_id, span_id,"
            "  planner, asset_digest, started_at, ended_at, disposition, result_status,"
            "  stop_reason, error_code, checkpoint_state, checkpoint_seq, coverage)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                execution.execution_id,
                execution.run_key,
                execution.ordinal,
                execution.mode,
                execution.request_id,
                execution.trace_id,
                execution.span_id,
                execution.planner,
                None,
                _iso(execution.started_at),
                _iso(execution.ended_at),
                execution.disposition,
                execution.result_status,
                execution.stop_reason,
                execution.error_code,
                execution.checkpoint_state,
                execution.checkpoint_seq,
                execution.coverage,
            ),
        )
        traj = execution.trajectory
        for node in traj.nodes:
            conn.execute(
                "INSERT OR REPLACE INTO node"
                " (execution_id, node_id, position, phase, plan_revision, plan_step_id,"
                "  turn, batch_id, decision, plan_digest, span_id, error_code,"
                "  started_at, ended_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    node.node_id,
                    node.position,
                    node.phase,
                    node.plan_revision,
                    node.plan_step_id,
                    node.turn,
                    node.batch_id,
                    node.decision,
                    node.plan_digest,
                    node.span_id,
                    node.error_code,
                    _iso(node.started_at),
                    _iso(node.ended_at),
                ),
            )
        # slot 按节点内出现次序分配，与"同参数两次调用"无关——后者靠 action_id 区分。
        slots: dict[str, int] = {}
        for action in traj.actions:
            slots[action.node_id] = slots.get(action.node_id, 0) + 1
            conn.execute(
                "INSERT OR REPLACE INTO action"
                " (execution_id, action_id, node_id, slot, checkpoint_step_id,"
                "  checkpoint_attempt, tool, args_tag, status, code, span_id,"
                "  observation_tag, representation, executor_called, replayed,"
                "  started_at, ended_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    action.action_id,
                    action.node_id,
                    slots[action.node_id],
                    action.checkpoint_step_id,
                    action.checkpoint_attempt,
                    action.tool,
                    action.args_tag,
                    action.status,
                    action.code,
                    action.span_id,
                    action.observation_tag,
                    action.representation,
                    int(action.executor_called),
                    int(action.replayed),
                    _iso(action.started_at),
                    _iso(action.ended_at),
                ),
            )
        for call in traj.calls:
            conn.execute(
                "INSERT OR REPLACE INTO model_call"
                " (execution_id, call_id, node_id, purpose, requested_model, status,"
                "  snapshot_id, stream, cache_hit)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    call.call_id,
                    call.node_id,
                    call.purpose,
                    call.requested_model,
                    call.status,
                    call.snapshot_id,
                    int(call.stream),
                    int(call.cache_hit),
                ),
            )
        for snapshot in traj.snapshots:
            conn.execute(
                "INSERT OR REPLACE INTO context_snapshot"
                " (execution_id, snapshot_id, call_id, captured_at, input_tag, key_version,"
                "  provenance, prompt_ref, tools_tag, estimated_tokens, manifest, artifact_ref)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    snapshot.snapshot_id,
                    snapshot.call_id,
                    _iso(snapshot.captured_at),
                    snapshot.input_tag,
                    snapshot.key_version,
                    snapshot.provenance,
                    snapshot.prompt_ref,
                    snapshot.tools_tag,
                    snapshot.estimated_tokens,
                    json.dumps(_manifest_dict(snapshot.manifest), ensure_ascii=False),
                    snapshot.artifact_ref,
                ),
            )
        for attempt in traj.attempts:
            conn.execute(
                "INSERT OR REPLACE INTO model_attempt"
                " (execution_id, call_id, attempt_no, provider, model, span_id, status,"
                "  error_code, latency_ms, input_tokens, output_tokens, usage_source,"
                "  cost_usd_micros, pricing_ref)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    attempt.call_id,
                    attempt.attempt_no,
                    attempt.provider,
                    attempt.model,
                    attempt.span_id,
                    attempt.status,
                    attempt.error_code,
                    attempt.latency_ms,
                    attempt.input_tokens,
                    attempt.output_tokens,
                    attempt.usage_source,
                    attempt.cost_usd_micros,
                    None,
                ),
            )
        for obs in traj.events:
            conn.execute(
                "INSERT OR REPLACE INTO observation"
                " (execution_id, seq, event_id, version, at, kind, node_id, span_id, fields)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    execution.execution_id,
                    obs.seq,
                    obs.event_id,
                    obs.version,
                    _iso(obs.at),
                    obs.kind,
                    obs.node_id,
                    None,
                    json.dumps(
                        {"action_id": obs.action_id, "status": obs.status}, ensure_ascii=False
                    ),
                ),
            )

    # -- 读 -------------------------------------------------------------- #

    def executions(self, run_id: str) -> tuple[Execution, ...]:
        """按 run_id 读回全部执行。先做 scope 过滤再读。"""

        with self._lock:
            rows = self._conn.execute(
                "SELECT e.* FROM execution e JOIN run_index r USING(run_key)"
                " WHERE r.scope_id = ? AND r.run_id = ? ORDER BY e.ordinal",
                (self._scope_id, run_id),
            ).fetchall()
            return tuple(self._load(row) for row in rows)

    # 与 InMemoryRecorder 保持同一读接口名，读端点不关心后端差异。
    executions_of = executions

    def _load(self, row: sqlite3.Row) -> Execution:
        conn, eid = self._conn, row["execution_id"]

        nodes = tuple(
            Node(
                node_id=n["node_id"],
                position=n["position"],
                phase=n["phase"],
                started_at=_required(n["started_at"]),
                plan_step_id=n["plan_step_id"] or "",
                plan_revision=n["plan_revision"] or 0,
                turn=n["turn"],
                batch_id=n["batch_id"] or "",
                span_id=n["span_id"] or "",
                ended_at=_parse(n["ended_at"]),
                decision=n["decision"] or "",
                plan_digest=n["plan_digest"] or "",
                error_code=n["error_code"] or "",
            )
            for n in conn.execute(
                "SELECT * FROM node WHERE execution_id = ? ORDER BY position", (eid,)
            )
        )
        actions = tuple(
            Action(
                action_id=a["action_id"],
                node_id=a["node_id"],
                tool=a["tool"],
                status=a["status"],
                span_id=a["span_id"] or "",
                code=a["code"] or "",
                started_at=_parse(a["started_at"]),
                ended_at=_parse(a["ended_at"]),
                checkpoint_step_id=a["checkpoint_step_id"] or "",
                checkpoint_attempt=a["checkpoint_attempt"],
                args_tag=a["args_tag"] or "",
                observation_tag=a["observation_tag"] or "",
                representation=a["representation"] or "",
                executor_called=bool(a["executor_called"]),
                replayed=bool(a["replayed"]),
            )
            for a in conn.execute(
                "SELECT * FROM action WHERE execution_id = ? ORDER BY node_id, slot", (eid,)
            )
        )
        calls = tuple(
            ModelCall(
                call_id=c["call_id"],
                purpose=c["purpose"],
                status=c["status"],
                node_id=c["node_id"] or "",
                requested_model=c["requested_model"] or "",
                snapshot_id=c["snapshot_id"] or "",
                stream=bool(c["stream"]),
                cache_hit=bool(c["cache_hit"]),
            )
            for c in conn.execute(
                "SELECT * FROM model_call WHERE execution_id = ?", (eid,)
            )
        )
        attempts = tuple(
            ModelAttempt(
                call_id=a["call_id"],
                attempt_no=a["attempt_no"],
                provider=a["provider"],
                model=a["model"],
                status=a["status"],
                usage_source=a["usage_source"],
                span_id=a["span_id"] or "",
                error_code=a["error_code"] or "",
                latency_ms=a["latency_ms"],
                input_tokens=a["input_tokens"],
                output_tokens=a["output_tokens"],
                cost_usd_micros=a["cost_usd_micros"],
            )
            for a in conn.execute(
                "SELECT * FROM model_attempt WHERE execution_id = ?"
                " ORDER BY call_id, attempt_no",
                (eid,),
            )
        )
        snapshots = tuple(
            ContextSnapshot(
                snapshot_id=s["snapshot_id"],
                call_id=s["call_id"],
                captured_at=_required(s["captured_at"]),
                input_tag=s["input_tag"],
                provenance=s["provenance"],
                manifest=_manifest_from(json.loads(s["manifest"])),
                key_version=s["key_version"],
                prompt_ref=s["prompt_ref"] or "",
                tools_tag=s["tools_tag"] or "",
                estimated_tokens=s["estimated_tokens"],
                artifact_ref=s["artifact_ref"] or "",
            )
            for s in conn.execute(
                "SELECT * FROM context_snapshot WHERE execution_id = ?", (eid,)
            )
        )
        events = tuple(
            Observation(
                seq=o["seq"],
                kind=o["kind"],
                at=_required(o["at"]),
                node_id=o["node_id"] or "",
                action_id=json.loads(o["fields"]).get("action_id", ""),
                status=json.loads(o["fields"]).get("status", ""),
                event_id=o["event_id"],
                version=o["version"],
            )
            for o in conn.execute(
                "SELECT * FROM observation WHERE execution_id = ? ORDER BY seq", (eid,)
            )
        )
        return Execution(
            run_id=self._run_id_of(row["run_key"]),
            run_key=row["run_key"],
            execution_id=eid,
            ordinal=row["ordinal"],
            mode=row["mode"],
            request_id=row["request_id"] or "",
            trace_id=row["trace_id"] or "",
            span_id=row["span_id"] or "",
            planner=row["planner"],
            session_ref=self._session_of(row["run_key"]),
            started_at=_required(row["started_at"]),
            ended_at=_parse(row["ended_at"]) or _required(row["started_at"]),
            disposition=row["disposition"],
            result_status=row["result_status"],
            stop_reason=row["stop_reason"],
            error_code=row["error_code"],
            checkpoint_state=row["checkpoint_state"],
            checkpoint_seq=row["checkpoint_seq"],
            coverage=row["coverage"],
            trajectory=Trajectory(nodes, actions, events, calls, attempts, snapshots),
        )

    def _run_id_of(self, run_key: str) -> str:
        row = self._conn.execute(
            "SELECT run_id FROM run_index WHERE run_key = ?", (run_key,)
        ).fetchone()
        return row["run_id"] if row else ""

    def _session_of(self, run_key: str) -> str | None:
        row = self._conn.execute(
            "SELECT session_ref FROM run_index WHERE run_key = ?", (run_key,)
        ).fetchone()
        return row["session_ref"] if row else None

    def usage(self, execution_id: str) -> ExecutionUsage | None:
        """去重后的用量。直接用视图，绝不与 action JOIN 求和。"""

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM execution_usage WHERE execution_id = ?", (execution_id,)
            ).fetchone()
            if row is None:
                return None
            return ExecutionUsage(
                model_calls=0,
                model_attempts=int(row["attempts"] or 0),
                known_usd_micros=int(row["known_usd_micros"] or 0),
                unknown_cost_attempts=int(row["unknown_cost_attempts"] or 0),
                known_input_tokens=int(row["known_input_tokens"] or 0),
                known_output_tokens=int(row["known_output_tokens"] or 0),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _manifest_dict(manifest: SnapshotManifest) -> dict[str, object]:
    return {
        "version": manifest.version,
        "boundary": manifest.boundary,
        "exclusions": list(manifest.exclusions) if manifest.exclusions else None,
        "truncated": manifest.truncated,
        "compressed": manifest.compressed,
        "parts": [
            {
                "role": p.role,
                "kind": p.kind,
                "tag": p.tag,
                "action_id": p.action_id,
                "representation": p.representation,
            }
            for p in manifest.parts
        ],
    }


def _manifest_from(data: dict[str, Any]) -> SnapshotManifest:
    parts: list[dict[str, Any]] = data.get("parts") or []
    exclusions = data.get("exclusions")
    return SnapshotManifest(
        parts=tuple(
            ManifestPart(
                role=str(p.get("role", "")),
                kind=str(p.get("kind", "")),
                tag=str(p.get("tag", "")),
                action_id=str(p.get("action_id", "")),
                representation=str(p.get("representation", "")),
            )
            for p in parts
        ),
        version=int(data.get("version", 1) or 1),
        boundary=str(data.get("boundary", "gateway_input")),
        exclusions=tuple(exclusions) if isinstance(exclusions, list) else None,
        truncated=data.get("truncated"),
        compressed=data.get("compressed"),
    )
