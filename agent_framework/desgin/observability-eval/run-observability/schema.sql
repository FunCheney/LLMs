-- SQLite reference model v1. Use a fresh database. No checkpoint or payload writes.
PRAGMA foreign_keys = ON;

CREATE TABLE run_index (
    run_key TEXT PRIMARY KEY NOT NULL, -- internal random id
    scope_id TEXT NOT NULL,            -- authenticated tenant + owner scope
    run_id TEXT NOT NULL,
    session_ref TEXT,
    created_at TEXT NOT NULL,
    UNIQUE(scope_id, run_id)
);

CREATE TABLE execution (
    execution_id TEXT PRIMARY KEY NOT NULL,
    run_key TEXT NOT NULL REFERENCES run_index,
    ordinal INTEGER NOT NULL CHECK(ordinal > 0),
    mode TEXT NOT NULL CHECK(mode IN ('new','resume')),
    request_id TEXT, trace_id TEXT, span_id TEXT,
    planner TEXT NOT NULL, asset_digest TEXT,
    started_at TEXT NOT NULL, ended_at TEXT,
    disposition TEXT NOT NULL CHECK(disposition IN
        ('active','returned','waiting_approval','cancelled','exception','interrupted')),
    result_status TEXT CHECK(result_status IN ('completed','partial','aborted','failed','pending')),
    stop_reason TEXT, error_code TEXT, checkpoint_state TEXT, checkpoint_seq INTEGER,
    coverage TEXT NOT NULL DEFAULT 'open' CHECK(coverage IN ('open','complete','partial','unknown')),
    UNIQUE(run_key, ordinal)
);
CREATE INDEX execution_trace ON execution(trace_id,span_id);

-- Immutable, sanitized observations. Logical order is stored separately on node.
CREATE TABLE observation (
    execution_id TEXT NOT NULL REFERENCES execution,
    seq INTEGER NOT NULL CHECK(seq > 0),
    event_id TEXT NOT NULL UNIQUE,
    version INTEGER NOT NULL DEFAULT 1,
    at TEXT NOT NULL, kind TEXT NOT NULL,
    node_id TEXT, span_id TEXT, fields TEXT NOT NULL CHECK(json_valid(fields)),
    PRIMARY KEY(execution_id,seq)
);

CREATE TABLE node (
    execution_id TEXT NOT NULL REFERENCES execution,
    node_id TEXT NOT NULL, position INTEGER NOT NULL CHECK(position > 0),
    phase TEXT NOT NULL CHECK(phase IN ('propose_plan','next_action','replan','compose','custom')),
    plan_revision INTEGER, plan_step_id TEXT, turn INTEGER, batch_id TEXT,
    decision TEXT, plan_digest TEXT, span_id TEXT, error_code TEXT,
    started_at TEXT NOT NULL, ended_at TEXT,
    PRIMARY KEY(execution_id,node_id), UNIQUE(execution_id,position)
);

CREATE TABLE action (
    execution_id TEXT NOT NULL, action_id TEXT NOT NULL, node_id TEXT NOT NULL,
    slot INTEGER NOT NULL CHECK(slot > 0), checkpoint_step_id TEXT, checkpoint_attempt INTEGER,
    tool TEXT NOT NULL, args_tag TEXT, status TEXT NOT NULL CHECK(status IN
        ('selected','waiting_approval','replayed','running','ok','denied','error','interrupted','skipped')),
    code TEXT, span_id TEXT, observation_tag TEXT, started_at TEXT, ended_at TEXT,
    PRIMARY KEY(execution_id,action_id), UNIQUE(execution_id,node_id,slot),
    FOREIGN KEY(execution_id,node_id) REFERENCES node
);

CREATE TABLE model_call (
    execution_id TEXT NOT NULL, call_id TEXT NOT NULL, node_id TEXT,
    purpose TEXT NOT NULL, requested_model TEXT, status TEXT NOT NULL,
    PRIMARY KEY(execution_id,call_id),
    FOREIGN KEY(execution_id,node_id) REFERENCES node
);
CREATE TABLE context_snapshot (
    execution_id TEXT NOT NULL, snapshot_id TEXT NOT NULL, call_id TEXT NOT NULL,
    captured_at TEXT NOT NULL, input_tag TEXT NOT NULL, key_version TEXT NOT NULL,
    provenance TEXT NOT NULL CHECK(provenance IN ('messages','segments','allocated')),
    prompt_ref TEXT, tools_tag TEXT, estimated_tokens INTEGER CHECK(estimated_tokens >= 0),
    manifest TEXT NOT NULL CHECK(json_valid(manifest)), artifact_ref TEXT,
    PRIMARY KEY(execution_id,snapshot_id), UNIQUE(execution_id,call_id),
    FOREIGN KEY(execution_id,call_id) REFERENCES model_call
);
CREATE TABLE model_attempt (
    execution_id TEXT NOT NULL, call_id TEXT NOT NULL, attempt_no INTEGER NOT NULL CHECK(attempt_no > 0),
    provider TEXT NOT NULL, model TEXT NOT NULL, span_id TEXT,
    status TEXT NOT NULL, error_code TEXT, latency_ms REAL CHECK(latency_ms >= 0),
    input_tokens INTEGER CHECK(input_tokens >= 0), output_tokens INTEGER CHECK(output_tokens >= 0),
    usage_source TEXT NOT NULL CHECK(usage_source IN ('reported','estimated','unknown')),
    cost_usd_micros INTEGER CHECK(cost_usd_micros >= 0), pricing_ref TEXT,
    PRIMARY KEY(execution_id,call_id,attempt_no),
    FOREIGN KEY(execution_id,call_id) REFERENCES model_call
);

-- Never sum usage after joining actions to attempts. Cache hits have zero attempts.
CREATE VIEW execution_usage AS
SELECT e.execution_id, count(a.attempt_no) AS attempts,
       coalesce(sum(a.cost_usd_micros),0) AS known_usd_micros,
       count(a.attempt_no)-count(a.cost_usd_micros) AS unknown_cost_attempts,
       sum(a.input_tokens) AS known_input_tokens, sum(a.output_tokens) AS known_output_tokens,
       e.coverage
FROM execution e LEFT JOIN model_attempt a USING(execution_id)
GROUP BY e.execution_id,e.coverage;

CREATE VIEW trajectory AS
SELECT e.run_key,e.ordinal,n.execution_id,n.position,n.phase,n.node_id,n.plan_step_id,
       n.decision,a.slot,a.action_id,a.tool,a.args_tag,a.status,a.code
FROM execution e JOIN node n USING(execution_id)
LEFT JOIN action a USING(execution_id,node_id);
