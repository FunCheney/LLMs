"""Run with python3 verify.py. Uses synthetic, in-memory SQLite data only."""

import sqlite3
from pathlib import Path


def main() -> None:
    db = sqlite3.connect(":memory:")
    db.executescript(Path(__file__).with_name("schema.sql").read_text())
    db.executescript("""
        INSERT INTO run_index VALUES ('rk','owner-a','r1',NULL,'2026-01-01T00:00:00Z');
        INSERT INTO run_index VALUES ('rk2','owner-b','r1',NULL,'2026-01-01T00:00:00Z');
        INSERT INTO execution(execution_id,run_key,ordinal,mode,trace_id,planner,started_at,
                              disposition,coverage) VALUES
        ('e1','rk',1,'new','t1','plan_execute','2026-01-01T00:00:00Z','interrupted','partial'),
        ('e2','rk',2,'resume','t2','plan_execute','2026-01-01T00:03:00Z','returned','complete');
        INSERT INTO node(execution_id,node_id,position,phase,plan_step_id,batch_id,started_at)
        VALUES
        ('e1','n1',1,'next_action','A','b','2026-01-01T00:00:01Z'),
        ('e1','n2',2,'next_action','B','b','2026-01-01T00:00:02Z'),
        ('e2','n1',1,'next_action','A',NULL,'2026-01-01T00:03:01Z'),
        ('e2','n2',2,'compose',NULL,NULL,'2026-01-01T00:03:02Z');
        INSERT INTO action(execution_id,action_id,node_id,slot,tool,args_tag,status) VALUES
        ('e1','a2','n2',1,'fetch','y','ok'),('e1','a1','n1',1,'search','x','ok'),
        ('e2','a3','n1',1,'search','x','replayed');
        INSERT INTO observation(execution_id,seq,event_id,at,kind,node_id,fields) VALUES
        ('e1',1,'v1','2026-01-01T00:00:03Z','action.ended','n2','{"status":"ok"}'),
        ('e1',2,'v2','2026-01-01T00:00:04Z','action.ended','n1','{"status":"ok"}');
        INSERT INTO model_call VALUES ('e1','c1','n1','next_action',NULL,'ok'),
                                      ('e2','c2','n2','compose',NULL,'cache_hit');
        INSERT INTO context_snapshot(execution_id,snapshot_id,call_id,captured_at,input_tag,
                                     key_version,provenance,manifest) VALUES
        ('e1','s1','c1','2026-01-01T00:00:01Z','h1','k1','segments',
         '{"parts":[{"kind":"task","tag":"q"}]}'),
        ('e2','s2','c2','2026-01-01T00:03:02Z','h2','k1','messages','{"parts":[]}');
        INSERT INTO model_attempt(execution_id,call_id,attempt_no,provider,model,status,
                                  input_tokens,output_tokens,usage_source,cost_usd_micros) VALUES
        ('e1','c1',1,'p','fast','timeout',NULL,NULL,'unknown',NULL),
        ('e1','c1',2,'p','strong','ok',120,20,'reported',900);
    """)

    def rows(sql: str) -> list[tuple]:
        return db.execute(sql).fetchall()

    assert rows(
        "SELECT ordinal,tool,status FROM trajectory WHERE run_key='rk' "
        "ORDER BY ordinal,position,slot"
    ) == [(1, "search", "ok"), (1, "fetch", "ok"), (2, "search", "replayed"), (2, None, None)]
    assert rows("SELECT node_id FROM observation ORDER BY seq") == [("n2",), ("n1",)]
    assert rows("SELECT * FROM execution_usage ORDER BY execution_id") == [
        ("e1", 2, 900, 1, 120, 20, "partial"),
        ("e2", 0, 0, 0, None, None, "complete"),
    ]
    assert rows(
        "SELECT snapshot_id,count(attempt_no) FROM context_snapshot "
        "LEFT JOIN model_attempt USING(execution_id,call_id) GROUP BY snapshot_id "
        "ORDER BY snapshot_id"
    ) == [("s1", 2), ("s2", 0)]
    for statement in (
        "INSERT INTO observation SELECT * FROM observation WHERE seq=1",
        "UPDATE context_snapshot SET execution_id='e2' WHERE snapshot_id='s1'",
        "UPDATE run_index SET scope_id='owner-a' WHERE run_key='rk2'",
        "UPDATE model_attempt SET attempt_no=1 WHERE attempt_no=2",
    ):
        try:
            db.execute(statement)
        except sqlite3.IntegrityError:
            continue
        raise AssertionError(statement)
    document = Path(__file__).with_name("README.md").read_text()
    query = document.split("```sql\n", 1)[1].split("```", 1)[0]
    params = {"scope_id": "owner-a", "run_id": "r1"}
    result = db.execute(query, params).fetchall()
    assert len(result) == 4 and result[-1][-2:] == ("c2", "s2")
    assert not db.execute(query, dict(params, scope_id="owner-b")).fetchall()
    assert not rows("PRAGMA foreign_key_check")
    print("PASS: trajectory order, resume, cache, fallback, cost and integrity checks")
    db.close()


if __name__ == "__main__":
    main()
