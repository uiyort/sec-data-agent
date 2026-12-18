"""Week 16, 2.1: on Cloud Run the audit record and the trace are JSON lines on stdout; elsewhere they are files.
No model is called."""
import json
import sqlite3

import pytest

from agent import audit, sql_tool, tracing
from agent.tracing import setup  # conftest replaces tracing.setup

RESULT = {"text": "净利润是 $93.7 billion", "trace": {"steps": [], "tool_calls": [
    {"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": {"rows": [[93736000000.0, 9007199254740993]]}}]}}
WHO = {"user_id": "alice", "thread_id": "t1", "rag": False, "tools_offered": ["run_sql"]}


@pytest.fixture(autouse=True)
def files(tmp_path, monkeypatch):
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setattr(audit, "AUDIT_DB", tmp_path / "audit.db")
    monkeypatch.setattr(sql_tool, "DB_PATH", tmp_path / "fsds.db")
    sql_tool.DB_PATH.write_bytes(b"")  # only its hash is read


def saved_rows() -> list[dict]:
    con = sqlite3.connect(audit.AUDIT_DB)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM audit")]
    finally:
        con.close()


def test_cloud_record_is_one_line_with_the_same_fields_as_the_file(monkeypatch, capsys):
    audit.record("Apple\nnet income?", RESULT, **WHO)
    [in_file] = saved_rows()
    audit.AUDIT_DB.unlink()

    monkeypatch.setenv("K_SERVICE", "data-agent")
    turn_id = audit.record("Apple\nnet income?", RESULT, **WHO)
    [line] = capsys.readouterr().out.splitlines()  # the question has a line break, the record must not
    on_cloud = json.loads(line)
    assert (on_cloud.pop("kind"), on_cloud.pop("severity")) == ("audit", "INFO")
    assert on_cloud["turn_id"] == turn_id
    differ = {"id", "turn_id", "ts"}
    assert {k: v for k, v in on_cloud.items() if k not in differ} == {k: v for k, v in in_file.items() if k not in differ}
    assert not audit.AUDIT_DB.exists()


def test_rows_are_kept_as_text(monkeypatch, capsys):
    """Cloud Logging stores JSON numbers as doubles, which would change the last digits of a large one."""
    monkeypatch.setenv("K_SERVICE", "data-agent")
    audit.record("q", RESULT, **WHO)
    tool_calls = json.loads(capsys.readouterr().out)["tool_calls"]
    assert isinstance(tool_calls, str) and "9007199254740993" in tool_calls


def test_two_records_never_share_a_turn_id():
    assert len({audit.record("q", RESULT, **WHO) for _ in range(20)}) == 20


def test_a_file_from_before_week_16_still_works():
    con = sqlite3.connect(audit.AUDIT_DB)
    con.executescript(audit.SCHEMA.replace("TEXT NOT NULL,     -- JSON list from", "TEXT NOT NULL -- JSON list from")
                      .replace("    turn_id       TEXT               -- given", "    -- given"))
    assert "turn_id" not in [c[1] for c in con.execute("PRAGMA table_info(audit)")]
    con.execute("INSERT INTO audit (ts, question, model, code_version, data_version, rag, tools_offered, tool_calls)"
                " VALUES ('', 'old', '', '', '', 0, '[]', '[]')")
    con.commit()
    con.close()
    new = audit.record("new", RESULT, **WHO)
    assert audit.replay("1")["checks"] == []  # the old one, by the number its user was given
    assert len(audit.replay(new)["checks"]) == 1
    assert [r["question"] for r in saved_rows()] == ["old", "new"]


@pytest.mark.parametrize("cloud", [True, False])
def test_setup_sends_spans_to_the_right_place(monkeypatch, capsys, tmp_path, cloud):
    if cloud:
        monkeypatch.setenv("K_SERVICE", "data-agent")
    monkeypatch.setattr(tracing, "tracer", tracing.NoOpTracer())
    path = tmp_path / "traces.jsonl"
    setup(path)
    with tracing.step("good", turn_id="t7"):
        pass
    with pytest.raises(KeyError), tracing.step("bad"):
        raise KeyError
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert path.exists() is not cloud
    if cloud:
        assert [(s["kind"], s["severity"], s["name"]) for s in lines] == [("trace", "INFO", "good"), ("trace", "ERROR", "bad")]
    else:
        assert lines == []
