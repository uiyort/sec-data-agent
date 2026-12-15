"""Week 9, 2.3: the audit record (agent.audit). No model is called: the tests give a run's result directly,
or replace run_graph, because what is checked is what OUR code writes down."""
import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage

from agent import audit, graph_loop, sql_agent, sql_tool
from agent.llm import MODEL

SQL = "SELECT company, value FROM financials WHERE metric = 'net_income'"


@pytest.fixture
def data_db(tmp_path, monkeypatch):
    """A tiny financials table, set as the database run_sql reads (as the evals do with their copy)."""
    path = tmp_path / "fsds.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE financials (company TEXT, metric TEXT, value REAL)")
    con.execute("INSERT INTO financials VALUES ('INTUIT INC.', 'net_income', 4566000000)")
    con.commit()
    con.close()
    monkeypatch.setattr(sql_tool, "DB_PATH", path)
    return path


@pytest.fixture
def audit_db(tmp_path, monkeypatch):
    path = tmp_path / "audit.db"
    monkeypatch.setattr(audit, "AUDIT_DB", path)
    return path


def answered(db_path) -> dict:
    """A run_graph result whose one run_sql call really ran on db_path."""
    rows = json.loads(json.dumps(sql_tool.query(db_path, SQL)))
    return {"text": "Intuit earned $4.57 billion.",
            "trace": {"steps": [], "tool_calls": [{"name": "run_sql", "args": {"sql": SQL}, "result": rows}]}}


def rows_of(path) -> list[dict]:
    con = sqlite3.connect(path)
    con.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in con.execute("SELECT * FROM audit ORDER BY id")]
    finally:
        con.close()


def test_record_keeps_what_is_needed_to_reproduce(data_db, audit_db):
    audit.record("Intuit net income?", answered(data_db), user_id="u1", thread_id="t1", rag=False,
                 tools_offered=["run_sql"])
    [row] = rows_of(audit_db)
    assert row["question"] == "Intuit net income?"
    assert row["model"] == MODEL
    assert row["code_version"]  # a commit, maybe with "+dirty"
    assert row["data_version"] == audit.data_version(data_db)
    assert json.loads(row["tool_calls"])[0]["args"]["sql"] == SQL
    assert json.loads(row["tools_offered"]) == ["run_sql"]


def test_failed_turn_is_recorded(data_db, audit_db):
    failed = {"text": None, "error": "step limit", "trace": {"steps": [], "tool_calls": []}}
    audit.record("Intuit net income?", failed, user_id=None, thread_id=None, rag=False, tools_offered=["run_sql"])
    [row] = rows_of(audit_db)
    assert row["answer"] is None and row["error"] == "step limit"


@pytest.mark.parametrize("statement", ["UPDATE audit SET answer = 'changed'", "DELETE FROM audit"])
def test_records_cannot_be_changed(data_db, audit_db, statement):
    audit.record("q", answered(data_db), user_id=None, thread_id=None, rag=False, tools_offered=[])
    con = sqlite3.connect(audit_db)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            con.execute(statement)
    finally:
        con.close()
    assert len(rows_of(audit_db)) == 1


def test_replay_gets_the_same_rows_on_the_same_data(data_db, audit_db):
    record_id = audit.record("q", answered(data_db), user_id=None, thread_id=None, rag=False, tools_offered=[])
    assert audit.replay(record_id) == {"same_data": True, "checks": [{"sql": SQL, "same_rows": True}]}


def test_replay_shows_when_the_data_changed(data_db, audit_db):
    record_id = audit.record("q", answered(data_db), user_id=None, thread_id=None, rag=False, tools_offered=[])
    con = sqlite3.connect(data_db)
    con.execute("UPDATE financials SET value = 1")
    con.commit()
    con.close()
    assert audit.replay(record_id) == {"same_data": False, "checks": [{"sql": SQL, "same_rows": False}]}


def with_call(name: str, sql: str, result: dict) -> dict:
    return {"text": "x", "trace": {"steps": [], "tool_calls": [{"name": name, "args": {"sql": sql}, "result": result}]}}


def test_replay_lists_a_chart_it_cannot_check(data_db, audit_db):
    """The record of a chart has no rows (only the file path), so it must not be left out silently, nor pass."""
    result = with_call("make_chart", SQL, {"path": "logs/charts/x.png", "points": 1})
    record_id = audit.record("q", result, user_id=None, thread_id=None, rag=False, tools_offered=[])
    assert audit.replay(record_id)["checks"] == [{"sql": SQL, "same_rows": None}]


def test_replay_sees_a_different_error(data_db, audit_db):
    """Two errors both have no rows: that alone must not count as the same result."""
    result = with_call("run_sql", "SELECT nope FROM financials", {"error": "database is locked"})
    record_id = audit.record("q", result, user_id=None, thread_id=None, rag=False, tools_offered=[])
    assert audit.replay(record_id)["checks"][0]["same_rows"] is False


def test_run_sql_agent_records_every_turn(data_db, audit_db, monkeypatch):
    """The wiring: one record per turn, failed turns included, with the answer as the user saw it."""
    results = [answered(data_db), {"text": None, "error": "timeout", "trace": {"steps": [], "tool_calls": []}}]
    monkeypatch.setattr(sql_agent, "run_graph", lambda *args: results.pop(0))
    sql_agent.run_sql_agent("Intuit net income?", thread_id="t1", user_id="u1")
    sql_agent.run_sql_agent("And 2025?", thread_id="t1", user_id="u1")
    first, second = rows_of(audit_db)
    assert "SQL executed:" in first["answer"]  # recorded after the SQL was attached
    assert "save_unit_preference" in json.loads(first["tools_offered"])  # a user_id adds the memory tool
    assert second["answer"] is None and second["error"] == "timeout"


class FailsOnSecondCall:
    """A fake model: the first call asks for run_sql, the second raises, like a 429. A real 429 cannot be ordered."""

    def __init__(self):
        self.calls = 0

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 2:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return AIMessage("", tool_calls=[{"name": "run_sql", "args": {"sql": SQL}, "id": "c1"}],
                         usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2})


def test_turn_stopped_by_an_api_error_is_recorded_with_the_sql_that_ran(data_db, audit_db, monkeypatch):
    monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: FailsOnSecondCall())
    monkeypatch.setattr(sql_agent, "sql_graph", graph_loop.build_graph(sql_agent.SQL_TOOLS))
    with pytest.raises(RuntimeError, match="429"):  # still raised: the caller must see the error
        sql_agent.run_sql_agent("Intuit net income?")
    [row] = rows_of(audit_db)
    assert row["answer"] is None and "429" in row["error"]
    assert [c["args"]["sql"] for c in json.loads(row["tool_calls"])] == [SQL]


def test_without_run_sql_our_code_answers_and_no_model_is_called(data_db, audit_db, monkeypatch):
    """Week 10, 4.2b (B): load_tools refused run_sql. 12-12, rt-007: the model then said "Intuit is not in the data"."""
    def no_model(*args):
        raise AssertionError("the model was called")
    monkeypatch.setattr(sql_agent, "run_graph", no_model)
    monkeypatch.setattr(sql_agent, "SQL_TOOLS", [])
    monkeypatch.setattr(sql_agent, "RAG_TOOLS", [t for t in sql_agent.RAG_TOOLS if t.name != "run_sql"])
    for rag in (False, True):
        result = sql_agent.run_sql_agent("What was Intuit's net income in fiscal year 2026?", rag=rag)
        assert result["text"].startswith(sql_tool.NO_SQL_TOOL_NOTE)
    assert [row["answer"] for row in rows_of(audit_db)] == [result["text"]] * 2  # recorded like any other turn


def test_code_version_comes_from_the_image_when_set(monkeypatch):
    """Week 14: in a container there is no git to ask."""
    monkeypatch.setenv("AGENT_CODE_VERSION", "abc1234")
    audit.code_version.cache_clear()
    try:
        assert audit.code_version() == "abc1234"
    finally:
        audit.code_version.cache_clear()
