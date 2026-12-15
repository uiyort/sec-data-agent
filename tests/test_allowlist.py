"""Week 9, 2.5: a tool that was not offered this turn must not run, even when the model calls it.

A fake model is needed: a real one cannot be made to call a tool it was not given. What is checked is the side
effect (was anything saved?), not the answer: a model can say "saved" when nothing was, and the other way round.
"""
import json

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from test_multiturn import USAGE, FakeModel

from agent import audit, graph_loop
from agent.memory import get_unit, save_unit_preference
from agent.sql_agent import executed_sql

SAVE = {"name": "save_unit_preference", "args": {"unit": "billions"}, "id": "c1"}
PING = {"name": "ping", "args": {}, "id": "c2"}


def ping() -> dict:
    """Say pong."""
    return {"pong": True}


def run(monkeypatch, calls: list[dict], tool_names: list[str] | None):
    """One turn in which the model makes these calls, then answers. Returns (result, store, model)."""
    model = FakeModel([AIMessage("", tool_calls=calls, usage_metadata=USAGE), AIMessage("done", usage_metadata=USAGE)])
    monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: model)
    store = InMemoryStore()
    tools = [StructuredTool.from_function(ping), StructuredTool.from_function(save_unit_preference)]
    graph = graph_loop.build_graph(tools, store=store)
    result = graph_loop.run_graph(graph, "q", None, tool_names, "u1")
    if "ask" in result:  # 4.3: saving needs a yes. Always given here, so that only the allowlist can stop a call
        result = graph_loop.resume_graph(graph, True, result["thread_id"], "u1")
    return result, store, model


def test_tool_not_offered_does_not_run(monkeypatch):
    result, store, _ = run(monkeypatch, [SAVE], ["ping"])
    assert get_unit(store, "u1") is None  # the side effect did not happen
    assert result["trace"]["tool_calls"][0]["result"]["blocked"] is True  # and the trace (so the audit) shows it


def test_model_is_told_and_can_go_on(monkeypatch):
    result, _, model = run(monkeypatch, [SAVE], ["ping"])
    reply = model.received[-1][-1]
    assert isinstance(reply, ToolMessage) and "not available" in reply.content
    assert result["text"] == "done"  # the turn was not cut off


def test_offered_tool_still_runs(monkeypatch):  # a guard that blocks everything would pass the tests above
    _, store, _ = run(monkeypatch, [SAVE], ["ping", "save_unit_preference"])
    assert get_unit(store, "u1") == "billions"


def test_none_means_every_tool(monkeypatch):
    _, store, _ = run(monkeypatch, [SAVE], None)
    assert get_unit(store, "u1") == "billions"


def test_one_blocked_call_does_not_block_the_other(monkeypatch):
    result, store, _ = run(monkeypatch, [SAVE, PING], ["ping"])
    assert get_unit(store, "u1") is None
    assert result["trace"]["tool_calls"][1]["result"] == {"pong": True}


def test_a_tool_that_does_not_exist_is_a_tool_error_not_a_crash(monkeypatch):
    result, _, _ = run(monkeypatch, [{"name": "drop_table", "args": {}, "id": "c1"}], None)
    assert result["text"] == "done"
    assert "error" in result["trace"]["tool_calls"][0]["result"]


def test_wrong_arguments_are_a_tool_error_not_a_crash(monkeypatch):
    result, _, _ = run(monkeypatch, [{"name": "save_unit_preference", "args": {"nope": 1}, "id": "c1"}], None)
    assert result["text"] == "done"
    assert "error" in result["trace"]["tool_calls"][0]["result"]


BLOCKED = {"name": "make_chart", "args": {"sql": "SELECT 1"}, "result": {"error": "not available", "blocked": True}}


def test_sql_of_a_blocked_call_is_not_shown_as_executed():
    ran = {"name": "run_sql", "args": {"sql": "SELECT 2"}, "result": {"rows": [[2]]}}
    no_sql = {"name": "run_sql", "args": {"nope": 1}, "result": {"error": "missing argument"}}
    assert executed_sql({"tool_calls": [BLOCKED, ran, no_sql]}) == ["SELECT 2"]


def test_replay_leaves_out_blocked_calls(tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "AUDIT_DB", tmp_path / "audit.db")
    db = tmp_path / "fsds.db"
    db.write_bytes(b"")
    monkeypatch.setattr(audit.sql_tool, "DB_PATH", db)
    result = {"text": "x", "trace": json.loads(json.dumps({"tool_calls": [BLOCKED]}))}
    record_id = audit.record("q", result, user_id=None, thread_id=None, rag=False, tools_offered=["run_sql"])
    assert audit.replay(record_id)["checks"] == []
