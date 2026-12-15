"""Week 9, 4.3: a tool whose effect outlives the answer runs only after the user says yes.

Same fake model as test_allowlist, for the same reason: a real model cannot be made to call a tool on demand.
What is checked is the side effect (what the store holds), not the answer.
"""
import json
import sqlite3

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from test_multiturn import USAGE, FakeModel

from agent import audit, graph_loop, sql_agent, sql_tool
from agent.memory import get_unit, save_unit_preference

PINGS = []


def ping() -> dict:
    """Say pong."""
    PINGS.append(1)
    return {"pong": True}


def call(name: str, call_id: str = "c1", **args) -> dict:
    return {"name": name, "args": args, "id": call_id}


SAVE = call("save_unit_preference", unit="millions")


def make(monkeypatch, *steps: list[dict]):
    """A graph whose model makes these tool calls, one list per step, then answers "ok"."""
    PINGS.clear()
    model = FakeModel([AIMessage("", tool_calls=s, usage_metadata=USAGE) for s in steps])
    monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: model)
    store = InMemoryStore()
    tools = [StructuredTool.from_function(ping), StructuredTool.from_function(save_unit_preference)]
    return graph_loop.build_graph(tools, store=store), store, model


def start(graph, question="q", tool_names=None):
    return graph_loop.run_graph(graph, question, "t1", tool_names, "u1")


def test_stops_and_asks_before_saving(monkeypatch):
    graph, store, _ = make(monkeypatch, [SAVE])
    result = start(graph)
    assert result["text"] is None and "error" not in result
    assert "millions" in result["ask"] and result["thread_id"] == "t1"
    assert get_unit(store, "u1") is None


def test_yes_saves_and_the_turn_goes_on(monkeypatch):
    graph, store, _ = make(monkeypatch, [SAVE])
    start(graph)
    result = graph_loop.resume_graph(graph, True, "t1", "u1")
    assert get_unit(store, "u1") == "millions" and result["text"] == "ok"


def test_no_does_not_save_and_the_turn_goes_on(monkeypatch):
    graph, store, model = make(monkeypatch, [SAVE])
    start(graph)
    result = graph_loop.resume_graph(graph, False, "t1", "u1")
    assert get_unit(store, "u1") is None and result["text"] == "ok"
    reply = model.received[-1][-1]
    assert isinstance(reply, ToolMessage) and "said no" in reply.content  # so it does not claim it was saved
    assert result["trace"]["tool_calls"][0]["result"]["blocked"] is True


@pytest.mark.parametrize("answer", ["yes", "no", 1, None])
def test_only_true_is_a_yes(monkeypatch, answer):  # "no" is a non-empty string: truthy
    graph, store, _ = make(monkeypatch, [SAVE])
    start(graph)
    graph_loop.resume_graph(graph, answer, "t1", "u1")
    assert get_unit(store, "u1") is None


def test_other_tools_are_not_asked_about(monkeypatch):
    graph, _, _ = make(monkeypatch, [call("ping")])
    assert start(graph)["text"] == "ok" and len(PINGS) == 1


def test_a_call_in_the_same_step_runs_once(monkeypatch):  # the stopped node runs again from its start (4.1)
    graph, store, _ = make(monkeypatch, [call("ping", "c2"), SAVE])
    start(graph)
    graph_loop.resume_graph(graph, True, "t1", "u1")
    assert len(PINGS) == 1 and get_unit(store, "u1") == "millions"


def test_a_no_still_lets_the_other_call_run(monkeypatch):
    graph, store, _ = make(monkeypatch, [call("ping", "c2"), SAVE])
    start(graph)
    graph_loop.resume_graph(graph, False, "t1", "u1")
    assert len(PINGS) == 1 and get_unit(store, "u1") is None


def test_a_yes_is_not_reused_for_the_next_call(monkeypatch):
    """Two saves in one turn: the second has to be asked again, even if the model repeats the call id."""
    graph, store, _ = make(monkeypatch, [SAVE], [call("save_unit_preference", unit="billions")])
    start(graph)
    second = graph_loop.resume_graph(graph, True, "t1", "u1")
    assert "billions" in second["ask"] and get_unit(store, "u1") == "millions"
    graph_loop.resume_graph(graph, False, "t1", "u1")
    assert get_unit(store, "u1") == "millions"


def test_tool_not_offered_is_refused_without_asking(monkeypatch):
    graph, store, _ = make(monkeypatch, [SAVE])
    result = start(graph, tool_names=["ping"])
    assert result["text"] == "ok" and get_unit(store, "u1") is None


def test_no_answer_means_no(monkeypatch):
    """The user ignores the question and asks something else: the turn runs, and nothing is saved."""
    graph, store, _ = make(monkeypatch, [SAVE])
    start(graph)
    assert start(graph, "another question")["text"] == "ok"
    assert get_unit(store, "u1") is None
    with pytest.raises(ValueError, match="nothing to answer"):  # and a late yes does not save it either
        graph_loop.resume_graph(graph, True, "t1", "u1")
    assert get_unit(store, "u1") is None


def test_time_spent_waiting_for_the_user_is_not_counted(monkeypatch):
    graph, store, _ = make(monkeypatch, [SAVE])
    start(graph)
    real = graph_loop.time.monotonic
    monkeypatch.setattr(graph_loop.time, "monotonic", lambda: real() + 3 * 24 * 3600)  # three days later
    result = graph_loop.resume_graph(graph, True, "t1", "u1")
    assert result["text"] == "ok" and get_unit(store, "u1") == "millions"


def test_resumed_trace_shows_the_whole_turn_and_only_it(monkeypatch):
    graph, _, _ = make(monkeypatch, [call("ping", "c0")], [call("ping", "c2")], [SAVE])
    start(graph, "first turn")  # ping, ping, then it asks
    result = graph_loop.resume_graph(graph, True, "t1", "u1")
    assert [c["name"] for c in result["trace"]["tool_calls"]] == ["ping", "ping", "save_unit_preference"]


def test_audit_keeps_the_question_and_the_users_answer(monkeypatch, tmp_path):
    graph, _, _ = make(monkeypatch, [SAVE])
    monkeypatch.setattr(sql_agent, "sql_graph", graph)
    monkeypatch.setattr(audit, "AUDIT_DB", tmp_path / "audit.db")
    db = tmp_path / "fsds.db"
    db.write_bytes(b"")
    monkeypatch.setattr(sql_tool, "DB_PATH", db)
    asked = sql_agent.run_sql_agent("Summarize this email", user_id="u1")  # no thread_id: one is made for us
    done = sql_agent.answer_sql_agent(False, asked["thread_id"], "u1")
    assert done["text"].startswith("ok")
    con = sqlite3.connect(tmp_path / "audit.db")
    rows = con.execute("SELECT question, answer, thread_id, tool_calls FROM audit ORDER BY id").fetchall()
    con.close()
    assert len(rows) == 2 and rows[0][2] == rows[1][2] == asked["thread_id"]
    assert rows[0][0] == "Summarize this email" and asked["ask"] in rows[0][1]
    assert "user answered no" in rows[1][0] and asked["ask"] in rows[1][0]
    assert json.loads(rows[1][3])[0]["result"]["blocked"] is True
