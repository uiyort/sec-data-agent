"""Week 8, 4.2: long-term memory (agent.memory) wired into the graph. Same fake model as test_multiturn, for the
same reason: these tests check what our code saves and sends, which must not depend on what a real model says.
Whether the real model saves at the right moments is the eval's job (evals/run_memory_eval.py).
"""
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.store.memory import InMemoryStore
from test_multiturn import TOOLS, USAGE, FakeModel

from agent import graph_loop
from agent.memory import forget, get_unit, save_unit_preference

SAVE = StructuredTool.from_function(save_unit_preference)


def memory_graph(monkeypatch, replies=None):
    model = FakeModel(replies)
    monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: model)
    store = InMemoryStore()
    return graph_loop.build_graph(TOOLS + [SAVE], "You answer questions.", store), model, store


def save_call(unit: str) -> AIMessage:
    call = {"name": "save_unit_preference", "args": {"unit": unit}, "id": "s1"}
    return AIMessage("", tool_calls=[call], usage_metadata=USAGE)


def turn(graph, question: str, thread_id: str, user_id: str | None = None) -> dict:
    """One turn of a user who says yes when asked (week 9, 4.3); what a no does is in test_confirm."""
    result = graph_loop.run_graph(graph, question, thread_id, user_id=user_id)
    return graph_loop.resume_graph(graph, True, thread_id, user_id) if "ask" in result else result


def system_sent(model: FakeModel) -> str:
    return model.received[-1][0].text


def test_tool_saves_under_the_user_not_the_thread(monkeypatch):
    graph, _, store = memory_graph(monkeypatch, [save_call("billions")])
    turn(graph, "Billions from now on.", "t1", "alice")
    assert get_unit(store, "alice") == "billions"
    assert store.search(("preferences",)) and get_unit(store, "t1") is None


def test_new_thread_of_the_same_user_gets_the_preference(monkeypatch):
    graph, model, _ = memory_graph(monkeypatch, [save_call("billions")])
    turn(graph, "Billions from now on.", "t1", "alice")
    turn(graph, "Microsoft revenue?", "t2", "alice")
    assert "in billions" in system_sent(model)


def test_other_user_does_not_get_it(monkeypatch):  # user B must never get user A's preference
    graph, model, _ = memory_graph(monkeypatch, [save_call("billions")])
    turn(graph, "Billions from now on.", "t1", "alice")
    turn(graph, "Microsoft revenue?", "t2", "bob")
    assert system_sent(model) == "You answer questions."


def test_no_user_id_no_memory(monkeypatch):  # how every single-question eval runs
    graph, model, store = memory_graph(monkeypatch, [save_call("billions")])
    turn(graph, "Billions from now on.", "t1")
    assert store.search(("preferences",)) == []
    turn(graph, "Microsoft revenue?", "t2")
    assert system_sent(model) == "You answer questions."


def test_forget_removes_it(monkeypatch):
    graph, model, store = memory_graph(monkeypatch, [save_call("billions")])
    turn(graph, "Billions from now on.", "t1", "alice")
    forget(store, "alice")
    turn(graph, "Microsoft revenue?", "t2", "alice")
    assert get_unit(store, "alice") is None and system_sent(model) == "You answer questions."


def test_full_adds_nothing(monkeypatch):  # "full" is the default: saved, but no extra prompt line
    graph, model, store = memory_graph(monkeypatch, [save_call("full")])
    turn(graph, "Full numbers again, from now on.", "t1", "alice")
    assert get_unit(store, "alice") == "full" and system_sent(model) == "You answer questions."
