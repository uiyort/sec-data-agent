"""Week 8, 2.3: run_graph's multi-turn wiring (thread_id, trace per turn, tool choice per turn);
3.3: earlier turns are sent without their tool steps.

A fake model is needed here: these tests check what OUR code sends to the model, which must be the same on
every run (a real model would make the replies, and so the steps, differ). The fake records every message
list it receives; that record, not the answer text, is what the tests look at.
"""
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from agent import graph_loop

USAGE = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}


def echo(text: str) -> dict:
    """Return the text."""
    return {"text": text}


def shout(text: str) -> dict:
    """Return the text in capitals."""
    return {"text": text.upper()}


TOOLS = [StructuredTool.from_function(echo), StructuredTool.from_function(shout)]


class FakeModel:
    """Gives the scripted replies in order (a plain answer once they run out) and records what it was sent."""

    def __init__(self, replies: list[AIMessage] | None = None):
        self.replies = list(replies or [])
        self.received = []  # one list of messages per model call
        self.offered = []  # tool names per model call

    def bind_tools(self, tools):
        self.offered.append([t.name for t in tools])
        return self

    def invoke(self, messages):
        self.received.append(list(messages))
        return self.replies.pop(0) if self.replies else AIMessage("ok", usage_metadata=USAGE)


def fake_graph(monkeypatch, replies=None):
    model = FakeModel(replies)
    monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: model)
    return graph_loop.build_graph(TOOLS), model


def questions_sent(messages: list) -> list[str]:
    return [m.text for m in messages if isinstance(m, HumanMessage)]


def test_same_thread_sees_the_earlier_turn(monkeypatch):
    graph, model = fake_graph(monkeypatch)
    graph_loop.run_graph(graph, "Microsoft revenue?", thread_id="t1")
    graph_loop.run_graph(graph, "And Intuit?", thread_id="t1")
    assert questions_sent(model.received[-1]) == ["Microsoft revenue?", "And Intuit?"]


def test_other_thread_does_not_see_it(monkeypatch):  # user B must never get user A's history
    graph, model = fake_graph(monkeypatch)
    graph_loop.run_graph(graph, "A's secret question", thread_id="user-a")
    graph_loop.run_graph(graph, "And Intuit?", thread_id="user-b")
    assert questions_sent(model.received[-1]) == ["And Intuit?"]


def test_no_thread_id_starts_a_new_thread_every_time(monkeypatch):  # what the single-turn evals rely on
    graph, model = fake_graph(monkeypatch)
    graph_loop.run_graph(graph, "first")
    graph_loop.run_graph(graph, "second")
    assert questions_sent(model.received[-1]) == ["second"]


def test_trace_holds_only_this_turn(monkeypatch):
    turn_1 = [AIMessage("", tool_calls=[{"name": "echo", "args": {"text": "hi"}, "id": "c1"}], usage_metadata=USAGE),
              AIMessage("said hi", usage_metadata=USAGE)]
    graph, _ = fake_graph(monkeypatch, turn_1)
    first = graph_loop.run_graph(graph, "say hi", thread_id="t1")
    second = graph_loop.run_graph(graph, "thanks", thread_id="t1")
    assert len(first["trace"]["steps"]) == 2 and len(first["trace"]["tool_calls"]) == 1
    assert len(second["trace"]["steps"]) == 1  # only this turn's model call
    assert second["trace"]["tool_calls"] == []  # turn 1's echo call is history, not this turn's


def call(tool: str, text: str, call_id: str) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": tool, "args": {"text": text}, "id": call_id}], usage_metadata=USAGE)


def kinds(messages: list) -> list[str]:
    """Message types in order; an AIMessage that asks for tools is "call", one that answers is "answer"."""
    names = {HumanMessage: "question", ToolMessage: "result"}
    return [names.get(type(m)) or ("call" if m.tool_calls else "answer") for m in messages]


def test_earlier_turns_are_sent_without_tool_steps(monkeypatch):  # 3.3, design B
    graph, model = fake_graph(monkeypatch, [call("echo", "hi", "c1"), AIMessage("said hi", usage_metadata=USAGE)])
    graph_loop.run_graph(graph, "say hi", thread_id="t1")
    graph_loop.run_graph(graph, "thanks", thread_id="t1")
    assert kinds(model.received[-1]) == ["question", "answer", "question"]


def test_this_turn_keeps_its_tool_steps(monkeypatch):  # the model must see the result of the call it just made
    replies = [AIMessage("first answer", usage_metadata=USAGE), call("shout", "hi", "c2")]
    graph, model = fake_graph(monkeypatch, replies)
    graph_loop.run_graph(graph, "first", thread_id="t1")
    graph_loop.run_graph(graph, "shout hi", thread_id="t1")
    assert kinds(model.received[-1]) == ["question", "answer", "question", "call", "result"]


def test_saved_state_keeps_the_tool_steps(monkeypatch):  # only what is sent is cut; the checkpointer keeps all
    graph, _ = fake_graph(monkeypatch, [call("echo", "hi", "c1"), AIMessage("said hi", usage_metadata=USAGE)])
    graph_loop.run_graph(graph, "say hi", thread_id="t1")
    graph_loop.run_graph(graph, "thanks", thread_id="t1")
    saved = graph.get_state({"configurable": {"thread_id": "t1"}}).values["messages"]
    assert kinds(saved) == ["question", "call", "result", "answer", "question", "answer"]


def test_tool_choice_does_not_carry_over(monkeypatch):  # tool_names is saved in the state: None must reset it
    graph, model = fake_graph(monkeypatch)
    graph_loop.run_graph(graph, "first", thread_id="t1", tool_names=["echo"])
    graph_loop.run_graph(graph, "second", thread_id="t1")
    assert model.offered == [["echo"], ["echo", "shout"]]
