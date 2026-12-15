"""build_trace on hand-made histories: no model call, so no mock is needed."""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph_loop import build_trace

USAGE = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}


def history(finished: bool) -> list:
    """Question, one SQL call that ran, then a second call. A finished run ends with an answer;
    a run stopped at the step limit ends right after the model asked for the second call."""
    messages = [
        HumanMessage("Apple net income?"),
        AIMessage("", tool_calls=[{"name": "run_sql", "args": {"sql": "SELECT 1"}, "id": "c1"}], usage_metadata=USAGE),
        ToolMessage('{"rows": []}', tool_call_id="c1"),
        AIMessage("", tool_calls=[{"name": "run_sql", "args": {"sql": "SELECT 2"}, "id": "c2"}], usage_metadata=USAGE),
    ]
    if finished:
        messages += [ToolMessage('{"rows": []}', tool_call_id="c2"), AIMessage("Not found.", usage_metadata=USAGE)]
    return messages


def test_partial_trace_keeps_steps_and_marks_the_call_that_never_ran():
    trace = build_trace(history(finished=False), partial=True)
    assert len(trace["steps"]) == 2  # both model calls count toward cost, even though the run failed
    assert [c["result"] for c in trace["tool_calls"]] == [{"rows": []}, None]


def test_finished_trace_still_fails_loudly_on_an_unmatched_call():
    build_trace(history(finished=True))  # every call matched: fine
    with pytest.raises(KeyError):
        build_trace(history(finished=False))  # partial=False: an unmatched call is a bug
