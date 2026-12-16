"""Week 15: the trace of one request (agent.tracing), from POST /ask down to each model and tool call.

Same fake model as test_confirm: a tool that fails, a 429 and a full queue cannot be ordered from a real one.
Everything between the HTTP request and the model is our real code, and the spans go through the real file writer.
"""
import threading

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from test_multiturn import USAGE, FakeModel

from agent import api, audit, graph_loop, sql_agent, sql_tool, tracing

KEY, QUESTION, SQL = "secret-key-a", "What did Acme earn?", "SELECT value FROM financials WHERE company = 'ACME'"
ROW = "row-from-the-database"


@pytest.fixture
def trace_file(tmp_path, monkeypatch):
    path = tmp_path / "traces.jsonl"
    monkeypatch.setattr(tracing, "tracer", tracing.file_tracer(path))
    return path


@pytest.fixture
def ask(tmp_path, monkeypatch):
    """ask(tool, model) sends one question over HTTP. The model calls run_sql once, then answers."""
    monkeypatch.setenv("AGENT_API_KEYS", f"{KEY}:alice")
    monkeypatch.setattr(audit, "AUDIT_DB", tmp_path / "audit.db")
    db = tmp_path / "fsds.db"
    db.write_bytes(b"")  # only its hash is read (audit.data_version)
    monkeypatch.setattr(sql_tool, "DB_PATH", db)

    def send(tool=lambda sql: {"rows": [[ROW]]}, model=None):
        call = AIMessage("", tool_calls=[{"name": "run_sql", "args": {"sql": SQL}, "id": "c1"}], usage_metadata=USAGE)
        fake = model or FakeModel([call, AIMessage("done", usage_metadata=USAGE)])
        monkeypatch.setattr(graph_loop, "make_chat_model", lambda name: fake)

        def run_sql(sql: str) -> dict:
            """Run SQL."""
            return tool(sql)
        monkeypatch.setattr(sql_agent, "sql_graph", graph_loop.build_graph([StructuredTool.from_function(run_sql)]))
        return TestClient(api.app).post("/ask", json={"question": QUESTION}, headers={"X-API-Key": KEY})
    return send


def by_name(path, turn_id=None) -> dict[str, list[dict]]:
    spans = {}
    for s in sorted(tracing.load(turn_id, path), key=lambda s: s["start_ns"]):
        spans.setdefault(s["name"], []).append(s)
    return spans


def test_one_request_is_one_tree_with_every_call(ask, trace_file):
    turn_id = ask().json()["turn_id"]
    spans = by_name(trace_file, turn_id)
    chat = f"chat {graph_loop.MODEL}"
    [root], [turn] = spans["POST /ask"], spans["invoke_agent"]
    assert root["parent_id"] is None and root["attributes"]["turn_id"] == turn_id
    assert turn["parent_id"] == root["span_id"] and spans["wait_for_slot"][0]["parent_id"] == root["span_id"]
    assert len(spans[chat]) == 2 and len(spans["execute_tool run_sql"]) == 1
    assert all(s["parent_id"] == turn["span_id"] for s in spans[chat] + spans["execute_tool run_sql"])
    assert spans[chat][0]["attributes"]["gen_ai.usage.input_tokens"] == USAGE["input_tokens"]
    assert all(s["ok"] for group in spans.values() for s in group)


def boom(sql):
    raise RuntimeError(f"cannot run {SQL}")


@pytest.mark.parametrize("tool", [lambda sql: {"rows": [[ROW]]}, lambda sql: {"error": f"near {SQL}"}, boom])
def test_no_key_question_sql_or_rows_in_the_trace(ask, trace_file, tool):
    assert ask(tool).status_code == 200
    text = trace_file.read_text(encoding="utf-8")
    assert not [secret for secret in (KEY, "Acme", "ACME", ROW, "done", "alice") if secret in text]


@pytest.mark.parametrize(("tool", "error_type"), [
    (lambda sql: {"error": "no such column"}, "tool_error"),
    (boom, "RuntimeError"),
])
def test_a_failed_tool_is_marked_though_the_user_gets_an_answer(ask, trace_file, tool, error_type):
    assert ask(tool).status_code == 200
    spans = by_name(trace_file)
    [failed] = spans["execute_tool run_sql"]
    assert not failed["ok"] and failed["attributes"]["error.type"] == error_type
    assert spans["POST /ask"][0]["ok"]


def test_the_exception_text_is_not_kept_on_the_span_either(monkeypatch):
    """JsonLines does not write events, but another exporter (LangSmith) would: OpenTelemetry puts the text there."""
    exporter, provider = InMemorySpanExporter(), TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "tracer", provider.get_tracer("test"))
    with pytest.raises(RuntimeError), tracing.step("x"):
        boom(SQL)
    [span] = exporter.get_finished_spans()
    assert SQL not in span.to_json() and span.attributes["error.type"] == "RuntimeError"


def test_a_bug_shows_where_it_happened_and_which_turn(ask, trace_file):
    class Broken(FakeModel):
        def invoke(self, messages):
            raise ZeroDivisionError(QUESTION)
    r = ask(model=Broken([]))
    assert r.status_code == 500
    spans = by_name(trace_file, r.json()["detail"]["turn_id"])
    types = {name: group[0]["attributes"].get("error.type") for name, group in spans.items()}
    assert types == {"POST /ask": "internal", "wait_for_slot": None, "invoke_agent": "ZeroDivisionError",
                     f"chat {graph_loop.MODEL}": "ZeroDivisionError"}


def test_timeout_is_marked(ask, trace_file, monkeypatch):
    monkeypatch.setattr(graph_loop, "TIMEOUT_SECONDS", -1)
    assert ask().status_code == 504
    spans = by_name(trace_file)
    assert spans["invoke_agent"][0]["attributes"]["error.type"] == "timeout"
    assert spans["POST /ask"][0]["attributes"]["http.response.status_code"] == 504


def test_waiting_too_long_is_marked(ask, trace_file, monkeypatch):
    full = threading.BoundedSemaphore(1)
    full.acquire()
    monkeypatch.setattr(api, "AGENT_SLOTS", full)
    monkeypatch.setattr(api, "MAX_WAIT_SECONDS", 0.01)
    assert ask().status_code == 503
    spans = by_name(trace_file)
    assert set(spans) == {"POST /ask", "wait_for_slot"}
    assert not spans["wait_for_slot"][0]["ok"]


def test_a_trace_that_cannot_be_written_does_not_stop_the_answer(ask, tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "tracer", tracing.file_tracer(tmp_path))  # a folder: open() fails
    assert ask().status_code == 200


def test_only_our_own_spans_are_written(ask, trace_file):
    """FastAPI and the MCP client write to OpenTelemetry's global provider; ours must not be that one."""
    ask()
    assert set(by_name(trace_file)) == {"POST /ask", "wait_for_slot", "invoke_agent", "execute_tool run_sql",
                                        f"chat {graph_loop.MODEL}"}
    assert not isinstance(trace.get_tracer_provider(), TracerProvider)


def test_without_setup_the_agent_still_answers(ask):
    assert ask().status_code == 200


def test_show_is_a_tree_and_keeps_a_span_whose_parent_is_missing():
    def s(span_id, parent_id, name, start, end, **attributes):
        return {"span_id": span_id, "parent_id": parent_id, "name": name, "start_ns": start * 10**9,
                "end_ns": end * 10**9, "ok": True, "attributes": attributes}
    lines = tracing.show([s("b", "a", "child", 1, 3), s("a", None, "root", 0, 4), s("c", "gone", "lost", 2, 3)]
                         ).splitlines()
    assert [line.split()[0] for line in lines[1:]] == ["root", "child", "lost"]
    assert lines[2].startswith("  child") and "1.0s" in lines[2] and "2.0s" in lines[2]
