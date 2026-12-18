"""Week 15: one trace per turn (OpenTelemetry): which step took how long, how many tokens it used, where it failed.

Read one: uv run python -m agent.tracing a3f9c2e10b7d      (the turn_id the user was given)
          uv run python -m agent.tracing                   (the latest)
On Cloud Run the spans go to Cloud Logging, not to the file (week 16, agent.cloud).

Split with the audit record (exercises 2.1): the trace says how a turn went, the audit record says what was said.
So the question, the SQL, the rows and the text of an error are NOT in the trace. They are in the audit record under
the same turn_id. A trace may be sent to a third party (LangSmith); the audit record stays in logs/audit.db or, on
Cloud Run, in our own Google project.

Without setup() every span is a no-op, so tests and scripts that do not ask for traces write nothing.
Attribute names follow OpenTelemetry's GenAI conventions, which are still marked "Development" and may be renamed.
"""
import json
import re
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from opentelemetry.trace import NoOpTracer, Span, StatusCode, Tracer

from agent import cloud

TRACE_FILE = Path("logs/traces.jsonl")
tracer: Tracer = NoOpTracer()


# ---------- writing ----------
class JsonLines(SpanExporter):
    """One finished span per line. A span is written when it ends, so a parent comes after its children."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()  # requests run in several threads

    def export(self, spans) -> SpanExportResult:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.writelines(json.dumps(as_dict(s)) + "\n" for s in spans)
        return SpanExportResult.SUCCESS


class CloudLines(SpanExporter):
    """One finished span per line of Cloud Logging. A failed step is marked ERROR there, so it can be searched."""

    def export(self, spans) -> SpanExportResult:
        for span in map(as_dict, spans):
            cloud.log_line("trace", span, severity="INFO" if span["ok"] else "ERROR")
        return SpanExportResult.SUCCESS


def as_dict(s: ReadableSpan) -> dict:
    return {
        "trace_id": f"{s.context.trace_id:032x}",
        "span_id": f"{s.context.span_id:016x}",
        "parent_id": f"{s.parent.span_id:016x}" if s.parent else None,
        "name": s.name,
        "start_ns": s.start_time,
        "end_ns": s.end_time,
        "ok": s.status.status_code is not StatusCode.ERROR,
        "attributes": dict(s.attributes or {}),
    }


def setup(path: Path = TRACE_FILE) -> None:
    """Once per process, by the program that wants traces (the API at start-up). A second call changes nothing.

    The provider is ours alone, not OpenTelemetry's global one. FastAPI and the MCP client write spans of their own to
    the global one (seen 12-16), and what those hold was never checked against the rules above.
    """
    global tracer
    if isinstance(tracer, NoOpTracer):
        tracer = new_tracer(CloudLines()) if cloud.on_cloud() else file_tracer(path)


def file_tracer(path: Path) -> Tracer:
    return new_tracer(JsonLines(path))


def new_tracer(exporter: SpanExporter) -> Tracer:
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # a failing write is logged, never raised
    return provider.get_tracer("agent")


@contextmanager
def step(name: str, **attributes) -> Iterator[Span]:
    """A span for one step. An exception marks it failed and goes on up.

    OpenTelemetry would also save the exception's message and stack trace. Both are switched off, because a message
    can quote the question, the SQL or a file path; only the type is kept.
    """
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as span:
        span.set_attributes({k.replace("__", "."): v for k, v in attributes.items()})
        try:
            yield span
        except Exception as e:
            fail(span, type(e).__name__)
            raise


def fail(span: Span, error_type: str) -> None:
    span.set_status(StatusCode.ERROR)
    span.set_attribute("error.type", error_type)


def tool_error_type(content: str, status: str) -> str | None:
    """None if the tool worked. A failed tool does not raise: the model gets the error as the tool's result, so the
    result is the only place to see it. ToolNode writes "Error: SomeError(...)"; our own tools return {"error": ...}."""
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        result = None
    if isinstance(result, dict):
        if result.get("blocked"):
            return "blocked"
        if "error" in result:
            return "tool_error"
    if status != "error":
        return None
    raised = re.match(r"Error: (\w+)\(", content)
    return raised[1] if raised else "tool_error"


# ---------- reading ----------
def load(turn_id: str | None = None, path: Path = TRACE_FILE) -> list[dict]:
    """The spans of the newest trace with this turn_id; None = the newest trace."""
    with path.open(encoding="utf-8") as f:
        spans = [json.loads(line) for line in f]
    # str(): before week 16 a turn_id was a number
    found = [s for s in spans if turn_id is None or str(s["attributes"].get("turn_id")) == str(turn_id)]
    if not found:
        raise KeyError(f"no trace for turn {turn_id} in {path}")
    return [s for s in spans if s["trace_id"] == found[-1]["trace_id"]]


def show(spans: list[dict]) -> str:
    """The trace as a tree. Columns: step, started at, took, attributes."""
    ids = {s["span_id"] for s in spans}
    zero = min(s["start_ns"] for s in spans)
    lines = [f"{'step':<34}{'start':>7}{'took':>8}"]

    def add(parent_id: str | None, depth: int) -> None:
        # A span whose parent never finished (the process was killed) is shown at the top, not lost.
        children = [s for s in spans if (s["parent_id"] if s["parent_id"] in ids else None) == parent_id]
        for s in sorted(children, key=lambda s: s["start_ns"]):
            notes = [] if s["ok"] else ["ERROR"]
            notes += [f"{key.removeprefix('gen_ai.')}={value}" for key, value in s["attributes"].items()]
            start, took = (s["start_ns"] - zero) / 1e9, (s["end_ns"] - s["start_ns"]) / 1e9
            lines.append(f"{'  ' * depth + s['name']:<34}{start:>6.1f}s{took:>7.1f}s  {' '.join(notes)}".rstrip())
            add(s["span_id"], depth + 1)

    add(None, 0)
    return "\n".join(lines)


if __name__ == "__main__":
    print(show(load(sys.argv[1] if len(sys.argv) > 1 else None)))
