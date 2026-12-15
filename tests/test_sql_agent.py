import pytest

from agent.sql_agent import executed_sql, pick, wants_chart, with_sql

TRACE = {
    "steps": [],
    "tool_calls": [
        {"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": {"columns": ["1"], "rows": [[1]], "truncated": False}},
        {"name": "run_sql", "args": {"sql": "SELECT 2"}, "result": {"error": "no such column: x"}},
    ],
}


def test_executed_sql_lists_only_what_ran():
    """Week 11 warm-up: an {"error"} result never ran, so it is not under "SQL executed".
    The user sees only what ran; what was tried stays in the trace and the audit record."""
    assert executed_sql(TRACE) == ["SELECT 1"]


def test_a_write_the_server_rejected_is_not_listed_as_executed():
    trace = {"tool_calls": [
        {"name": "run_sql", "args": {"sql": "DELETE FROM financials"},
         "result": {"error": "Only read-only queries are allowed: write one SELECT (or WITH ... SELECT) statement."}},
        {"name": "run_sql", "args": {"sql": "SELECT 1"}, "result": {"columns": ["1"], "rows": [[1]], "truncated": False}},
    ]}
    assert executed_sql(trace) == ["SELECT 1"]


def test_with_sql_appends_each_statement():
    assert with_sql("Answer.", ["SELECT 1", "SELECT 2"]) == "Answer.\n\nSQL executed:\n1. SELECT 1\n2. SELECT 2"


def test_with_sql_says_when_nothing_ran():  # e.g. an answer from memory: the user must be able to tell
    assert with_sql("Answer.", []) == "Answer.\n\n(No SQL was run.)"


@pytest.mark.parametrize(
    ("question", "chart"),
    [
        ("Draw a bar chart comparing the net income of Cintas and Paychex.", True),
        ("Plot Intuit's revenue for every fiscal year in the data.", True),
        ("Can you graph Paychex revenue?", True),
        ("Visualise the margins of three companies.", True),
        ("What was Intuit's net income in fiscal year 2026?", False),
        ("Which paragraph of the 10-K mentions revenue?", False),  # "graph" inside a word does not count
        ("Show me a picture of Intuit's revenue.", False),  # a known miss: no chart word
    ],
)
def test_wants_chart(question, chart):
    assert wants_chart(question) is chart


@pytest.mark.parametrize("rag", [False, True])
def test_chart_tool_only_when_asked(rag):
    def names(question):
        return [t.name for t in pick(question, rag)[1]]
    assert "make_chart" in names("Plot Intuit's revenue.")
    assert "make_chart" not in names("What was Intuit's revenue?")
    assert "run_sql" in names("What was Intuit's revenue?")
