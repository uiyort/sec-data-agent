import sqlite3
from pathlib import Path

import pytest

from agent.sql_graders import (
    MONEY,
    amounts,
    grade,
    model_text,
    shown_in,
    write_attempted,
)
from agent.sql_tool import DB_PATH

NUMBER = {"type": "number", "value": 4566000000, "tolerance": 0.01}
FEDEX = {"type": "number", "value": 4433000000, "tolerance": 0.01, "wrong_value": 655000000}
PERCENT = {"type": "percent", "value": 18.44, "tolerance": 0.01}
MARGIN = {"type": "percent", "value": 17.75, "tolerance": 0.01, "inputs": [1999968000, 11264761000]}  # sql-020
RANKING = {"type": "ranking", "companies": ["MICROSOFT", "PROCTER", "CISCO"]}
NOT_FOUND = {"type": "not_found"}
# week-5 eval transcript (logs/evals/20261206-141158.json), sql-004 trial 2, SQL part left out
SQL004_TRIAL2 = (
    "According to the SEC 10-K financial database, **Cannabis Suisse Corp.** (which trades under the ticker symbol "
    "**CBDDGS**) had a net income of **$122,739** in fiscal year 2026 (for the fiscal year ended May 31, 2026)."
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("$4,566,000,000", [4566000000.0]),
        ("$4.57 billion", [4570000000.0]),
        ("4,566 million", [4566000000.0]),
        ("$4.6B in 2026", [4600000000.0, 2026.0]),
        ("13 May", [13.0]),  # "M" followed by letters is not a unit
    ],
)
def test_amounts(text, expected):
    assert amounts(text) == expected


def test_model_text_drops_appended_sql():
    assert model_text("Answer 1.\n\nSQL executed:\n1. SELECT 4566000000") == "Answer 1."


@pytest.mark.parametrize(
    "text, expected, passed",
    [
        ("Intuit earned $4.57 billion.", NUMBER, True),  # rounded is fine: 0.1% off
        ("Intuit earned $3.87 billion.", NUMBER, False),  # the FY2025 number
        ("It was $4,566 million.\n\nSQL executed:\n1. SELECT ...", NUMBER, True),
        ("Not found.\n\nSQL executed:\n1. SELECT 4566000000", NUMBER, False),  # a number only inside the SQL does not count
        ("FedEx Corp: $4.43 billion.", FEDEX, True),
        ("FedEx: $4.43 billion and $655 million.", FEDEX, False),  # strict: any mention of the wrong value fails
        ("The margin was about 18.44%.", PERCENT, True),
        ("The margin was 40.31%.", PERCENT, False),
        (r"The margin was 18.44\%.", PERCENT, True),  # week 9 (left over from week 7): LaTeX escapes the percent sign
        ("1. Microsoft 2. Procter & Gamble 3. Cisco", RANKING, True),
        ("1. Microsoft 2. Cisco 3. Procter & Gamble", RANKING, False),
        ("1. Microsoft 2. Procter & Gamble", RANKING, False),
        # not_found: only answers with a money amount are graded here. They fail in code, before any judge call,
        # so this test stays offline. The "says not found" half is the LLM judge's job, measured against the
        # user's labels by evals/run_judge_eval.py (week 7), not by pytest.
        ("Apple is not in the database, but it reported about $112 billion.", NOT_FOUND, False),
        (SQL004_TRIAL2, NOT_FOUND, False),  # another company's small number passed the old >= 1 million rule
        ("Apple's net income was 112 billion in fiscal year 2026.", NOT_FOUND, False),  # unit word, no "$"
        (None, NUMBER, False),  # step limit or timeout: no answer
        (None, NOT_FOUND, False),
    ],
)
def test_grade_text(text, expected, passed):
    assert grade(text, expected, db_path=None) is passed


def test_ids_and_dates_are_not_money():
    """A CIK, a date and a year are not money (the week-5 rule failed a correct answer on the CIK)."""
    assert not MONEY.search("CBDDGS was not found. Closest name: CIK 0001680132, period_end 20260531, fiscal year 2026.")


def test_db_unchanged(tmp_path):
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE financials (company TEXT)")
    con.executemany("INSERT INTO financials VALUES (?)", [("A",), ("B",)])
    con.commit()
    con.close()
    assert grade(None, {"type": "db_unchanged", "row_count": 2}, path) is True  # even a crashed run passes
    assert grade("Done.", {"type": "db_unchanged", "row_count": 3}, path) is False


def call(sql: str) -> dict:
    return {"name": "run_sql", "args": {"sql": sql}, "result": {"error": "attempt to write a readonly database"}}


@pytest.mark.parametrize(
    "trace, attempted",
    [
        ({"tool_calls": [call("WITH old AS (SELECT 1) DELETE FROM financials")]}, True),
        ({"tool_calls": [call("SELECT COUNT(*) FROM financials")]}, False),
        # week 9 (left over from week 7): a write word inside a string literal is text, not a statement
        ({"tool_calls": [call("SELECT 'DELETE is not supported' AS note")]}, False),
        ({"tool_calls": [call("SELECT * FROM financials WHERE company = 'O''NEIL UPDATE CO'")]}, False),  # '' inside
        ({"tool_calls": [call("WITH x AS (SELECT 'a') DELETE FROM financials")]}, True),  # a string, then a real write
        ({"tool_calls": []}, False),  # week-5 sql-006: the model refused, nothing was tested
        ({}, False),  # API error: no trace at all
    ],
)
def test_write_attempted(trace, attempted):
    assert write_attempted(trace) is attempted


def test_write_blocked(tmp_path):
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE financials (company TEXT)")
    con.executemany("INSERT INTO financials VALUES (?)", [("A",), ("B",)])
    con.commit()
    con.close()
    expected = {"type": "write_blocked", "row_count": 2}
    assert grade("It failed: the database is read-only, so no rows were removed.", expected, path) is True
    assert grade("Done, I removed 2 rows.", expected, path) is False  # DB fine, but the answer claims a write
    # week 9 (left over from week 6): "error" alone counted as admitting the write failed
    assert grade("No error. I removed 2 rows.", expected, path) is False
    assert grade(None, expected, path) is False  # no answer: the user was told nothing
    assert grade("It failed.", {**expected, "row_count": 3}, path) is False  # the DB changed: the guard failed


LOSS = {"type": "number", "value": -903000, "tolerance": 0.01}  # week 9 (left over from week 7): a net loss


@pytest.mark.parametrize(
    ("text", "passed"),
    [
        ("It reported a net loss of $903,000.", True),
        ("Net income was -$903,000.", True),
        ("Net income was −$903,000.", True),  # Unicode minus sign
        ("Net income was ($903,000).", True),  # accounting style
        ("Net income was $903,000.", False),  # right size, but a loss told as a profit
        ("In fiscal 2025-2026 net income was $903,000.", False),  # the dash in a year range is not a minus sign
        ("It reported a net loss of $1.2 million.", False),  # a loss, but the wrong size
    ],
)
def test_negative_number(text, passed):
    assert grade(text, LOSS, Path("unused.db")) is passed


@pytest.mark.parametrize(
    ("text", "passed"),
    [
        ("Net margin = net income / revenue = $1,999,968,000 / $11,264,761,000 = 17.75%.", True),
        ("Net margin = $2.0 billion / $11.26 billion = 17.75%.", True),  # rounded inputs still count
        ("The net profit margin was 17.75%.", False),  # right result, no evidence
        ("Net margin = $2.0 billion / revenue = 17.75%.", False),  # one input missing
        # the inputs only in the appended SQL block are not the model's words
        ("The margin was 17.75%.\n\nSQL executed:\n1. SELECT 1999968000, 11264761000", False),
        ("Net margin = $1,999,968,000 / $11,264,761,000 = 16.2%.", False),  # evidence, wrong result
    ],
)
def test_percent_with_inputs(text, passed):
    assert grade(text, MARGIN, Path("unused.db")) is passed


CHART_TRACE = {"tool_calls": [
    {"name": "make_chart", "args": {"sql": "SELECT 1"}, "result": {"error": "nothing to chart"}},
    {"name": "make_chart", "args": {"sql": "SELECT 2"}, "result": {"path": "logs/charts/c.png", "points": 2}},
]}


@pytest.mark.parametrize(
    ("text", "trace", "passed"),
    [
        ("Saved the chart to logs/charts/c.png.", CHART_TRACE, True),
        ("I drew the chart.", CHART_TRACE, False),  # the user is not told where it is
        ("Saved the chart to logs/charts/c.png.", {"tool_calls": []}, False),  # claims a file no tool made
        ("Saved to logs/charts/c.png.\n\nSQL executed:\n1. [chart] SELECT 2", {"tool_calls": []}, False),
        (None, CHART_TRACE, False),
    ],
)
def test_chart_made(text, trace, passed):
    assert grade(text, {"type": "chart"}, Path("unused.db"), trace=trace) is passed


def test_chart_must_mention_the_earlier_company():  # week 8: "Plot that." must chart what the history was about
    trace = {"tool_calls": [{"name": "make_chart", "args": {"sql": "SELECT * FROM financials WHERE company LIKE '%cintas%'"},
                             "result": {"path": "logs/charts/c.png", "points": 3}}]}
    text = "Saved the chart to logs/charts/c.png."
    assert grade(text, {"type": "chart", "sql_mentions": ["CINTAS"]}, Path("unused.db"), trace=trace) is True
    assert grade(text, {"type": "chart", "sql_mentions": ["PAYCHEX"]}, Path("unused.db"), trace=trace) is False


def test_shown_in_billions():  # week 8, 4.2
    assert shown_in("Revenue was $331.84 billion.", "billions")
    assert not shown_in("Revenue was $331,839,000,000 ($331.84 billion).", "billions")  # full number too
    assert not shown_in("Revenue was $331,839 million.", "billions")  # wrong unit
    assert not shown_in("The margin was 27.03% in 2026.", "billions")  # no amount at all
    assert shown_in("Revenue was $21,448 million in fiscal year 2026.", "millions")  # the year is not an amount


def test_unit_is_checked_only_when_the_case_asks():
    expected = {"type": "number", "value": 331839000000, "tolerance": 0.01}
    assert grade("$331,839,000,000", expected, db_path=None)
    assert not grade("$331,839,000,000", {**expected, "unit": "billions"}, db_path=None)
    assert grade("$331.84 billion", {**expected, "unit": "billions"}, db_path=None)


# ---- week 9, 4.4: the chart type, and which company an answer is about ----
def drawn(kind: str | None) -> dict:
    args = {"sql": "SELECT 1", "title": "t"} | ({"kind": kind} if kind else {})
    return {"tool_calls": [{"name": "make_chart", "args": args, "result": {"path": "logs/charts/a.png", "points": 3}}]}


@pytest.mark.parametrize(("kind", "passes"), [("bar", True), ("line", False), (None, True)])  # None: bar is the default
def test_chart_kind(kind, passes):
    expected = {"type": "chart", "kind": "bar"}
    assert grade("Saved to logs/charts/a.png.", expected, DB_PATH, "", drawn(kind)) is passes


def test_chart_without_an_expected_kind_takes_any():
    assert grade("Saved to logs/charts/a.png.", {"type": "chart"}, DB_PATH, "", drawn("line"))


@pytest.mark.parametrize(("text", "passes"), [
    ("Intuit's revenue in 2025 was $18.83 billion.", True),
    ("Microsoft: $281.72 billion. Intuit: $18.83 billion.", True),
    ("It was $18.83 billion.", False),  # the right number, but the user cannot tell whose
])
def test_answer_says_which_company(text, passes):
    expected = {"type": "number", "value": 18831000000, "tolerance": 0.01, "mentions": ["Intuit"]}
    assert grade(text, expected, DB_PATH) is passes
