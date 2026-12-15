"""Week 7, 2.2: the numbers in a chart come straight from the SQL result (2.1, question 3).

Real SQLite on a small DB of our own (no mock). The numbers are read back from the drawn figure,
never from what the tool reports about itself.
"""
import inspect
import sqlite3

import matplotlib.pyplot as plt
import pytest

from agent import chart_tool
from agent.chart_tool import build_chart, chart_from_sql, make_chart
from agent.sql_agent import executed_sql
from agent.sql_tool import query

SQL = "SELECT company, value FROM financials WHERE metric = 'revenue' ORDER BY company"
# 4 rows x 3 x 5 = 60 rows, more than MAX_ROWS (50)
MANY_ROWS = (
    "SELECT company, value FROM financials, (SELECT 1 UNION SELECT 2 UNION SELECT 3) "
    "CROSS JOIN (SELECT 1 UNION SELECT 2 UNION SELECT 3 UNION SELECT 4 UNION SELECT 5)"
)


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE financials (company TEXT, period_end INTEGER, metric TEXT, value REAL)")
    con.executemany(
        "INSERT INTO financials VALUES (?, ?, ?, ?)",
        [
            ("ACME CORP", 20260630, "revenue", 1_234_567_000.0),
            ("BETA INC", 20260331, "revenue", 987_000_000.0),
            ("GAMMA LTD", 20251231, "revenue", 45_600_000.0),
            ("ACME CORP", 20260630, "net_income", 1.0),
        ],
    )
    con.commit()
    con.close()
    return path


@pytest.fixture
def chart_dir(tmp_path, monkeypatch):
    """Write PNGs into the test's own folder, not logs/charts."""
    out = tmp_path / "charts"
    monkeypatch.setattr(chart_tool, "CHART_DIR", out)
    return out


def drawn_bars(fig):
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    heights = [bar.get_height() for bar in ax.patches]
    return list(zip(labels, heights))


def test_bar_heights_equal_sql_rows(db):
    expected = query(db, SQL)["rows"]  # straight from the DB, independent of the chart code
    fig = build_chart(["company", "value"], expected, "Revenue", "bar")
    assert drawn_bars(fig) == expected
    plt.close(fig)


def test_line_points_equal_sql_rows(db):
    rows = query(db, SQL)["rows"]
    fig = build_chart(["company", "value"], rows, "Revenue", "line")
    (line,) = fig.axes[0].get_lines()
    assert list(line.get_ydata()) == [value for _, value in rows]
    plt.close(fig)


def test_chart_from_sql_draws_what_the_db_returns(db, chart_dir, monkeypatch):
    captured = {}
    real_build = chart_tool.build_chart

    def spy(*args, **kwargs):  # keep the real figure so its bars can be read after the tool ran
        captured["fig"] = real_build(*args, **kwargs)
        return captured["fig"]

    monkeypatch.setattr(chart_tool, "build_chart", spy)
    result = chart_from_sql(db, SQL, "Revenue")
    assert drawn_bars(captured["fig"]) == query(db, SQL)["rows"]
    assert result["points"] == 3
    assert (chart_dir / result["path"].split("/")[-1]).exists()


def test_tool_does_not_return_the_numbers(db, chart_dir):
    result = chart_from_sql(db, SQL, "Revenue")
    assert set(result) == {"path", "points"}  # the model gets no numbers to repeat or alter


def test_model_cannot_pass_numbers():
    # The only parameters are text; there is no field a copied or invented number could go into.
    assert list(inspect.signature(make_chart).parameters) == ["sql", "title", "kind"]


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DELETE FROM financials", "Only read-only"),  # check_select, same as run_sql
        ("WITH x AS (SELECT 1) DELETE FROM financials", "readonly"),  # read-only connection, same as run_sql
        ("SELECT company, value FROM financials WHERE company = 'NOBODY'", "0 rows"),
        ("SELECT company, period_end, value FROM financials", "exactly 2 columns"),
        ("SELECT company, metric FROM financials", "must be a number"),
        (MANY_ROWS, "too many rows"),
    ],
)
def test_unchartable_results_are_errors(db, chart_dir, sql, message):
    result = chart_from_sql(db, sql, "x")
    assert message in result["error"]
    assert not chart_dir.exists()  # no file for a failed chart


def test_chart_sql_is_attached_to_the_answer():
    trace = {"tool_calls": [
        {"name": "run_sql", "args": {"sql": "SELECT 1"}},
        {"name": "make_chart", "args": {"sql": "SELECT 2", "title": "t"}},
    ]}
    assert executed_sql(trace) == ["SELECT 1", "[chart] SELECT 2"]
