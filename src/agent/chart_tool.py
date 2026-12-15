"""Week 7, 2.2: a chart tool whose numbers come straight from the database, never from the model.

Design (2.1): the model passes a SELECT, not numbers. The tool runs it through the same query() as run_sql
(check_select + read-only connection), so the model has no parameter that could carry a number it copied
or made up. Only the file path and the point count go back to the model; the numbers stay out of the context.
"""
from datetime import datetime
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")  # no window: draw to files only (also works without a display, e.g. in CI)
import matplotlib.pyplot as plt  # after matplotlib.use, so the Agg backend is set first
from matplotlib.figure import Figure

from agent.sql_tool import DB_PATH, query

CHART_DIR = Path("logs/charts")
ChartKind = Literal["bar", "line"]


def build_chart(columns: list[str], rows: list, title: str, kind: ChartKind) -> Figure:
    """Draw rows of (label, value). Pure: no DB, no file, so a test can read the numbers back from the figure."""
    labels = [str(label) for label, _ in rows]
    values = [value for _, value in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if kind == "bar":
        ax.bar(labels, values)
    else:
        ax.plot(labels, values, marker="o")
    ax.set_title(title)
    ax.set_xlabel(columns[0])
    ax.set_ylabel(columns[1])
    fig.tight_layout()
    return fig


def check_chartable(result: dict) -> str | None:
    """Return an error message for the model, or None if the rows can be drawn as (label, number) pairs."""
    if "error" in result:
        return result["error"]
    if not result["rows"]:
        return "The query returned 0 rows: nothing to chart."
    if result["truncated"]:
        return "The query returned too many rows to chart. Narrow it down (e.g. fewer companies or years)."
    if len(result["columns"]) != 2:
        return f"The query must return exactly 2 columns (label, number); it returned {len(result['columns'])}."
    if not all(isinstance(value, int | float) for _, value in result["rows"]):
        return "The second column must be a number."
    return None


def chart_from_sql(db_path: Path, sql: str, title: str, kind: ChartKind = "bar") -> dict:
    """Testable core of make_chart: the DB path is a parameter, so tests can use a small DB of their own."""
    result = query(db_path, sql)
    error = check_chartable(result)
    if error is not None:
        return {"error": error}
    fig = build_chart(result["columns"], result["rows"], title, kind)
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / f"chart-{datetime.now():%Y%m%d-%H%M%S-%f}.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)  # matplotlib keeps every open figure in memory until closed
    return {"path": path.as_posix(), "points": len(result["rows"])}


def make_chart(sql: str, title: str, kind: ChartKind = "bar") -> dict:
    """Draw a chart from one read-only SQL query on the financials table and save it as a PNG.

    Use it only when the user asks for a chart. Pass the SQL, not the numbers: the tool reads the numbers
    from the database itself. The query must return exactly 2 columns: a label (company or period_end)
    and a number (value), at most 50 rows.
    kind: the type the user asked for. If they named none: "bar" to compare companies, "line" for one
    company over several years.

    Returns {"path", "points"} or {"error": ...}. Tell the user the path. The tool does not return the
    numbers: if your answer will state numbers, get them with run_sql BEFORE you call this tool. Once the
    chart is drawn, answer; do not query again.
    """
    return chart_from_sql(DB_PATH, sql, title, kind)
