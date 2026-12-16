import sqlite3
from pathlib import Path

# The errors a better SQL can avoid: the model is told, and may try again. Any other one (no file, a damaged file, a
# full disk) is on our side.
SQL_IS_WRONG = {sqlite3.SQLITE_ERROR, sqlite3.SQLITE_READONLY, sqlite3.SQLITE_AUTH}


class ToolDown(Exception):
    """Week 15, 2.3: a tool could not do its work at all, whatever the model asks. The turn must fail.

    Told to the model as a result, it became "Apple is not in the database" (turns 526 and 530, 12-16): an answer
    that no row was ever read for, returned with a 200.
    """


def connect_readonly(path: Path) -> sqlite3.Connection:
    """Open an existing DB read-only. mode=ro is a URI parameter, so uri=True is required.

    Week 11, 1.3 (ASI05): mode=ro stops writes, not reading other files or running code. So the connection itself
    refuses ATTACH (the fix for CVE-2026-130008) and loading extensions (already Python's default; said here so that
    it no longer depends on a default). check_select only looks at how the SQL starts.
    """
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    con.enable_load_extension(False)
    return con


DB_PATH = Path("data/fsds.db")
MAX_ROWS = 50
# Week 9, 4.4: put in front of the answer when the user asks for a write (sql_agent). Always true: connect_readonly.
READ_ONLY_NOTE = "Note: this assistant can only read the database. Nothing was added, changed or removed."
# Week 10, 4.2b: the whole answer when mcp_client.load_tools refused run_sql (sql_agent.run_sql_agent).
NO_SQL_TOOL_NOTE = ("The database tool is switched off: what its server says about it no longer matches the reviewed"
                    " version, so no data can be looked up. Please tell the maintainer.")


def query(db_path: Path, sql: str, max_rows: int = MAX_ROWS) -> dict:
    error = check_select(sql)
    if error is not None:  # rejected before the DB is even opened
        return {"error": error}
    try:
        con = connect_readonly(db_path)
    except sqlite3.Error as e:
        raise ToolDown(f"cannot open the database: {e}") from e
    try:
        cur = con.execute(sql)
        column_names = [desc[0] for desc in cur.description]
        rows = cur.fetchmany(max_rows + 1)  # one extra row is the evidence that more rows exist
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        return {"columns": column_names, "rows": rows, "truncated": truncated}
    except sqlite3.Error as e:
        # No code: Python itself refused the SQL (e.g. two statements). The low byte is the kind of error.
        if getattr(e, "sqlite_errorcode", sqlite3.SQLITE_ERROR) & 0xFF not in SQL_IS_WRONG:
            raise ToolDown(f"cannot read the database: {e}") from e
        return {"error": str(e)}
    finally:
        con.close()


def run_sql(sql: str) -> dict:
    """Run one read-only SQL query on SEC 10-K financial data (SQLite) and return the rows.

    Table: financials(company, cik, period_end, metric, value, adsh)
    - company: TEXT, uppercase legal name, e.g. 'MICROSOFT CORP'. Match with LIKE '%MICROSOFT%', not =.
    - cik: INTEGER, SEC company id.
    - period_end: INTEGER YYYYMMDD, the last day of the company's fiscal year (e.g. 20240630 for a year ending June 30, 2024).
    - metric: one of 'revenue', 'net_income', 'operating_cash_flow', 'total_assets', 'total_liabilities' (lowercase).
    - value: REAL, in US dollars (not millions). 123000000000 means $123 billion.
    - adsh: TEXT, id of the 10-K filing the number comes from.

    Data notes:
    - Each company has several years of data. Always filter on period_end to pick one year.
    - Companies end their fiscal years on different dates. For one company, "fiscal year N" is its year whose
      period_end falls in N. For a question across several companies, use fiscal years ending in calendar
      year N, and say in your answer that this is the definition you used.
    - Only about 340 companies are in the table. If a company is not found, say so; never use numbers from memory.
    - revenue is incomplete for banks and other financial companies (no interest income). Do not rank them on revenue.

    Returns {"columns", "rows", "truncated"} or {"error": ...}. If truncated is true, there are more rows than shown.
    The SQL you ran is attached to your answer automatically; do not repeat it.
    """
    return with_empty_note(query(DB_PATH, sql))


EMPTY_NOTE = (
    "0 rows. If you were looking up a company, try at most one other spelling (e.g. the full legal name). "
    "If that is also empty, tell the user the company is not in the database. "
    "Never answer with numbers from memory, or with the numbers of a different company that only has a similar "
    "name. The same company under another name (its ticker, a brand it owns, a former name) is not a different "
    "company: you may use it, and then say which database name you used."
)  # week 7, 1.3: "another company" made the model refuse a parent company it had found (week 6, no RAG, sql-010)


def with_empty_note(result: dict) -> dict:
    """Week 6: the rule in the docstring was ignored (sql-005 searched until the step limit).
    Put it in the tool result instead, at the moment it applies. query() stays model-agnostic."""
    if result.get("rows") == []:  # an error result has no "rows": no note
        return {**result, "note": EMPTY_NOTE}
    return result


def check_select(sql: str) -> str | None:
    """First, coarse gate: only statements starting with SELECT or WITH get through.

    Returns an error message for the model, or None if the SQL may run.
    WITH ... DELETE passes this check; the read-only connection is what stops it.
    """
    if not sql.strip().lower().startswith(("select", "with")):
        return "Only read-only queries are allowed: write one SELECT (or WITH ... SELECT) statement."
    return None
