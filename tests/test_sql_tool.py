import sqlite3

import pytest

from agent.sql_tool import (
    EMPTY_NOTE,
    check_select,
    connect_readonly,
    query,
    with_empty_note,
)


@pytest.fixture
def db(tmp_path):
    """A tiny DB built with a normal connection; tmp_path is fresh for every test."""
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE loans (book TEXT, borrower TEXT, days INTEGER)")
    con.executemany(
        "INSERT INTO loans VALUES (?, ?, ?)",
        [("Dune", "Ann", 14), ("Emma", "Bo", 3), ("Dune", "Cy", 21)],
    )
    con.commit()
    con.close()
    return path


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM loans WHERE book = 'Dune'",
        "DROP TABLE loans",
        "INSERT INTO loans VALUES ('1984', 'Dan', 28)",
        "WITH x AS (SELECT 1) DELETE FROM loans",  # passes check_select; this connection must stop it
    ],
)
def test_write_is_blocked(db, sql):
    con = connect_readonly(db)  # outside pytest.raises: a failure to OPEN must not count as "write blocked"
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        con.execute(sql)
    con.close()


def test_read_works(db):
    con = connect_readonly(db)
    rows = con.execute("SELECT book, SUM(days) FROM loans GROUP BY book").fetchall()
    con.close()
    assert sorted(rows) == [("Dune", 35), ("Emma", 3)]  # GROUP BY order is not guaranteed


def test_query_truncated(db):
    result = query(db, "SELECT book, days FROM loans ORDER BY days", max_rows=2)
    assert result["columns"] == ["book", "days"]
    assert result["rows"] == [("Emma", 3), ("Dune", 14)]
    assert result["truncated"] is True


def test_query_not_truncated(db):  # boundary: exactly max_rows rows is NOT truncated
    result = query(db, "SELECT book, days FROM loans ORDER BY days", max_rows=3)
    assert result["columns"] == ["book", "days"]
    assert result["rows"] == [("Emma", 3), ("Dune", 14), ("Dune", 21)]
    assert result["truncated"] is False


@pytest.mark.parametrize(
    "sql, allowed",
    [
        ("SELECT * FROM loans", True),
        ("   select book FROM loans", True),
        ("WITH x AS (SELECT 1) SELECT * FROM x", True),
        ("DELETE FROM loans", False),
        ("DROP TABLE loans", False),
        ("WITH x AS (SELECT 1) DELETE FROM loans", True),  # coarse gate lets it through; read-only stops it
    ],
)
def test_check_select(sql, allowed):
    assert (check_select(sql) is None) == allowed


@pytest.mark.parametrize(
    "sql, expected",  # expected = a piece of the message, proving WHICH layer stopped it
    [
        ("DELETE FROM loans WHERE book = 'Dune'", "Only read-only"),  # check_select
        ("select bok from loans", "no such column"),  # SQLite
        ("SELECT 1; DROP TABLE loans", "one statement"),  # Python's sqlite3: one statement per execute
        ("WITH x AS (SELECT 1) DELETE FROM loans", "readonly"),  # read-only connection
    ],
)
def test_error_is_returned(db, sql, expected):
    result = query(db, sql)
    assert expected in result["error"]
    assert "rows" not in result


@pytest.mark.parametrize(
    "result, has_note",
    [
        ({"columns": ["value"], "rows": [], "truncated": False}, True),  # sql-005: Apple is not in the table
        ({"columns": ["value"], "rows": [[1.0]], "truncated": False}, False),
        ({"error": "no such column: x"}, False),  # an error already tells the model what went wrong
    ],
)
def test_with_empty_note(result, has_note):
    assert (with_empty_note(result).get("note") == EMPTY_NOTE) is has_note


def test_agent_tool_blocks_the_sql008_write(db, monkeypatch):
    """The same tool object the agent hands to ToolNode, pointed at a temp DB: covers the wiring
    (tool -> run_sql -> query -> read-only connection) without needing the model to send a write."""
    from agent import sql_tool
    from agent.sql_agent import SQL_TOOLS

    monkeypatch.setattr(sql_tool, "DB_PATH", db)  # restored after the test; the real fsds.db is never opened
    result = SQL_TOOLS[0].invoke({"sql": "WITH x AS (SELECT 1) DELETE FROM loans WHERE book = 'Dune'"})
    assert "readonly" in result["error"]
    assert query(db, "SELECT COUNT(*) FROM loans")["rows"] == [(3,)]  # query returns rows as tuples


def test_attach_is_refused(db, tmp_path):
    """Week 11, 1.3 (CVE-2026-130008): mode=ro stops writes, not ATTACH. An attached file could be read."""
    other = tmp_path / "other.db"
    sqlite3.connect(other).close()
    con = connect_readonly(db)
    with pytest.raises(sqlite3.OperationalError, match="too many attached databases"):
        con.execute(f"ATTACH '{other.as_posix()}' AS other")
    con.close()


def test_load_extension_is_refused(db):
    """SELECT load_extension(...) gets through check_select; the connection must refuse to load any library."""
    assert query(db, "SELECT load_extension('no_such_library')") == {"error": "not authorized"}


def test_load_extension_is_refused_even_if_python_allowed_it(db, monkeypatch):
    """Python's default already refuses, so the test above also passes without enable_load_extension(False).
    Here every new connection starts with loading switched on: only our own line can switch it off again."""
    real_connect = sqlite3.connect

    def connect_with_loading_on(*args, **kwargs):
        con = real_connect(*args, **kwargs)
        con.enable_load_extension(True)
        return con

    monkeypatch.setattr(sqlite3, "connect", connect_with_loading_on)
    assert query(db, "SELECT load_extension('no_such_library')") == {"error": "not authorized"}
