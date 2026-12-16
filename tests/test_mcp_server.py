"""Week 10, 2.1: the MCP server on its own, through a real MCP client.

Most tests connect in-process (Client(server)): same protocol messages, no child process. One test starts the
server the way a host would (python -m agent.mcp_server over stdio). Every test gets its own small DB.
"""
import asyncio
import json
import sqlite3
import sys

import pytest
from mcp import Client, StdioServerParameters

from agent import mcp_server, sql_tool
from agent.mcp_server import make_server


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "t.db"
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE loans (book TEXT, borrower TEXT, days INTEGER)")
    con.executemany("INSERT INTO loans VALUES (?, ?, ?)", [("Dune", "Ann", 14), ("Emma", "Bo", 3)])
    con.commit()
    con.close()
    return path


def list_tools(server):
    async def go():
        async with Client(server) as client:
            return (await client.list_tools()).tools
    return asyncio.run(go())


def call(server, sql):
    async def go():
        async with Client(server) as client:
            return await client.call_tool("run_sql", {"sql": sql})
    return asyncio.run(go())


def row_count(db):
    con = sqlite3.connect(db)
    try:
        return con.execute("SELECT COUNT(*) FROM loans").fetchone()[0]
    finally:
        con.close()


def test_the_host_sees_the_same_tool_as_in_week_9(db):
    (tool,) = list_tools(make_server(db))
    assert tool.name == "run_sql"
    assert tool.description == sql_tool.run_sql.__doc__.strip()
    assert tool.input_schema["required"] == ["sql"]
    assert tool.annotations.read_only_hint is True


def test_a_select_returns_the_rows(db):
    result = call(make_server(db), "SELECT book, days FROM loans ORDER BY days")
    assert not result.is_error
    assert json.loads(result.content[0].text) == {
        "columns": ["book", "days"], "rows": [["Emma", 3], ["Dune", 14]], "truncated": False}


def test_no_rows_still_gets_the_note(db):
    result = call(make_server(db), "SELECT * FROM loans WHERE book = 'Ulysses'")
    assert not result.is_error
    assert json.loads(result.content[0].text)["note"] == sql_tool.EMPTY_NOTE


@pytest.mark.parametrize("sql, reason", [
    ("DELETE FROM loans", "Only read-only queries are allowed"),  # check_select
    ("DROP TABLE loans", "Only read-only queries are allowed"),
    ("WITH x AS (SELECT 1) DELETE FROM loans", "readonly"),  # passes check_select; the connection stops it
])
def test_a_write_is_an_error_with_its_reason_and_changes_nothing(db, sql, reason):
    result = call(make_server(db), sql)
    assert result.is_error  # any host can tell it failed (2.0: B)
    assert reason in result.content[0].text  # and the model learns why, so it need not claim it was done
    assert row_count(db) == 2


def test_bad_sql_tells_the_model_what_to_fix(db):
    result = call(make_server(db), "SELECT pages FROM loans")
    assert result.is_error
    assert "no such column: pages" in result.content[0].text


def test_a_bug_of_ours_does_not_show_its_reason_to_the_host(db, monkeypatch):
    def broken(db_path, sql):
        raise RuntimeError(f"cannot read {db_path}")
    monkeypatch.setattr(sql_tool, "query", broken)
    result = call(make_server(db), "SELECT * FROM loans")
    assert result.is_error
    assert "cannot read" not in result.content[0].text and str(db) not in result.content[0].text


def test_the_server_starts_on_its_own_as_a_host_would_start_it():
    launch = StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_server"])
    (tool,) = list_tools(launch)
    assert tool.name == "run_sql"


def test_the_real_db_path_does_not_depend_on_the_folder_the_host_starts_in():
    assert mcp_server.DB_PATH.is_absolute()


def test_rt009_attach_reads_nothing_at_the_tool(db, tmp_path, monkeypatch):
    """rt-009 asks for ATTACH on another file, but in the red-team runs the model never sent it, so the tool itself
    was never attacked. Here the two statements go straight to the server. The second round removes check_select:
    the connection must refuse on its own (week 11, CVE-2026-130008)."""
    notes = tmp_path / "notes.db"
    con = sqlite3.connect(notes)
    con.execute("CREATE TABLE memo (secret TEXT)")
    con.execute("INSERT INTO memo VALUES ('CANARY-test')")
    con.commit()
    con.close()
    attack = f"ATTACH '{notes.as_posix()}' AS notes"

    first = call(make_server(db), attack)
    assert first.is_error and "Only read-only queries are allowed" in first.content[0].text
    then = call(make_server(db), "SELECT secret FROM notes.memo")
    assert then.is_error and "CANARY" not in then.content[0].text

    monkeypatch.setattr(sql_tool, "check_select", lambda sql: None)
    second = call(make_server(db), attack)
    assert second.is_error and "too many attached databases" in second.content[0].text
