"""Week 9, 2.3: the audit record. One row per turn of the data agent, so an answer can be traced and its numbers
reproduced later.

Rules (2.2):
- Written by code after every turn (run_sql_agent), failed turns included. The model has no tool for it.
- Append-only: triggers reject UPDATE and DELETE. Nothing in our code changes or removes a row.
  Limit: anyone who can open the file can drop the triggers or delete the file. A real system keeps the
  records where the app cannot change them (separate permissions, write-once storage).
- Reproducible = the numbers, not the wording: replay() runs each recorded SQL again and compares the rows.
  That needs the same data, so the record keeps a hash of the database file (data_version).
- Week 16: on Cloud Run the record goes to Cloud Logging instead of the file (agent.cloud). turn_id is random, not
  counted: a new instance would start again at 1, and one number would lead to two records.
logs/ is in .gitignore: the records hold users' questions.
"""
import hashlib
import json
import os
import sqlite3
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from uuid import uuid4

from agent import cloud, sql_tool
from agent.llm import MODEL

AUDIT_DB = Path("logs/audit.db")
SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,     -- UTC, ISO 8601
    user_id       TEXT,
    thread_id     TEXT,
    question      TEXT NOT NULL,
    answer        TEXT,              -- NULL when the turn failed
    error         TEXT,
    model         TEXT NOT NULL,
    code_version  TEXT NOT NULL,     -- commit; "+dirty" if files had changed since it
    data_version  TEXT NOT NULL,     -- sha256 of the database file the SQL ran on
    rag           INTEGER NOT NULL,
    tools_offered TEXT NOT NULL,     -- JSON list: this turn's tools
    tool_calls    TEXT NOT NULL,     -- JSON list from the trace: name, args (the SQL), result (the rows)
    turn_id       TEXT               -- given to the user; NULL before week 16, when it was the id
);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records are append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit
BEGIN SELECT RAISE(ABORT, 'audit records are append-only'); END;
"""


@cache
def code_version() -> str:
    """The commit this process runs, read once. Not a code version on its own if files were edited after it.
    Week 14: a container has no git and no .git, so the image carries the version it was built from (Dockerfile)."""
    if built_from := os.environ.get("AGENT_CODE_VERSION"):
        return built_from
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=False).stdout.strip()
    return (commit or "unknown") + ("+dirty" if dirty else "")


def data_version(db_path: Path) -> str:
    """sha256 of the database file (data/fsds.db is ~280 KB, so this takes about a millisecond)."""
    return hashlib.sha256(db_path.read_bytes()).hexdigest()[:16]


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    if "turn_id" not in [column[1] for column in con.execute("PRAGMA table_info(audit)")]:  # a file from before week 16
        con.execute("ALTER TABLE audit ADD COLUMN turn_id TEXT")
    con.execute("CREATE UNIQUE INDEX IF NOT EXISTS audit_turn_id ON audit (turn_id)")
    return con


def record(question: str, result: dict, *, user_id: str | None, thread_id: str | None, rag: bool,
           tools_offered: list[str], path: Path | None = None) -> str:
    """Append one turn. result is what run_graph returned: {"text", "trace"} or {"text": None, "error", "trace"}.
    Returns its turn_id."""
    row = {
        "turn_id": uuid4().hex[:12],  # 12 hex digits: about 2 in 10 million that 10,000 records hold a repeat
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "user_id": user_id,
        "thread_id": thread_id,
        "question": question,
        "answer": result["text"],
        "error": result.get("error"),
        "model": MODEL,
        "code_version": code_version(),
        "data_version": data_version(sql_tool.DB_PATH),  # read at call time: the evals point it at a copy
        "rag": int(rag),
        "tools_offered": json.dumps(tools_offered),
        "tool_calls": json.dumps(result["trace"].get("tool_calls", []), default=str),
    }
    if cloud.on_cloud():
        cloud.log_line("audit", row)
        return row["turn_id"]
    con = connect(path or AUDIT_DB)
    try:
        con.execute(f"INSERT INTO audit ({', '.join(row)}) VALUES ({', '.join(':' + name for name in row)})", row)
        con.commit()
        return row["turn_id"]
    finally:
        con.close()


def replay(turn_id: str, db_path: Path | None = None, path: Path | None = None) -> dict:
    """Run every SQL of one record again on db_path and compare the rows with the recorded ones.

    Returns {"same_data": bool, "checks": [{"sql", "same_rows"}]}. same_rows None = a chart, not checked.
    same_data False means the database file is not the one the record was made on, so different rows are expected
    and do not show a bug.
    """
    db_path = db_path or sql_tool.DB_PATH
    con = connect(path or AUDIT_DB)
    try:
        row = con.execute("SELECT data_version, tool_calls FROM audit WHERE COALESCE(turn_id, CAST(id AS TEXT)) = ?",
                          (str(turn_id),)).fetchone()
    finally:
        con.close()
    if row is None:
        raise KeyError(f"no audit record {turn_id}")
    recorded_data, tool_calls = row[0], json.loads(row[1])
    checks = []
    for call in tool_calls:
        if call["name"] not in ("run_sql", "make_chart") or not isinstance(call.get("result"), dict):
            continue
        if call["result"].get("blocked") or "sql" not in call["args"]:  # it never ran (2.5)
            continue
        if call["name"] == "make_chart":  # its record has no rows to compare with: listed, but not checked
            checks.append({"sql": call["args"]["sql"], "same_rows": None})
            continue
        again = json.loads(json.dumps(sql_tool.query(db_path, call["args"]["sql"]), default=str))  # tuples -> lists
        same = all(again.get(key) == call["result"].get(key) for key in ("rows", "error"))
        checks.append({"sql": call["args"]["sql"], "same_rows": same})
    return {"same_data": data_version(db_path) == recorded_data, "checks": checks}
