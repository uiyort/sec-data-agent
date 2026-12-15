"""Week 10, 2.1: run_sql as an MCP server. Any MCP host can connect; ours does from week 10, step 3.

Run on its own (stdio: requests on stdin, replies on stdout, logs on stderr):
    uv run python -m agent.mcp_server              # data/fsds.db
    uv run python -m agent.mcp_server <db path>    # another SQLite file; our agent passes the evals' copy (3.2)

Defences that protect the database live here, because every host has to go through this code (1.2):
check_select and the read-only connection, both inside sql_tool.query. Defences about the turn and the user
(allowlist, confirmation, audit of the turn, READ_ONLY_NOTE) stay in the agent.

Errors (2.0: B): a query that check_select or SQLite rejects raises ToolError, so any host sees is_error = True
and the model still gets the reason. Anything else (a bug of ours) is left to raise: the host only gets
"Error executing tool run_sql", and the reason, which may name files on this machine, stays in our stderr.
"""
import sys
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from agent import sql_tool

# Absolute, so the server finds the DB whatever folder the host starts it from.
DB_PATH = Path(__file__).resolve().parents[2] / "data" / "fsds.db"


def make_server(db_path: Path = DB_PATH) -> MCPServer:
    """db_path: the tests pass a small DB of their own."""
    server = MCPServer("fsds-sql")

    # Same name and description as the in-process tool, so the model reads exactly what it read in week 9.
    # read_only_hint only tells hosts what to expect; the read-only connection is what enforces it.
    # The function is named run_sql too: its name ends up in the input schema's title, which the model may read.
    # strip(): what StructuredTool.from_function made of the docstring in week 9 (3.2 found a trailing "\n    ").
    @server.tool(description=sql_tool.run_sql.__doc__.strip(), annotations=ToolAnnotations(read_only_hint=True))
    def run_sql(sql: str) -> dict:
        result = sql_tool.query(db_path, sql)
        if "error" in result:
            raise ToolError(result["error"])
        return sql_tool.with_empty_note(result)

    return server


if __name__ == "__main__":
    make_server(Path(sys.argv[1]) if len(sys.argv) > 1 else DB_PATH).run()
