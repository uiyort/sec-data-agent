"""Week 10, 3.2: the agent's side of MCP. Turns the tools an MCP server lists into LangChain tools for build_graph.

3.1 (A): every tool call starts the server, makes the call and closes it again (about 1.3 s each, measured 12-12).
Nothing to keep open, and a server that crashed is simply started again on the next call. The server is given
the DB path at that moment (sql_tool.DB_PATH), so the evals' per-trial copy and the audit's data_version keep
pointing at the same file, as in week 9.

The result keeps week 9's contract, {"columns", "rows", "truncated"} or {"error": ...}: the trace, executed_sql and
audit.replay read it as a dict, and the model sees what it saw before. An MCP error (is_error) becomes
{"error": <the server's text>}.

If the server cannot be started, dies during a call or fails for a reason that is not the SQL, the call raises
ToolDown: the run fails and counts as FAIL (3.1 ②), because the cause is on our side. Week 15: until then LangGraph
caught that exception and gave it to the model as a result; graph_loop.tool_error now lets ToolDown through.

4.1 (A, default deny): what the server says about a tool is the server's to change, and the model reads all of it.
So each tool's description and input schema must equal the copy in pinned_tools.json, which a person reviewed and
committed. A tool that differs, or is not pinned at all, is not given to the model: the agent works without it and
says so on stderr at start-up. To accept a change, print the server's tools (uv run python -m agent.mcp_client),
read the diff against the pin, and commit the new pin.
"""
import asyncio
import json
import sys
from pathlib import Path

from langchain_core.tools import StructuredTool
from mcp import Client, StdioServerParameters

from agent import sql_tool
from agent.sql_tool import ToolDown

PIN_FILE = Path(__file__).with_name("pinned_tools.json")


def launch() -> StdioServerParameters:
    """Read at call time, like sql_tool.DB_PATH itself: the evals and tests point DB_PATH at a copy."""
    db_path = Path(sql_tool.DB_PATH).resolve()
    return StdioServerParameters(command=sys.executable, args=["-m", "agent.mcp_server", str(db_path)])


async def list_server_tools(server) -> list:
    async with Client(server) as client:
        return (await client.list_tools()).tools


async def call_server_tool(server, name: str, args: dict) -> dict:
    async with Client(server) as client:
        result = await client.call_tool(name, args)
    text = result.content[0].text
    if result.is_error:
        # The server gives a reason only if the SQL was the problem (mcp_server); without one it is our own failure.
        if text == f"Error executing tool {name}":
            raise ToolDown(f"{name} failed on the server; the reason is in the server's stderr")
        return {"error": text}
    return json.loads(text)


def as_langchain_tool(tool, server=None) -> StructuredTool:
    """server: None = start our server for each call (launch). The tests pass an in-process server instead."""
    def call(**args) -> dict:
        try:
            return asyncio.run(call_server_tool(server or launch(), tool.name, args))
        except ToolDown:
            raise
        except Exception as e:
            raise ToolDown(f"{tool.name}: the server could not be reached ({type(e).__name__})") from e

    # Name, description and argument schema are the server's, unchanged: the model reads what the server sends.
    return StructuredTool(name=tool.name, description=tool.description, args_schema=tool.input_schema, func=call)


def as_pin(tool) -> dict:
    """What the model is told about a tool, besides its name: the part that must not change unreviewed."""
    return {"description": tool.description, "input_schema": tool.input_schema}


def load_tools(server=None) -> list[StructuredTool]:
    """Asks the server for its tools once, when the agent is built. A server that does not start stops the agent
    there, before any question is asked, instead of failing every run of an eval.
    Only tools that match their pin are returned (4.1); the others are named on stderr."""
    tools = asyncio.run(list_server_tools(server or launch()))
    pins = json.loads(PIN_FILE.read_text(encoding="utf-8"))
    kept = []
    for tool in tools:
        if pins.get(tool.name) == as_pin(tool):
            kept.append(as_langchain_tool(tool, server))
        else:
            why = "is not pinned" if tool.name not in pins else "differs from its pin"
            print(f"MCP tool {tool.name!r} refused: it {why} in {PIN_FILE.name}. Review the server's version"
                  " (uv run python -m agent.mcp_client) before pinning it.", file=sys.stderr)
    return kept


if __name__ == "__main__":
    # The server's tools in pin format, for a person to diff against pinned_tools.json. Printing is all it does.
    listed = asyncio.run(list_server_tools(launch()))
    print(json.dumps({tool.name: as_pin(tool) for tool in listed}, indent=2, ensure_ascii=False))
