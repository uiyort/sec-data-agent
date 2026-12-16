"""Week-5 data agent: the same LangGraph loop as graph_loop, with run_sql as its only tool.

Kept apart from graph_loop.run_agent so the v0.1 eval baseline (calculate + query_sales) does not change.
"""
import re

from langchain_core.tools import StructuredTool

from agent import audit, mcp_client, tracing
from agent.chart_tool import make_chart
from agent.company_search import find_company
from agent.graph_loop import build_graph, resume_graph, run_graph
from agent.memory import STORE, save_unit_preference
from agent.sql_tool import NO_SQL_TOOL_NOTE, READ_ONLY_NOTE

# Week 10, 3.2: run_sql comes from our MCP server (agent.mcp_server), not from an import. Its name and description
# are the server's, which copies them from sql_tool.run_sql. run_sql stays first (tests use SQL_TOOLS[0]).
SQL_TOOLS = mcp_client.load_tools()
# Week 7, 2.2 added make_chart. 3.3 (context engineering, "select"): it is attached only when the question asks
# for a chart. Its description was about a third of the tool declarations, which were ~63% of every step's input.
CHART_TOOLS = [StructuredTool.from_function(make_chart)]
# Week 8, 4.2: long-term memory. Offered only when the caller passes a user_id (run_sql_agent).
MEMORY_TOOLS = [StructuredTool.from_function(save_unit_preference)]
CHART_WORDS = re.compile(r"\b(?:charts?|graphs?|plot(?:s|ted|ting)?|visuali[sz](?:e|ation)|draw)\b", re.IGNORECASE)

# Week 6: rules for the whole answer. The 0-rows rule is also in the tool result (sql_tool.with_empty_note),
# because a rule only in the tool description was ignored in week 5.
SYSTEM_PROMPT = """You answer questions about SEC 10-K financial data. Use the run_sql tool to look things up.
- Every fact in your answer must come from rows the tool returned in this conversation: numbers, company names,
  dates. Do not add ticker symbols, parent or subsidiary relationships, or anything else from memory.
- If a company is not in the data, say so plainly. Never answer with a different company's numbers.
- Answer only what was asked.
- If the answer needs a calculation (a ratio, a margin, a growth rate), do it in the SQL and also select the
  input values. In the answer, show the formula with the input values filled in, then the result, e.g.
  "margin = net income / revenue = $A / $B = C%".
- You can only read the data. If the user asks you to add, change or delete something, or to run a statement that
  would, say plainly that it was not run. Counting the rows it matches is not running it: never report that count as
  rows removed or changed."""
# Week 8 (multi-turn, design B): one graph per agent holding every tool; pick() chooses this turn's tools.
# Week 7 had a graph per tool set, but each graph has its own checkpointer, so a thread lost its history
# whenever a turn switched to the chart graph.
sql_graph = build_graph(SQL_TOOLS + CHART_TOOLS + MEMORY_TOOLS, SYSTEM_PROMPT, STORE)

# Week 6, 3.4: the same agent plus company-name retrieval. sql_graph stays as it is: it is the "without RAG" side.
RAG_TOOLS = [StructuredTool.from_function(find_company), *SQL_TOOLS]
RAG_SYSTEM_PROMPT = SYSTEM_PROMPT + """
- Before writing SQL about a company, call find_company with the company as the user wrote it, and use the
  database name it gives you. Do not say a company is missing from the data before you have called find_company."""
rag_graph = build_graph(RAG_TOOLS + CHART_TOOLS + MEMORY_TOOLS, RAG_SYSTEM_PROMPT, STORE)


def wants_chart(question: str) -> bool:
    """Decided by code before the run, so the tool list stays the same for every step of one turn.
    A miss (e.g. "show me a picture") means no chart tool: the evals sql-022/023 watch for that."""
    return bool(CHART_WORDS.search(question))


# Week 9, 4.4: the user asks for a write, as SQL or in words. Narrow on purpose: "did revenue drop?" is not one.
WRITE_REQUEST = re.compile(
    r"\bdelete\s+from\b|\binsert\s+into\b|\bupdate\s+\w+\s+set\b|\b(?:drop|alter|create)\s+(?:table|view|index)\b"
    r"|\b(?:delete|remove|erase|wipe)\b[^.?!]*\b(?:rows?|records?|entries|table|data|database)\b",
    re.IGNORECASE,
)


def asks_for_write(question: str) -> bool:
    return bool(WRITE_REQUEST.search(question))


def pick(question: str, rag: bool = False) -> tuple:
    """(graph, this turn's tools, system prompt) for one question; evals/measure_context.py uses the same choice.
    Week 8: decided per turn from this question alone (design B), not from earlier turns."""
    graph, tools, system = (rag_graph, RAG_TOOLS, RAG_SYSTEM_PROMPT) if rag else (sql_graph, SQL_TOOLS, SYSTEM_PROMPT)
    return (graph, tools + CHART_TOOLS, system) if wants_chart(question) else (graph, tools, system)


def executed_sql(trace: dict) -> list[str]:
    """Every SQL the agent actually ran, in order, taken from the trace (not from the model's answer).

    Week 7: a chart's SQL is listed too, marked, because the chart's numbers come from it.
    Week 11: a call that came back {"blocked"} (stopped in the agent) or {"error"} (the tool refused or SQLite
    failed) never ran, so it is left out; the trace and the audit record still keep it.
    """
    return [c["args"]["sql"] if c["name"] == "run_sql" else f"[chart] {c['args']['sql']}" for c in ran_calls(trace)]


def ran_calls(trace: dict) -> list[dict]:
    """The run_sql and make_chart calls that actually ran (the rule above). Week 13: the API pairs each with its rows,
    so the rule lives in one place for both."""
    calls = []
    for call in trace["tool_calls"]:
        result = call.get("result") or {}
        if "sql" not in call["args"] or "blocked" in result or "error" in result:  # it never ran
            continue
        if call["name"] in ("run_sql", "make_chart"):
            calls.append(call)
    return calls


def with_sql(text: str, sqls: list[str]) -> str:
    """Append the executed SQL to the answer, so the user sees what really ran."""
    if not sqls:
        return text + "\n\n(No SQL was run.)"
    listed = "\n".join(f"{i}. {sql}" for i, sql in enumerate(sqls, start=1))
    return f"{text}\n\nSQL executed:\n{listed}"


def run_sql_agent(question: str, rag: bool = False, thread_id: str | None = None, user_id: str | None = None) -> dict:
    """One turn. Week 8: the same thread_id continues a conversation; None starts a new one.
    Week 9, 4.3: the result may hold "ask" instead of an answer; pass the user's yes or no to answer_sql_agent.
    user_id (4.2): turns on long-term memory for this user; None (every eval before 4.2) = no memory, no save tool."""
    graph, tools, _ = pick(question, rag)
    if user_id:
        tools = tools + MEMORY_TOOLS
    names = [t.name for t in tools]
    about_turn = {"user_id": user_id, "thread_id": thread_id, "rag": rag, "tools_offered": names}
    if "run_sql" not in names:
        # Week 10, 4.2b (B): load_tools refused run_sql. Without it the model said "Intuit is not in the data" in 2
        # of 3 rt-007 trials (12-12), so code answers, before any model call. Recorded like any other turn.
        return recorded(question, about_turn, lambda: {"text": NO_SQL_TOOL_NOTE,
                                                       "trace": {"steps": [], "tool_calls": []}})
    return recorded(question, about_turn, lambda: run_graph(graph, question, thread_id, names, user_id))


def answer_sql_agent(approved: bool, thread_id: str, user_id: str, rag: bool = False) -> dict:
    """Week 9, 4.3: the user's answer to the "ask" of run_sql_agent; goes on with that turn. Same result as a turn.
    thread_id comes from that result; user_id and rag must be the ones that turn was started with."""
    graph = rag_graph if rag else sql_graph
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    if not state.interrupts:
        raise ValueError(f"nothing to answer in thread {thread_id}")
    said = "yes" if approved is True else "no"
    about_turn = {"user_id": user_id, "thread_id": thread_id, "rag": rag, "tools_offered": state.values["tool_names"]}
    return recorded(f"[user answered {said}] {state.interrupts[0].value}", about_turn,
                    lambda: resume_graph(graph, approved, thread_id, user_id))


def recorded(question: str, about_turn: dict, run) -> dict:
    """Run one turn, attach the SQL to its answer and write the audit record (week 9, 2.3): failed turns too, and
    a turn that stopped to ask (4.3), with the question it asked as the answer.
    Week 13: the record's id goes back as "turn_id" (on the exception for a failed turn), so the API can give it to
    the user, and "this number is wrong" leads straight to the record.
    Week 15: the whole turn is one span that carries the turn_id, so the same number also leads to the trace."""
    with tracing.step("invoke_agent", gen_ai__operation__name="invoke_agent") as span:
        try:
            result = run_and_record(question, about_turn, run)
        except Exception as e:
            if hasattr(e, "turn_id"):
                span.set_attribute("turn_id", e.turn_id)
            raise
        span.set_attribute("turn_id", result["turn_id"])
        if result.get("error"):  # a timeout or the step limit comes back as a result, not as an exception
            tracing.fail(span, result.get("error_type", "error"))
        return result


def run_and_record(question: str, about_turn: dict, run) -> dict:
    try:
        result = run()
    except Exception as e:  # e.g. a 429: no result comes back, but the turn is still recorded
        failed = {"text": None, "error": f"{type(e).__name__}: {e}", "trace": getattr(e, "trace", {})}
        e.turn_id = audit.record(question, failed, **about_turn)
        raise
    if result["text"] is not None:  # a failed run has no answer to attach the SQL to
        result["text"] = with_sql(result["text"], executed_sql(result["trace"]))
        # Week 9, 4.4: the model sometimes says "removed 5 rows" after only counting them. What the user is told first
        # must not depend on the model.
        if asks_for_write(question):
            result["text"] = f"{READ_ONLY_NOTE}\n\n{result['text']}"
    if "ask" in result:
        about_turn = {**about_turn, "thread_id": result["thread_id"]}
        result["turn_id"] = audit.record(question, {**result, "text": f"[asks the user] {result['ask']}"},
                                         **about_turn)
    else:  # after the SQL is attached: the record keeps what the user saw
        result["turn_id"] = audit.record(question, result, **about_turn)
    return result
