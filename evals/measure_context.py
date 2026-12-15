"""Week 7, 3.1: what does the model read at each step? Split every step's input tokens by source.

Run: uv run python -X utf8 evals/measure_context.py            (no RAG: sql_graph)
     uv run python -X utf8 evals/measure_context.py --rag      (rag_graph)
Output goes to logs/measure_context.log.

How it counts:
- "actual" is the input_tokens the API reported for that model call (usage_metadata), the number we pay for.
- The parts are counted with the countTokens API on their text (free, outside the generation quota):
  system prompt, the question, the model's own earlier tool calls (as JSON), and the tool results (the JSON
  string the model receives).
- Tool declarations are NOT counted from text: the first try counted their JSON text (1,343 tokens) and the parts
  came out ~650 more than the actual total, because the API sends declarations in a more compact form. Instead,
  "tools+format" = step 1 actual - system - question: at step 1 there is nothing else, so the rest is the tool
  declarations plus the API's own wrapping. It is the same at every step (same tools, same prompt).
- "other" is actual minus the parts. If it is large, the split is not trustworthy and must not be used.
- Per-tool sizes (text estimate, only to compare the tools with each other) are printed once at the start.
"""
import json
import sys
import time
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.graph_loop import RECURSION_LIMIT, TIMEOUT_SECONDS
from agent.llm import MODEL, get_client
from agent.loop import with_retry
from agent.runlog import tee_to_log
from agent.sql_agent import pick

RAG = "--rag" in sys.argv
QUESTIONS = [
    "Draw a chart comparing the revenue of Paychex, Cintas and Intuit for fiscal years ending in 2026.",
    "By how much did Paychex's revenue grow from fiscal year 2025 to fiscal year 2026, in percent?",  # sql-021
    "What was Procter & Gamble's net profit margin in fiscal year 2026?",  # sql-003
]
SLEEP_SECONDS = 5  # free tier: 15 generation requests per minute
PARTS = ["system", "tools+format", "question", "model calls", "tool results", "other"]

_counted: dict[str, int] = {}


def count(text: str) -> int:
    """countTokens for one text, cached: the system prompt and tool declarations are the same at every step."""
    if not text:
        return 0
    # Week 8, 3.1: a message's .text is a str subclass (TextAccessor); google-genai sends it as an empty request
    # and answers total_tokens=None. Convert here, once, instead of at every caller (week 7 did str() at one).
    text = str(text)
    if text not in _counted:
        total = with_retry(get_client().models.count_tokens, model=MODEL, contents=text).total_tokens
        if total is None:  # never let a missing count become 0 or a TypeError somewhere else
            raise RuntimeError(f"countTokens gave no total for {text[:60]!r}")
        _counted[text] = total
    return _counted[text]


def tool_declarations(tools: list) -> str:
    """What the model is told about each tool: name, description, argument schema (JSON text, an approximation)."""
    decls = [{"name": t.name, "description": t.description, "parameters": t.args_schema.model_json_schema()}
             for t in tools]
    return json.dumps(decls)


def run(graph, question: str, tools: list) -> list:
    """Run one question and return the whole history (same config as graph_loop.run_graph)."""
    config = {"recursion_limit": RECURSION_LIMIT, "configurable": {"thread_id": str(uuid4())}}
    final = graph.invoke(
        {"messages": [HumanMessage(question)], "deadline": time.monotonic() + TIMEOUT_SECONDS,
         "tool_names": [t.name for t in tools]},  # week 8: one graph per agent, the tools are picked per turn
        config=config,
    )
    return final["messages"]


def split_steps(messages: list, system: str) -> list[dict]:
    """One row per model call: the tokens of everything the model read before it answered."""
    rows = []
    tools_and_format = None
    for i, m in enumerate(messages):
        if not isinstance(m, AIMessage):
            continue
        before = messages[:i]
        row = {
            "system": count(system),
            "tools+format": 0,  # filled in below, from step 1
            "question": sum(count(str(b.text)) for b in before if isinstance(b, HumanMessage)),
            "model calls": sum(count(json.dumps(b.tool_calls)) for b in before if isinstance(b, AIMessage)),
            "tool results": sum(count(b.content) for b in before if isinstance(b, ToolMessage)),
        }
        row["actual"] = m.usage_metadata["input_tokens"]
        if tools_and_format is None:  # step 1: only system, tools and question were sent
            tools_and_format = row["actual"] - row["system"] - row["question"]
        row["tools+format"] = tools_and_format
        row["other"] = row["actual"] - sum(row[p] for p in PARTS[:-1])  # actual minus the parts
        row["calls"] = ", ".join(c["name"] for c in m.tool_calls) or "(answer)"
        rows.append(row)
    return rows


def print_table(rows: list[dict]) -> None:
    print(f"{'step':<5}{'actual':>7}" + "".join(f"{p:>14}" for p in PARTS) + "   then calls")
    for n, r in enumerate(rows, start=1):
        print(f"{n:<5}{r['actual']:>7}" + "".join(f"{r[p]:>14}" for p in PARTS) + f"   {r['calls']}")
    total = sum(r["actual"] for r in rows)
    shares = "  ".join(f"{p} {sum(r[p] for r in rows) / total:.0%}" for p in PARTS)
    print(f"TOTAL input {total}  |  {shares}")


def main() -> None:
    for question in QUESTIONS:
        graph, tools, system = pick(question, RAG)  # week 7, 3.3: the tools depend on the question
        print(f"\nQ: {question}")
        print("tool declarations, text estimate:",
              ", ".join(f"{t.name} {count(tool_declarations([t]))}" for t in tools))
        rows = split_steps(run(graph, question, tools), system)
        print_table(rows)
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    with tee_to_log("measure_context", f"{MODEL} · rag {RAG}"):
        main()
