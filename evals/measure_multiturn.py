"""Week 8, 3.1: how the input grows over a conversation. One row per turn, for the turn's first model call.

Run: uv run python -X utf8 evals/measure_multiturn.py
Output goes to logs/measure_multiturn.log.

Same method as measure_context.py (week 7, 3.1): "actual" is what the API reported; the parts are counted with
countTokens on their text; "tools+format" is inferred once, from turn 1 step 1 (actual - system - question),
and every turn here offers the same tools (no chart words), so it stays the same. New part for multi-turn:
"answers", the model's final texts of earlier turns. "other" = actual - parts; a large "other" means the
split is not trustworthy.
"turn total" is the input of every model call of the turn added up: what the turn costs.
"""
import json
import time
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from measure_context import count

from agent.graph_loop import drop_old_tool_steps
from agent.llm import MODEL
from agent.runlog import tee_to_log
from agent.sql_agent import SYSTEM_PROMPT, pick, run_sql_agent, sql_graph

TURNS = [
    "What was Microsoft's revenue in fiscal year 2026?",
    "And Intuit?",
    "What about 2025?",
    "And their net income in 2025?",
    "Which of the two had the higher net profit margin in 2025?",
    "What about Cintas?",
]
SLEEP_SECONDS = 5  # free tier: 15 requests per minute
PARTS = ["system", "tools+format", "questions", "answers", "model calls", "tool results", "other"]


def split(before: list, actual: int, tools_and_format: int) -> dict:
    """The parts of one model call's input; before = the history it was sent (system prompt not included)."""
    row = {
        "system": count(SYSTEM_PROMPT),
        "tools+format": tools_and_format,
        "questions": sum(count(m.text) for m in before if isinstance(m, HumanMessage)),
        "answers": sum(count(m.text) for m in before if isinstance(m, AIMessage) and not m.tool_calls),
        "model calls": sum(count(json.dumps(m.tool_calls)) for m in before if isinstance(m, AIMessage) and m.tool_calls),
        "tool results": sum(count(m.content) for m in before if isinstance(m, ToolMessage)),
    }
    row["other"] = actual - sum(row.values())
    return row


def main() -> None:
    thread_id = str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    tools_and_format = None
    print(f"{'turn':<5}{'actual':>7}" + "".join(f"{p:>14}" for p in PARTS) + f"{'turn total':>12}{'steps':>7}")
    for n, question in enumerate(TURNS, start=1):
        assert "make_chart" not in [t.name for t in pick(question)[1]], "tools must stay the same in every turn"
        start = len(sql_graph.get_state(config).values.get("messages", []))
        result = run_sql_agent(question, thread_id=thread_id)
        messages = sql_graph.get_state(config).values["messages"]
        first = next(i for i in range(start, len(messages)) if isinstance(messages[i], AIMessage))
        actual = messages[first].usage_metadata["input_tokens"]
        if tools_and_format is None:  # turn 1, step 1: only the system prompt, the tools and the question
            tools_and_format = actual - count(SYSTEM_PROMPT) - count(question)
        row = split(drop_old_tool_steps(messages[:first]), actual, tools_and_format)  # 3.3: what was sent
        steps = result["trace"]["steps"]
        print(f"{n:<5}{actual:>7}" + "".join(f"{row[p]:>14}" for p in PARTS)
              + f"{sum(s['input_tokens'] for s in steps):>12}{len(steps):>7}")
        print(f"     Q: {question}  ->  {(result['text'] or result['error']).splitlines()[0][:110]}")
        time.sleep(SLEEP_SECONDS)


if __name__ == "__main__":
    with tee_to_log("measure_multiturn", MODEL):
        main()
