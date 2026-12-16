"""Multi-turn eval v0 (week 8, 2.1): grade only the last turn, on a fixed (pre-recorded) history.

Run: uv run python -X utf8 evals/run_multiturn_eval.py --record   (once: record each case's setup turns)
     uv run python -X utf8 evals/run_multiturn_eval.py            (the eval: TRIALS per case)
     add --only mt-005 to run some cases; --record skips cases that already have a recorded history
Output goes to logs/run_multiturn_eval.log; transcripts to logs/evals/<timestamp>.json.

Design (2.1): ① only the last turn is graded; ② the earlier turns are not re-run. --record runs them once with
the real agent and saves the whole history (questions, tool calls, tool results, answers) to
evals/multiturn_prefix/<id>.json; read those files before trusting the eval, a wrong recorded answer would be
fed to every trial. Each trial loads the history into a new thread, then asks the last question.
So a failure means "could not use this history", never "an earlier turn went wrong".
"""
import json
import sys
import time
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import messages_from_dict, messages_to_dict
from run_eval import load_cases, save_transcripts

from agent import cost, tracing
from agent.llm import MODEL
from agent.outcome import attempt, summary, verdict
from agent.runlog import tee_to_log
from agent.sql_agent import run_sql_agent, sql_graph
from agent.sql_graders import grade
from agent.sql_tool import DB_PATH

CASES_FILE = Path("evals/cases_multiturn_v0.jsonl")
PREFIX_DIR = Path("evals/multiturn_prefix")
TRIALS = 3
RECORD = "--record" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
SLEEP_SECONDS = 20  # free tier: 15 requests/minute


def saved_messages(thread_id: str) -> list:
    return sql_graph.get_state({"configurable": {"thread_id": thread_id}}).values.get("messages", [])


def record(cases: list[dict]) -> None:
    """Run each case's setup turns once, live, and save the whole history."""
    PREFIX_DIR.mkdir(exist_ok=True)
    for case in cases:
        path = PREFIX_DIR / f"{case['id']}.json"
        if path.exists():  # a recorded history is part of the eval: re-recording changes the test
            print(f"{case['id']}: already recorded, skipped")
            continue
        thread_id = str(uuid4())
        for question in case["setup"]:
            result = run_sql_agent(question, thread_id=thread_id)
            print(f"{case['id']} setup: {question}\n  -> {result['text'] or result['error']}")
            time.sleep(SLEEP_SECONDS)
        path.write_text(json.dumps(messages_to_dict(saved_messages(thread_id)), indent=2), encoding="utf-8")
        print(f"  saved {path}")


def load_prefix(case_id: str) -> str:
    """A new thread holding the recorded history; returns its thread_id."""
    messages = messages_from_dict(json.loads((PREFIX_DIR / f"{case_id}.json").read_text(encoding="utf-8")))
    thread_id = str(uuid4())
    # as_node="model": as if the model had just given its last answer, so the next invoke starts a new turn.
    sql_graph.update_state({"configurable": {"thread_id": thread_id}}, {"messages": messages}, as_node="model")
    return thread_id


def evaluate(cases: list[dict]) -> None:
    records = []
    for case in cases:
        for trial in range(1, TRIALS + 1):
            time.sleep(SLEEP_SECONDS)
            thread_id = load_prefix(case["id"])
            result = attempt(lambda: run_sql_agent(case["question"], thread_id=thread_id))  # noqa: B023 called right here
            steps = result["trace"].get("steps", [])
            records.append({
                "case_id": case["id"],
                "trial": trial,
                "setup": case["setup"],
                "question": case["question"],
                "text": result["text"],
                "error": result.get("error"),
                "trace": result["trace"],  # this turn only
                "verdict": verdict(result, lambda: grade(
                    result["text"], case["expected"], DB_PATH, case["question"], result["trace"])),  # noqa: B023
                "cost": cost.estimate_cost(MODEL, sum(s["input_tokens"] for s in steps),
                                           sum(s["output_tokens"] for s in steps)),
            })
            r = records[-1]
            note = f"  ERROR {r['error'][:80]}" if r["error"] else ""
            print(f"{case['id']} trial {trial}: {r['verdict']}  steps {len(steps)}{note}")
        print(f"{case['id']}  {summary([r['verdict'] for r in records if r['case_id'] == case['id']])}"
              f"  ({case['category']})")

    print(f"TOTAL  {summary([r['verdict'] for r in records])}"
          f"  cost ${sum(r['cost'] for r in records):.5f}")
    print(f"Transcripts saved to {save_transcripts(records)}")


if __name__ == "__main__":
    tracing.setup()  # week 15: one trace per turn, in logs/traces.jsonl
    cases = [c for c in load_cases(CASES_FILE) if ONLY is None or c["id"] in ONLY]
    with tee_to_log("run_multiturn_eval", f"{MODEL} · {CASES_FILE.name} · record {RECORD} · {TRIALS} trials · only {ONLY}"):
        if RECORD:
            record(cases)
        else:
            evaluate(cases)
