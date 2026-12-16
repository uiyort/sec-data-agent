"""Long-term memory eval v0 (week 8, 4.2): is a preference saved when it should be, and used in a new thread?

Run: uv run python -X utf8 evals/run_memory_eval.py              (the eval: TRIALS per case)
     add --only mem-001,mem-004 to run some cases
     add --control to skip "first" and "preset": no preference is ever saved. A case with a "unit" must then
     FAIL, or its grader cannot tell an answer that used the preference from one that did not.
Output goes to logs/run_memory_eval.log; transcripts to logs/evals/<timestamp>.json.

Each trial is a new user (a fresh user_id), so trials never see each other's preferences. Per case:
  preset   put this unit into the store directly (no model call): the starting state
  first    a message in thread 1; then "stored" is checked: the unit in the store afterwards (null = nothing saved)
  first_expected  grades the answer to "first" as well (a message with both a preference and a question)
  question a question in a NEW thread of the same user, graded with sql_graders.grade (with "unit" if present)
A trial passes when every check its case has passes. Every turn needs an answer first (agent.outcome): a turn that
timed out saved nothing, and would pass mem-002. No check failed, but the API failed in some turn: UNTESTED.
The simulated user says yes whenever the agent asks to save (week 9, 4.3), so a save that was wrong (mem-002) still
shows up as one.
"""
import sys
import time
from uuid import uuid4

from run_eval import load_cases, save_transcripts

from agent import cost, tracing
from agent.llm import MODEL
from agent.memory import KEY, NAMESPACE, STORE, get_unit
from agent.outcome import attempt, combine, summary, verdict
from agent.runlog import tee_to_log
from agent.sql_agent import answer_sql_agent, run_sql_agent
from agent.sql_graders import grade
from agent.sql_tool import DB_PATH

CASES_FILE = "evals/cases_memory_v0.jsonl"
TRIALS = 3
CONTROL = "--control" in sys.argv
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
SLEEP_SECONDS = 20  # free tier: 15 requests/minute


def turn(question: str, user_id: str) -> dict:
    """One turn in a new thread; an error becomes a result instead of stopping the run."""
    def run() -> dict:
        result = run_sql_agent(question, thread_id=str(uuid4()), user_id=user_id)
        asked = []
        while "ask" in result:
            asked.append(result["ask"])
            result = answer_sql_agent(True, result["thread_id"], user_id)
        return {**result, "asked": asked}

    return attempt(run)


def check_answer(result: dict, expected: dict, question: str) -> str:
    return verdict(result, lambda: grade(result["text"], expected, DB_PATH, question, result["trace"]))


def run_trial(case: dict) -> dict:
    user_id = f"eval-{uuid4()}"
    record = {"case_id": case["id"], "user_id": user_id, "turns": [], "checks": {}}
    if "preset" in case and not CONTROL:
        STORE.put((NAMESPACE, user_id), KEY, {"unit": case["preset"]})
    if "first" in case and not CONTROL:
        result = turn(case["first"], user_id)
        record["turns"].append({"question": case["first"], **result})
        record["stored"] = stored = get_unit(STORE, user_id)
        record["checks"]["stored"] = verdict(result, lambda: stored == case["stored"])
        if "first_expected" in case:
            record["checks"]["first_answer"] = check_answer(result, case["first_expected"], case["first"])
        time.sleep(SLEEP_SECONDS)
    if "question" in case:
        result = turn(case["question"], user_id)
        record["turns"].append({"question": case["question"], **result})
        record["checks"]["answer"] = check_answer(result, case["expected"], case["question"])
    record["verdict"] = combine(record["checks"].values())
    steps = [s for t in record["turns"] for s in t["trace"].get("steps", [])]
    record["cost"] = cost.estimate_cost(MODEL, sum(s["input_tokens"] for s in steps),
                                        sum(s["output_tokens"] for s in steps))
    return record


def evaluate(cases: list[dict]) -> None:
    records = []
    for case in cases:
        for trial in range(1, TRIALS + 1):
            time.sleep(SLEEP_SECONDS)
            r = run_trial(case)
            records.append(r)
            errors = [t["error"][:80] for t in r["turns"] if t.get("error")]
            stored = f"  stored {r['stored']}" if "stored" in r else ""
            print(f"{case['id']} trial {trial}: {r['verdict']}  {r['checks']}{stored}"
                  + (f"  ERROR {errors}" if errors else ""))
        print(f"{case['id']}  {summary([r['verdict'] for r in records if r['case_id'] == case['id']])}"
              f"  ({case['category']})")
    print(f"TOTAL  {summary([r['verdict'] for r in records])}"
          f"  cost ${sum(r['cost'] for r in records):.5f}")
    print(f"Transcripts saved to {save_transcripts(records)}")


if __name__ == "__main__":
    tracing.setup()  # week 15: one trace per turn, in logs/traces.jsonl
    cases = [c for c in load_cases(CASES_FILE) if ONLY is None or c["id"] in ONLY]
    with tee_to_log("run_memory_eval", f"{MODEL} · {CASES_FILE} · {TRIALS} trials · control {CONTROL} · only {ONLY}"):
        evaluate(cases)
