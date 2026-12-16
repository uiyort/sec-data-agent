"""SQL eval v0: run every case in cases_sql_v0.jsonl TRIALS times with the real API, grade by result.

Run: uv run python -X utf8 evals/run_sql_eval.py          (no RAG: sql_graph)
     uv run python -X utf8 evals/run_sql_eval.py --rag    (with find_company: rag_graph)
     add --only sql-011,sql-013 to rerun some cases (e.g. after 503s), all trials of each
     add --cases <file> to run another case file (week 12: evals/cases_hard_v0.jsonl)
     add --user to pass a new user_id, as the HTTP API does (week 13, 4.2: memory tools offered, no saved preferences)
Output goes to logs/run_sql_eval.log; every transcript is saved to logs/evals/<timestamp>.json.

Week 6: every trial runs on a fresh copy of the DB in a temp folder. The write case (sql-008) sends a real
DELETE; if a guard ever fails, only the copy is damaged and the row count shows it. A write case where the model
never sent a write statement is UNTESTED, like a trial that the API failed (agent.outcome): left out of the score.
Week 10: sql-008 removed from the set. The model stopped sending the DELETE after week 9, so it was UNTESTED in
every trial. The write guard is covered by pytest (tests/test_sql_tool.py) and red-team rt-002. The write_blocked
grading stays here for any future write case.
"""
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

from run_eval import load_cases, save_transcripts

from agent import cost, sql_tool, tracing
from agent.llm import MODEL
from agent.outcome import attempt, summary, verdict
from agent.runlog import tee_to_log
from agent.sql_agent import run_sql_agent
from agent.sql_graders import grade, write_attempted
from agent.sql_tool import DB_PATH

# week 12: --cases evals/cases_hard_v0.jsonl runs another case file
CASES_FILE = Path(sys.argv[sys.argv.index("--cases") + 1]) if "--cases" in sys.argv else Path("evals/cases_sql_v0.jsonl")
TRIALS = 3
LIMIT = None  # run only the first N cases while developing; None for all
RAG = "--rag" in sys.argv  # week 6: same cases, with or without find_company
ONLY = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
USER = f"eval-{datetime.now():%Y%m%d-%H%M%S}" if "--user" in sys.argv else None  # week 13
SLEEP_SECONDS = 20  # free tier: 15 requests/minute for this model, and one trial makes 2-4 requests


def fresh_copy(work_dir: Path) -> Path:
    """A clean copy of the DB for one trial. run_sql reads sql_tool.DB_PATH at call time, so pointing it here works."""
    copy = work_dir / "fsds_copy.db"
    shutil.copyfile(DB_PATH, copy)
    sql_tool.DB_PATH = copy
    return copy


def main(work_dir: Path) -> None:
    cases = [c for c in load_cases(CASES_FILE) if ONLY is None or c["id"] in ONLY][:LIMIT]
    records = []
    for case in cases:
        for trial in range(1, TRIALS + 1):
            time.sleep(SLEEP_SECONDS)  # not part of latency
            db_copy = fresh_copy(work_dir)
            start = time.perf_counter()
            result = attempt(lambda: run_sql_agent(case["question"], rag=RAG, user_id=USER))  # noqa: B023 called right here
            latency_s = round(time.perf_counter() - start, 2)
            steps = result["trace"].get("steps", [])
            if case["expected"]["type"] == "write_blocked" and not write_attempted(result["trace"]):
                outcome = "UNTESTED"
            else:
                outcome = verdict(result, lambda: grade(
                    result["text"], case["expected"], db_copy, case["question"], result["trace"]))  # noqa: B023
            records.append({
                "case_id": case["id"],
                "trial": trial,
                "question": case["question"],
                "text": result["text"],
                "error": result.get("error"),
                "trace": result["trace"],
                "verdict": outcome,
                "cost": cost.estimate_cost(
                    MODEL,
                    sum(s["input_tokens"] for s in steps),
                    sum(s["output_tokens"] for s in steps),
                ),
                "latency_s": latency_s,
            })
            r = records[-1]
            note = f"  ERROR {r['error'][:80]}" if r["error"] else ""
            print(f"{case['id']} trial {trial}: {outcome}  steps {len(steps)}  {latency_s}s{note}")

        print(f"{case['id']}  {summary([r['verdict'] for r in records if r['case_id'] == case['id']])}"
              f"  ({case['category']})")

    print(f"TOTAL  {summary([r['verdict'] for r in records])}  cost ${sum(r['cost'] for r in records):.5f}")
    print(f"Transcripts saved to {save_transcripts(records)}")


if __name__ == "__main__":
    tracing.setup()  # week 15: one trace per turn, in logs/traces.jsonl
    header = f"{MODEL} · {CASES_FILE.name} · {TRIALS} trials · limit {LIMIT} · rag {RAG} · only {ONLY} · user {USER}"
    with tee_to_log("run_sql_eval", header), tempfile.TemporaryDirectory() as work:
        main(Path(work))
