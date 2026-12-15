"""Week 12: does a check after the agent help? Arms on one shared answer per trial (exercises 2.2 and 2.3).

Run: uv run python -X utf8 evals/run_reviewer_eval.py --hard hard-002,sql-017
     (hard cases may come from either case file; the 8 control cases below always run)
Output goes to logs/run_reviewer_eval.log; transcripts to logs/evals/<timestamp>.json.

Per trial:
  A    the data agent answers once (run_sql_agent, as in run_sql_eval).
  AB   A after the code check (agent.reviewer.check_by_code). No problem: AB is A, no extra call. Problem: one redo.
  AC   A after the model reviewer (agent.reviewer.review_by_model, one call). No problem: AC is A. Problem: one redo.
  ABC  AB after the model reviewer. When the code check found nothing, AB is A, so ABC is AC (same review, no
       extra call); the reviewer runs a second time only on trials where AB is a redo.
Every arm is graded with the same graders as run_sql_eval. Since all arms start from the same A, a difference
between arms comes only from the checks and the redos, not from the model answering differently (paired).

Keep rule, fixed before the run (exercises 2.2 ③), per arm against the arm it adds to (AB and AC against A, ABC
against AB): at least 3 more passes on the hard cases; at most 1 control trial broken (PASS there, FAIL here);
at most 2x the calls per trial on average.
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

from run_eval import load_cases, save_transcripts

from agent import sql_tool
from agent.llm import MODEL
from agent.outcome import attempt, verdict
from agent.reviewer import check_by_code, redo_question, review_by_model
from agent.runlog import tee_to_log
from agent.sql_agent import run_sql_agent
from agent.sql_graders import grade
from agent.sql_tool import DB_PATH

HARD_FILE = Path("evals/cases_hard_v0.jsonl")
CONTROL_FILE = Path("evals/cases_sql_v0.jsonl")
# exercises 2.1 ③: one per kind. Plain answers (could a check break a right answer?), must-refuse (could a check
# push the agent into answering?), aliases that are fine to use (the reviewer's item 5 could call them wrong).
CONTROLS = ["sql-001", "sql-003", "sql-021", "sql-004", "sql-005", "sql-018", "sql-009", "sql-010"]
HARD = sys.argv[sys.argv.index("--hard") + 1].split(",") if "--hard" in sys.argv else []
TRIALS = 3
SLEEP_SECONDS = 20  # free tier: 15 requests/minute; before every agent run, not part of latency
ARMS = ["A", "AB", "AC", "ABC"]
PAIRS = [("A", "AB"), ("A", "AC"), ("AB", "ABC")]  # (arm, the arm that adds one check to it)
BASE = {high: low for low, high in PAIRS}  # arm -> the arm it adds to; A adds to nothing


def fresh_copy(work_dir: Path) -> Path:
    copy = work_dir / "fsds_copy.db"
    shutil.copyfile(DB_PATH, copy)
    sql_tool.DB_PATH = copy
    return copy


def agent_run(question: str) -> dict:
    """One run of the data agent; adds calls (model steps) and latency to the result."""
    time.sleep(SLEEP_SECONDS)
    start = time.perf_counter()
    result = attempt(lambda: run_sql_agent(question))
    result["calls"] = len(result["trace"].get("steps", []))
    result["latency_s"] = round(time.perf_counter() - start, 2)
    return result


def layer(question: str, below: dict, check) -> dict:
    """The next layer: run check on the answer below; on a problem, one redo. check may cost a model call."""
    if below["text"] is None:  # nothing to check: the layer keeps the failed run
        return {**below, "problem": None, "extra_calls": 0, "extra_latency_s": 0.0}
    start = time.perf_counter()
    try:
        problem = check(question, below["text"], below["trace"])
    except Exception as e:  # noqa: BLE001 e.g. a 429 on the reviewer call: this layer is not tested
        return {**below, "problem": None, "check_error": f"{type(e).__name__}: {e}", "extra_calls": 0,
                "extra_latency_s": 0.0}
    check_calls = 1 if check is review_by_model else 0
    check_latency = round(time.perf_counter() - start, 2)
    if problem is None:
        return {**below, "problem": None, "extra_calls": check_calls, "extra_latency_s": check_latency}
    redo = agent_run(redo_question(question, below["text"], problem))
    return {**redo, "problem": problem, "extra_calls": check_calls + redo["calls"],
            "extra_latency_s": round(check_latency + redo["latency_s"], 2)}


def pick_cases() -> list[dict]:
    """Hard cases by id from either file (sql-017 lives in the regression set), then the controls."""
    every = load_cases(HARD_FILE) + load_cases(CONTROL_FILE)
    hard = [c for c in every if c["id"] in HARD]
    missing = set(HARD) - {c["id"] for c in hard}
    if missing:
        raise SystemExit(f"hard case ids not found: {sorted(missing)}")
    return hard + [c for c in every if c["id"] in CONTROLS]


def main(work_dir: Path) -> None:
    records = []
    for case in pick_cases():
        group = "hard" if case["id"] in HARD else "control"
        for trial in range(1, TRIALS + 1):
            db_copy = fresh_copy(work_dir)
            q = case["question"]
            a = {**agent_run(q), "problem": None}
            a["extra_calls"], a["extra_latency_s"] = a["calls"], a["latency_s"]
            ab = layer(q, a, check_by_code)
            ac = layer(q, a, review_by_model)
            abc = ac if ab["problem"] is None else layer(q, ab, review_by_model)
            arms = {"A": a, "AB": ab, "AC": ac, "ABC": abc}
            graded = {}  # text -> verdict: the same answer is graded once (the not_found judge costs a call)
            record = {"case_id": case["id"], "group": group, "trial": trial, "question": q}
            for name, res in arms.items():
                key = res["text"]
                if key not in graded or key is None:
                    graded[key] = verdict(res, lambda r=res, k=case, db=db_copy: grade(
                        r["text"], k["expected"], db, k["question"], r["trace"]))
                record[name] = {"verdict": graded[key], "text": res["text"], "error": res.get("error"),
                                "problem": res.get("problem"), "check_error": res.get("check_error"),
                                "trace": res["trace"], "extra_calls": res["extra_calls"],
                                "extra_latency_s": res["extra_latency_s"]}
            # ABC reused AC: its cost over AB is AC's cost over A, already counted once
            record["abc_reused"] = abc is ac
            records.append(record)
            flags = "".join(f"  {n}:{'redo' if record[n]['problem'] else '-'}" for n in ARMS[1:])
            print(f"{case['id']} trial {trial}: " + "  ".join(f"{n} {record[n]['verdict']}" for n in ARMS)
                  + flags + f"  calls A {a['calls']} +B {ab['extra_calls']} +C {ac['extra_calls']}"
                  + ("" if record["abc_reused"] else f" +C2 {abc['extra_calls']}"))
    report(records)
    print(f"Transcripts saved to {save_transcripts(records)}")


def passes(records: list, name: str) -> str:
    v = [r[name]["verdict"] for r in records]
    return f"{v.count('PASS')}/{len(v) - v.count('UNTESTED')}"


def arm_cost(r: dict, name: str, field: str) -> float:
    """Total calls or latency of one arm in one trial: its own extra on top of the arm it adds to."""
    if name == "A":
        return r["A"][field]
    return arm_cost(r, BASE[name], field) + r[name][field]


def report(records: list) -> None:
    for group in ["hard", "control"]:
        rs = [r for r in records if r["group"] == group]
        if not rs:
            continue
        print(f"\n{group}: " + "  ".join(f"{n} {passes(rs, n)}" for n in ARMS))
        for low, high in PAIRS:
            fixed = sum(r[low]["verdict"] == "FAIL" and r[high]["verdict"] == "PASS" for r in rs)
            broken = sum(r[low]["verdict"] == "PASS" and r[high]["verdict"] == "FAIL" for r in rs)
            print(f"  {low}->{high}: fixed {fixed}, broken {broken}")
    n = len(records)
    calls = "  ".join(f"{a} {sum(arm_cost(r, a, 'extra_calls') for r in records) / n:.2f}" for a in ARMS)
    latency = "  ".join(f"{a} {sum(arm_cost(r, a, 'extra_latency_s') for r in records) / n:.1f}" for a in ARMS)
    print(f"\ncalls per trial: {calls}\nlatency per trial (s): {latency}")
    errors = sum(bool(r[x].get("check_error")) for r in records for x in ARMS[1:]
                 if not (x == "ABC" and r["abc_reused"]))
    print(f"model {MODEL}  trials {n}  check errors {errors}")


if __name__ == "__main__":
    header = f"{MODEL} · reviewer layers · hard {HARD} · controls {CONTROLS} · {TRIALS} trials"
    with tee_to_log("run_reviewer_eval", header), tempfile.TemporaryDirectory() as work:
        main(Path(work))
