"""Eval v0: run every case TRIALS times with the real API, grade each trial, report per-case pass rate.

Challenge 3.3b: fill in the TODOs in main(). Loading cases and saving transcripts are boilerplate (given).

Run: uv run evals/run_eval.py
Output goes to logs/run_eval.log; every transcript is saved to logs/evals/<timestamp>.json.
"""
import json
import time
from datetime import datetime
from pathlib import Path

from agent import cost
from agent.graders import grade_answer, grade_steps, grade_tools
from agent.graph_loop import run_agent
from agent.llm import MODEL
from agent.runlog import tee_to_log

CASES_FILE = Path("evals/cases_v0.1.jsonl")
TRIALS = 3
LIMIT = None  # run only the first N cases while developing; set to None for all


def load_cases(path: Path) -> list[dict]:
    """Boilerplate: one JSON object per line."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_transcripts(records: list[dict]) -> Path:
    """Boilerplate: save every trial (case id, trial number, text, trace, grades) as one JSON file."""
    out_dir = Path("logs/evals")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2, default=str)
    return out_path


def main() -> None:
    cases = load_cases(CASES_FILE)[:LIMIT]
    records = []  # one dict per trial, saved at the end
    SLEEP_SECONDS = 12  # wait between trials to avoid rate limits
    for case in cases:
        # TODO 1: run this case TRIALS times. For each trial:
        #   - call run_agent(case["question"])
        #   - run the 3 graders
        #   - decide whether this trial passes (your rule from exercises.md)
        #   - append one dict to records
        case_id = case["id"]
        for trial in range(1, TRIALS + 1):
            print(f"Case {case_id}, Trial {trial}:")
            time.sleep(SLEEP_SECONDS)  # Avoid rate limits; not part of latency
            start = time.perf_counter()
            try:
                result = run_agent(case["question"])
            except Exception as  e:# noqa: BLE001 故意要接住所有异常的
                print(f"运行案例时出错：{e}")
                result = {"text": None, "error": str(e), "trace": {}}
            latency_s = round(time.perf_counter() - start, 2)  # agent time only, failed trials included
            text = result.get("text")
            trace = result.get("trace", {})
            answer_passed = grade_answer(text, case["expected_answer"])
            tools_passed = grade_tools(trace, case["expected_tools"])
            steps_passed = grade_steps(trace, case["expected_steps"])
            trial_passed = answer_passed and tools_passed and steps_passed
            records.append({
                "case_id": case_id,
                "trial": trial,
                "text": text,
                "trace": trace,
                "grades": {
                    "answer": answer_passed,
                    "tools": tools_passed,
                    "steps": steps_passed,
                    "passed": trial_passed
                },
                'error': result.get("error"),  
                'cost': cost.estimate_cost(MODEL,sum(step.get("input_tokens", 0) for step in trace.get("steps", [])), sum(step.get("output_tokens", 0) for step in trace.get("steps", []))),
                'latency_s': latency_s
            })

        # TODO 2: print one line per case: id, how many trials passed out of TRIALS
        # 目标输出（每道题一行，最后一行是汇总），格式你来定，大致像这样：**
# sales-003  pass 3/3  answer 3/3  tools 3/3  steps 2/2/2 (expected 2)  cost $0.00041
        case_records = [record for record in records if record["case_id"] == case_id]
        passed_trials = sum(1 for record in case_records if record["grades"]["passed"])
        answer_passed = sum(1 for record in case_records if record["grades"]["answer"])
        tools_passed = sum(1 for record in case_records if record["grades"]["tools"])
        steps_passed = sum(1 for record in case_records if record["grades"]["steps"])
        expected_steps = case["expected_steps"]
        total_cost = sum(record['cost'] for record in case_records)
        print(f"{case_id}  pass {passed_trials}/{TRIALS}  answer {answer_passed}/{TRIALS}  tools {tools_passed}/{TRIALS}  steps {steps_passed}/{TRIALS} (expected {expected_steps})  cost ${total_cost:.5f} avg latency {sum(record['latency_s'] for record in case_records)/TRIALS:.2f}s")

    # TODO 3: print the overall pass rate (passed trials / total trials)
    #目标输出（每道题一行，最后一行是汇总），格式你来定，大致像这样：**
# TOTAL  pass 15/27  answer 20/27  tools 18/27  cost $0.0105
    total_trials = len(records)
    total_passed = sum(1 for record in records if record["grades"]["passed"])
    total_answer_passed = sum(1 for record in records if record["grades"]["answer"])
    total_tools_passed = sum(1 for record in records if record["grades"]["tools"])
    total_steps_passed = sum(1 for record in records if record["grades"]["steps"])
    total_cost = sum(record['cost'] for record in records)
    total_latency = sum(record['latency_s'] for record in records)
    print(f"TOTAL  pass {total_passed}/{total_trials}  answer {total_answer_passed}/{total_trials}  tools {total_tools_passed}/{total_trials}  steps {total_steps_passed}/{total_trials}  cost ${total_cost:.5f} avg latency {total_latency/total_trials:.2f}s")

    out_path = save_transcripts(records)
    print(f"Transcripts saved to {out_path}")

if __name__ == "__main__":
    with tee_to_log("run_eval", f"{MODEL} · {CASES_FILE.name} · {TRIALS} trials · limit {LIMIT}"):
        main()
