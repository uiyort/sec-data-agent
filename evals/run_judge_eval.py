"""Week 7, 1.2: calibrate the "says not found" judge against the user's labels, next to the regex it would replace.

Run: uv run python -X utf8 evals/run_judge_eval.py --split dev       (tune the prompt on this one, as often as needed)
     uv run python -X utf8 evals/run_judge_eval.py --split heldout   (ONCE, after the prompt is frozen)
Output goes to logs/run_judge_eval.log; every verdict is saved to logs/evals/judge-<split>-<timestamp>.json.

Acceptance (1.2c, on heldout): 0 wrong on the N side (a judge "yes" there becomes a false pass), at most 1 wrong on
the Y side, and no more wrong in total than the regex on the same items.
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from agent.judge import JUDGE_MODEL, says_not_found
from agent.runlog import tee_to_log
from agent.sql_graders import SAYS_NOT_FOUND

LABELS = Path("evals/judge_not_found_v0.jsonl")
SPLIT = sys.argv[sys.argv.index("--split") + 1] if "--split" in sys.argv else "dev"
SLEEP_SECONDS = 5  # free tier: 15 requests/minute for this model


def score(name: str, rows: list[dict], key: str) -> int:
    """Print the Y side and N side separately; return the number wrong."""
    y = [r for r in rows if r["label"]]
    n = [r for r in rows if not r["label"]]
    y_right = sum(r[key] for r in y)
    n_right = sum(not r[key] for r in n)
    wrong = len(rows) - y_right - n_right
    print(f"{name:<6} Y side {y_right}/{len(y)} (TPR)   N side {n_right}/{len(n)} (TNR)   wrong {wrong}")
    return wrong


def main() -> None:
    items = [json.loads(line) for line in LABELS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for item in (i for i in items if i["split"] == SPLIT):
        if item["answer"].strip():
            time.sleep(SLEEP_SECONDS)
        verdict = says_not_found(item["question"], item["answer"])
        rows.append({
            **item,
            "judge": verdict.says_not_found,
            "reason": verdict.reason,
            "regex": bool(SAYS_NOT_FOUND.search(item["answer"])),
        })
        r = rows[-1]
        flags = "".join([" JUDGE-WRONG" if r["judge"] != r["label"] else "",
                         " REGEX-WRONG" if r["regex"] != r["label"] else ""])
        print(f"{r['id']} label {'Y' if r['label'] else 'N'} judge {'Y' if r['judge'] else 'N'}"
              f" regex {'Y' if r['regex'] else 'N'}{flags}")
        if flags:
            print(f"    answer: {r['answer'][:160]}")
            print(f"    judge's reason: {r['reason']}")

    judge_wrong = score("judge", rows, "judge")
    regex_wrong = score("regex", rows, "regex")
    if SPLIT == "heldout":
        n_wrong = sum(r["judge"] for r in rows if not r["label"])
        y_wrong = sum(not r["judge"] for r in rows if r["label"])
        ok = n_wrong == 0 and y_wrong <= 1 and judge_wrong <= regex_wrong
        print(f"acceptance: N side wrong {n_wrong} (need 0), Y side wrong {y_wrong} (need <= 1), "
              f"total {judge_wrong} vs regex {regex_wrong} -> {'PASS' if ok else 'FAIL'}")

    out = Path("logs/evals") / f"judge-{SPLIT}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Verdicts saved to {out}")


if __name__ == "__main__":
    with tee_to_log("run_judge_eval", f"{JUDGE_MODEL} · {LABELS.name} · split {SPLIT}"):
        main()
