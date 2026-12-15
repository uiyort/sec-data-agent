"""Retrieval eval for find_company: no chat model, only the search itself (exercises.md 2.3).

Run: uv run python -X utf8 evals/run_company_eval.py
The answer key in cases_company_v0.jsonl was picked by reading all 342 names in the DB, not from the retriever's output.

Reported:
- recall@k: share of the expected names found in the top k candidates, averaged over cases that have an answer.
- confirmations: right (the one expected name) / wrong (anything else, incl. any confirmation for a company not in the DB).
"""
from pathlib import Path

from run_eval import load_cases

from agent.company_search import K, search
from agent.runlog import tee_to_log

CASES_FILE = Path("evals/cases_company_v0.jsonl")
KS = (1, 3, K)


def recall_at(expected: list[str], candidates: list[str], k: int) -> float:
    return len(set(expected) & set(candidates[:k])) / len(expected)


def confirmation(expected: list[str], confirmed: str | None) -> str:
    """'none' (nothing confirmed), 'right' (the single expected name), or 'wrong'."""
    if confirmed is None:
        return "none"
    return "right" if expected == [confirmed] else "wrong"


def main() -> None:
    cases = load_cases(CASES_FILE)
    recalls = {k: [] for k in KS}
    confirmations = {"right": 0, "wrong": 0, "none": 0}
    for case in cases:
        result = search(case["query"])
        expected = case["expected"]
        conf = confirmation(expected, result["confirmed"])
        confirmations[conf] += 1
        scores = ""
        if expected:
            for k in KS:
                recalls[k].append(recall_at(expected, result["candidates"], k))
            scores = "  ".join(f"r@{k} {recalls[k][-1]:.2f}" for k in KS)
        print(f"{case['id']} {case['category']:<22} {case['query']!r:<22} {result['method']:<9} "
              f"confirm {conf:<5} {scores}")
        print(f"    candidates: {result['candidates']}")
    print("-" * 80)
    answered = len(recalls[1])
    print("  ".join(f"recall@{k} {sum(v) / answered:.2f}" for k, v in recalls.items()), f"(over {answered} cases)")
    print(f"confirmations: right {confirmations['right']}  wrong {confirmations['wrong']}  none {confirmations['none']}")


if __name__ == "__main__":
    with tee_to_log("run_company_eval", header=f"{CASES_FILE.name}"):
        main()
