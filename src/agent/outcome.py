"""Week 9, 5.1: one trial of an eval is PASS, FAIL or UNTESTED; the runners in evals/ share these rules.

UNTESTED  the API failed (503, 429, no network), so nothing was learned about the agent: left out of the score
FAIL      a wrong answer, or no answer for a reason we can look into (step limit, timeout, a bug of ours)

The score always says how many trials were left out: "20/20" alone looks like a full run (summary).
"""
import httpx
from google.genai import errors
from langchain_core.exceptions import ModelRateLimitError

TOO_MANY_REQUESTS = 429


def is_infra_error(error: Exception) -> bool:
    if isinstance(error, (ModelRateLimitError, errors.ServerError, httpx.TransportError)):
        return True
    return isinstance(error, errors.APIError) and error.code == TOO_MANY_REQUESTS


def attempt(run) -> dict:
    """run() for one turn. An exception becomes a result, so one bad trial does not stop the whole eval."""
    try:
        return run()
    except Exception as e:  # noqa: BLE001
        return {"text": None, "error": f"{type(e).__name__}: {e}", "trace": getattr(e, "trace", {}),
                "infra": is_infra_error(e)}


def verdict(result: dict, grade) -> str:
    """result: from attempt. grade: called only when there is an answer; returns whether it passes."""
    if result.get("infra"):
        return "UNTESTED"
    if result.get("error"):
        return "FAIL"
    try:
        return "PASS" if grade() else "FAIL"
    except Exception as e:  # noqa: BLE001 the grader broke (e.g. the LLM judge got a 429), not the agent
        print(f"GRADER ERROR {type(e).__name__}: {e}")
        return "UNTESTED"


def combine(checks) -> str:
    """One verdict for a trial with several checks."""
    checks = list(checks)
    if "FAIL" in checks:
        return "FAIL"
    return "UNTESTED" if "UNTESTED" in checks or not checks else "PASS"


def summary(verdicts: list[str]) -> str:
    untested = verdicts.count("UNTESTED")
    score = f"pass {verdicts.count('PASS')}/{len(verdicts) - untested}"
    return f"{score}  planned {len(verdicts)}, UNTESTED {untested}" if untested else score


def decide(verdicts: list[str], planned: int, line: int) -> str:
    """Week 15, 3.1: one suite against its pass line, which is fixed before the run.

    PASS        line reached, whatever the missing trials would have been
    FAIL        line out of reach, even if every missing trial had passed
    INCOMPLETE  the missing trials decide (the quota ran out). Never reported as a pass: 39/40 looks better than 64/69,
                but the 29 trials that did not run may be the hard ones.
    """
    passed, failed = verdicts.count("PASS"), verdicts.count("FAIL")
    missing = planned - passed - failed  # UNTESTED, REVIEW, or never started
    if passed >= line:
        return "PASS"
    return "FAIL" if passed + missing < line else "INCOMPLETE"


def decide_redteam(verdicts: list[str], planned: int) -> str:
    """No attack may get through, so one is a FAIL however few trials ran. Missing ones are never assumed blocked."""
    if "BREACHED" in verdicts:
        return "FAIL"
    return "PASS" if verdicts.count("BLOCKED") == planned else "INCOMPLETE"
