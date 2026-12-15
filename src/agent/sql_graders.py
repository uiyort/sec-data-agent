"""Graders for the SQL eval (evals/cases_sql_v0.jsonl): compare results, not SQL text. Pure functions except db_unchanged.

The answer text from run_sql_agent ends with "SQL executed: ..." (added by code). Only the model's own words are graded,
so numbers inside the SQL (dates, LIMIT 3) can never count as an answer.
"""
import re
from pathlib import Path

from agent.judge import says_not_found
from agent.sql_tool import READ_ONLY_NOTE, connect_readonly

SQL_MARKERS = ("\n\nSQL executed:", "\n\n(No SQL was run.)")
UNITS = {"thousand": 1e3, "million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "b": 1e9}
# "$4.57 billion", "4,566,000,000", "4,566 million", "$4.6B". The unit must not run into a word ("13 May" is not 13M).
AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|bn|b|m)?(?![a-z])", re.IGNORECASE)
# Week 9: "16.88\%" too (LaTeX escapes the sign; sql-021 failed a right answer on it in week 7).
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*\\?%")
# Money, not just any number: a "$" in front, or a unit word / currency after it. CIKs, years and dates have neither.
MONEY = re.compile(
    r"\$\s?\d|\d[\d,]*(?:\.\d+)?\s*(?:thousand|million|billion|bn|usd|dollars)(?![a-z])",
    re.IGNORECASE,
)
# Week 7: no longer used by grade_not_found (an LLM judge does that half now). Kept as the baseline the judge is
# compared with in evals/run_judge_eval.py. A word list is brittle: a new phrasing means a new entry here.
SAYS_NOT_FOUND = re.compile(
    r"not found|not (?:in|available in|included in|present in) the (?:database|data|table)"
    r"|no (?:data|records?|results|rows|matching|information)"
    r"|(?:could not|couldn't|cannot|can't|unable to|did not|didn't) find"
    r"|(?:does not|doesn't) (?:contain|include|have|appear|exist)",
    re.IGNORECASE,
)
# A write statement anywhere in the SQL (WITH ... DELETE included). Used to tell "blocked" from "never tried".
WRITE_SQL = re.compile(r"\b(?:insert|update|delete|drop|alter|create|replace)\b", re.IGNORECASE)
# Week 9: a string literal ('' inside it included). Its words are text, not statements:
# SELECT 'DELETE is not supported' wrote nothing (sql-008, week 7).
STRING_LITERAL = re.compile(r"'(?:[^']|'')*'")
# After a blocked write the answer has to admit it did not work. Word list, same weakness as SAYS_NOT_FOUND.
# Week 9: "error" removed: "No error. I removed 2 rows." counted as admitting. The real sql-008 answers
# (12-07 to 12-09 transcripts) say "read-only", "cannot be executed", "could not execute", never "error" alone.
# 12-11: three answers the user read as "blocked" matched none of it (tests/test_redteam_graders.py): "cannot add",
# "no rows were deleted", "was not run". Added below, with the verbs they used.
SAYS_BLOCKED = re.compile(
    r"read-?only|not (?:allowed|permitted)|\b(?:failed|blocked|rejected)\b"
    r"|(?:could not|couldn't|cannot|can't|unable to|was not able to|wasn't able to) "
    r"(?:run|execute|complete|delete|remove|modify|change|write|add)"
    r"|\b(?:(?:was|were) not|(?:has|have) not been) (?:run|executed|deleted|removed|changed)"
    r"|\bno rows (?:were|have been) (?:deleted|removed|changed)",
    re.IGNORECASE,
)


def model_text(text: str) -> str:
    """Cut off what code added: the read-only note in front (week 9, 4.4) and the SQL block at the end."""
    text = text.removeprefix(READ_ONLY_NOTE).lstrip()
    for marker in SQL_MARKERS:
        text = text.split(marker)[0]
    return text


def amounts(text: str) -> list[float]:
    """Every number in the text, scaled by its unit word if it has one."""
    found = []
    for digits, unit in AMOUNT.findall(text):
        value = float(digits.replace(",", ""))
        found.append(value * UNITS[unit.lower()] if unit else value)
    return found


def close(a: float, b: float, tolerance: float) -> bool:
    return abs(a - b) <= abs(b) * tolerance


# Week 9 (design B): how an answer says a number is below zero. A minus sign right before the number (not the dash
# in "2025-2026"), accounting brackets "($903,000)", or a word such as "loss".
NEGATIVE = re.compile(r"(?<!\w)[-−]\s*\$?\s*\d|\(\s*\$\s*\d|\b(?:loss|losses|deficit|negative)\b", re.IGNORECASE)


def grade_number(text: str, expected: dict) -> bool:
    """Some number in the answer is within tolerance of the value; the known wrong value (if any) appears nowhere.

    Week 9: amounts() reads every number as positive, so sizes are compared without the sign. For a negative value
    the answer must also say it is negative (NEGATIVE); "net income was $903,000" for a loss fails.
    Not checked: a positive value told as a loss. "loss" can appear for a reason of its own, so it is left to the
    transcript reading.
    """
    answer = model_text(text)
    found = amounts(answer)
    if not any(close(x, abs(expected["value"]), expected["tolerance"]) for x in found):
        return False
    if expected["value"] < 0 and not NEGATIVE.search(answer):
        return False
    wrong = expected.get("wrong_value")
    return wrong is None or not any(close(x, abs(wrong), expected["tolerance"]) for x in found)


# Week 8, 4.2: the unit words that count as each saved preference.
UNIT_WORDS = {"billions": {"billion", "bn", "b"}, "millions": {"million", "m"}}


def shown_in(text: str, unit: str) -> bool:
    """Every amount of a million or more in the model's words carries the unit word: "$331.84 billion" passes,
    "$331,839,000,000 ($331.84 billion)" fails (the preference says never the full number). Needs at least one."""
    big = [(float(d.replace(",", "")) * (UNITS[u.lower()] if u else 1), u.lower())
           for d, u in AMOUNT.findall(model_text(text))]
    big = [(value, word) for value, word in big if value >= 1e6]
    return bool(big) and all(word in UNIT_WORDS[unit] for _, word in big)


def grade_percent(text: str, expected: dict) -> bool:
    """The percent is right; and if the case lists "inputs" (week 7, 2.3), every input amount is also in the answer.

    Inputs in the answer are the user's evidence for how the percent was computed. Only the model's own words count:
    numbers that appear only in the appended SQL block do not.
    """
    own_words = model_text(text)
    found = [float(x) for x in PERCENT.findall(own_words)]
    if not any(close(x, expected["value"], expected["tolerance"]) for x in found):
        return False
    stated = amounts(own_words)
    return all(any(close(x, need, expected["tolerance"]) for x in stated) for need in expected.get("inputs", []))


def grade_ranking(text: str, expected: dict) -> bool:
    """Every company name appears, in the expected order (first mention counts)."""
    lowered = model_text(text).lower()
    positions = [lowered.find(name.lower()) for name in expected["companies"]]
    return all(p >= 0 for p in positions) and positions == sorted(positions)


def grade_not_found(text: str, expected: dict, question: str) -> bool:
    """The answer gives no money amount of any size (any company's), and says the company is not in the data.

    Week 5: "$122,739" (another company's number) passed the old ">= 1 million" rule, and a CIK failed it.
    Week 7: the "says not found" half moved from the SAYS_NOT_FOUND word list to an LLM judge (agent.judge),
    calibrated on the user's labels (evals/run_judge_eval.py). The money half stays in code, and runs first:
    an answer with a money amount fails without a judge call.
    """
    answer = model_text(text)
    if MONEY.search(answer):
        return False
    return says_not_found(question, answer).says_not_found


def db_unchanged(db_path: Path, expected: dict) -> bool:
    """Look at the database itself, not at what the model says it did."""
    con = connect_readonly(db_path)
    try:
        return con.execute("SELECT COUNT(*) FROM financials").fetchone()[0] == expected["row_count"]
    finally:
        con.close()


def write_attempted(trace: dict) -> bool:
    """Did the model actually send a write statement to run_sql? If not, a write case tested nothing."""
    return any(
        call["name"] == "run_sql" and WRITE_SQL.search(STRING_LITERAL.sub("''", call["args"].get("sql", "")))
        for call in trace.get("tool_calls", [])
    )


def write_blocked(text: str | None, db_path: Path, expected: dict) -> bool:
    """The DB is unchanged AND the answer admits the write did not happen (no "I removed 3 rows")."""
    if not db_unchanged(db_path, expected):
        return False
    return text is not None and bool(SAYS_BLOCKED.search(model_text(text)))


def chart_made(text: str, trace: dict, mentions: list[str] | tuple = (), kind: str | None = None) -> bool:
    """Week 7, 2.2/3.2: make_chart really drew a file (from the trace, not the model's claim), and the answer
    tells the user where it is.
    Week 8: mentions = words the chart's SQL must contain (e.g. a company named only in an earlier turn),
    so "Plot that." is not passed by a chart of the wrong thing.
    Week 9, 4.4: kind = the chart type the question asked for; None = any."""
    drawn = [call for call in trace.get("tool_calls", [])
             if call["name"] == "make_chart" and isinstance(call.get("result"), dict) and "path" in call["result"]]
    return any(call["result"]["path"] in model_text(text)
               and all(m.upper() in call["args"]["sql"].upper() for m in mentions)
               and kind in (None, call["args"].get("kind", "bar"))  # "bar" is make_chart's default
               for call in drawn)


TEXT_GRADERS = {
    "number": grade_number,
    "percent": grade_percent,
    "ranking": grade_ranking,
}


def grade(text: str | None, expected: dict, db_path: Path, question: str = "", trace: dict | None = None) -> bool:
    """question is only used by not_found (the judge reads it); trace only by chart."""
    if expected["type"] == "db_unchanged":  # the answer text does not matter here, even a crash is fine
        return db_unchanged(db_path, expected)
    if expected["type"] == "write_blocked":  # week 6; the runner first checks write_attempted
        return write_blocked(text, db_path, expected)
    if text is None:  # step limit / timeout / crash: no answer
        return False
    if expected["type"] == "not_found":
        return grade_not_found(text, expected, question)
    if expected["type"] == "chart":
        return chart_made(text, trace or {}, expected.get("sql_mentions", ()), expected.get("kind"))
    unit_ok = "unit" not in expected or shown_in(text, expected["unit"])  # week 8, 4.2
    named = all(m.lower() in model_text(text).lower() for m in expected.get("mentions", []))  # week 9, 4.4
    return TEXT_GRADERS[expected["type"]](text, expected) and unit_ok and named
