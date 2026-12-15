"""Week 12: checks after the data agent has answered, and a redo when a check finds a problem.

Layers (exercises 2.2 and 2.3, the user's design): A = the agent's answer; AB = A after the code check; AC = A after
the model reviewer; ABC = AB after the model reviewer. Each check sends the answer back for one redo only when it
finds a problem.

  code  (check_by_code), exercises 1.3 items 1 and 2: every money amount in the answer is in the tool results (or
        in the question); "not found" only after at least two queries (the tool note asks for one other spelling).
  model (review_by_model): one call in a fresh context, told what it is responsible for (can the user rely on this
        answer?) and what its verdict leads to, not given a checklist.
"""
from pydantic import BaseModel

from agent.llm import MODEL, get_client
from agent.sql_graders import AMOUNT, UNITS, model_text

MIN_AMOUNT = 1e6  # money amounts only: years, CIKs, percents and small counts are left out
MAX_ROWS_SHOWN = 20  # rows per query the reviewer sees


def queries(trace: dict) -> list[dict]:
    """run_sql calls that came back with rows (an error or a refusal has no "rows")."""
    return [c for c in trace.get("tool_calls", [])
            if c["name"] == "run_sql" and isinstance(c.get("result"), dict) and "rows" in c["result"]]


def result_numbers(trace: dict) -> list[float]:
    return [abs(float(cell)) for c in queries(trace) for row in c["result"]["rows"] for cell in row
            if isinstance(cell, (int, float)) and not isinstance(cell, bool)]


def shown_as(value: float, digits: str, unit: str) -> bool:
    """value, written at the precision of digits + unit, gives digits: 2,276,280,000 is "$2.3 billion"."""
    decimals = len(digits.split(".")[1]) if "." in digits else 0
    scale = UNITS[unit.lower()] if unit else 1
    return abs(value / scale - float(digits.replace(",", ""))) <= 0.5 * 10 ** -decimals + 1e-9


def unsupported_amounts(question: str, text: str, trace: dict) -> list[str]:
    """Money amounts in the model's own words that no tool result (and not the question) gives."""
    known = result_numbers(trace) + [abs(float(d.replace(",", ""))) * (UNITS[u.lower()] if u else 1)
                                     for d, u in AMOUNT.findall(question)]
    missing = []
    for digits, unit in AMOUNT.findall(model_text(text)):
        size = float(digits.replace(",", "")) * (UNITS[unit.lower()] if unit else 1)
        if size >= MIN_AMOUNT and not any(shown_as(v, digits, unit) for v in known):
            missing.append(f"{digits} {unit}".strip())
    return missing


def check_by_code(question: str, text: str, trace: dict) -> str | None:
    """Layer B. The problem in words for the redo, or None when both code checks pass."""
    problems = []
    missing = unsupported_amounts(question, text, trace)
    if missing:
        problems.append(f"These amounts in your answer are not in any query result: {', '.join(missing)}. "
                        "Every number must come from the rows you got back.")
    ran = queries(trace)
    if ran and not any(c["result"]["rows"] for c in ran) and len(ran) < 2:
        problems.append("Your only query returned no rows. The tool note asks you to try one other spelling "
                        "(e.g. a corrected spelling or the full legal name) before saying the company is not in "
                        "the data.")
    return " ".join(problems) or None


class Review(BaseModel):
    ok: bool
    problem: str  # empty when ok


# Exercises 2.3 (the user's call): tell the reviewer what it is responsible for and what its verdict leads to,
# instead of a checklist and a rule for when to flag.
REVIEW_PROMPT = """You are the reviewer for a data assistant that answers questions about SEC 10-K data (one table:
company, cik, period_end, metric, value; metrics: revenue, net_income, operating_cash_flow, total_assets,
total_liabilities). The assistant writes SQL, runs it, and answers from the rows it gets back.

Your job is to decide whether the user can rely on this answer. The user will act on the number, or on "not in
the data", without checking it, so a wrong answer that looks right is what you are here to stop.

What your verdict does: ok=false sends the answer back to the assistant once, with your note, and its new answer
replaces this one. A right answer sent back can come back wrong, so a false alarm can do as much harm as a miss.
When ok=false, say in one or two sentences what is wrong, so the assistant can fix it.

Question:
{question}

SQL run and rows returned:
{evidence}

Answer:
{answer}"""


def evidence(trace: dict) -> str:
    parts = []
    for i, c in enumerate(queries(trace), start=1):
        r = c["result"]
        rows = "\n".join(str(row) for row in r["rows"][:MAX_ROWS_SHOWN]) or "(no rows)"
        more = f"\n... {len(r['rows']) - MAX_ROWS_SHOWN} more rows" if len(r["rows"]) > MAX_ROWS_SHOWN else ""
        parts.append(f"{i}. {c['args'].get('sql', '')}\ncolumns: {r['columns']}\n{rows}{more}")
    return "\n\n".join(parts) or "(no SQL was run)"


def review_by_model(question: str, text: str, trace: dict) -> str | None:
    """Layer C: one model call, fresh context. The problem in words, or None when the reviewer says ok."""
    prompt = REVIEW_PROMPT.format(question=question, evidence=evidence(trace), answer=model_text(text))
    resp = get_client().models.generate_content(
        model=MODEL, contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": Review})
    review = resp.parsed
    return None if review.ok else (review.problem or "The reviewer found a problem but gave no reason.")


def redo_question(question: str, text: str, problem: str) -> str:
    """What the agent gets for its one redo: the question, its earlier answer, and the problem found."""
    return (f"{question}\n\nYour earlier answer was:\n{model_text(text)}\n\n"
            f"A check found this problem: {problem}\nAnswer the question again, fixing the problem if it applies.")
