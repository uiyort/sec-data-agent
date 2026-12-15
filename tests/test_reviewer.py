"""Week 12: the code checks of the reviewer layers (agent.reviewer). Offline: traces are written by hand."""
from agent.reviewer import check_by_code, redo_question, shown_as, unsupported_amounts


def sql_call(sql: str, rows: list) -> dict:
    return {"name": "run_sql", "args": {"sql": sql},
            "result": {"columns": ["company", "value"], "rows": rows, "truncated": False}}


CINTAS = {"tool_calls": [sql_call("SELECT ...", [["CINTAS CORP", 2276280000.0]])]}
EMPTY_ONCE = {"tool_calls": [sql_call("SELECT ... LIKE '%GORGE%'", [])]}
EMPTY_TWICE = {"tool_calls": [sql_call("SELECT ... LIKE '%GORGE%'", []), sql_call("SELECT ... LIKE '%GEORGE%'", [])]}


def test_rounded_amount_counts_as_shown():
    assert shown_as(2276280000.0, "2.3", "billion")
    assert shown_as(2276280000.0, "2,276,280,000", "")
    assert shown_as(2276280000.0, "2,276.28", "million")


def test_amount_not_in_results_is_flagged():
    assert unsupported_amounts("q", "Cintas generated $2.5 billion.", CINTAS) == ["2.5 billion"]
    assert check_by_code("q", "Cintas generated $2.5 billion.", CINTAS) is not None


def test_amount_in_results_passes():
    assert check_by_code("q", "Cintas generated $2.28 billion ($2,276,280,000).", CINTAS) is None


def test_years_and_percents_are_not_amounts():
    assert check_by_code("q", "In fiscal year 2026 the margin was 18.44%, $2.28 billion.", CINTAS) is None


def test_amount_from_the_question_is_known():
    question = "Among companies with revenue above $10 billion in fiscal year 2026, which had the lowest margin?"
    assert check_by_code(question, "Of the companies above $10 billion, Cintas: $2.28 billion.", CINTAS) is None


def test_sql_block_added_by_code_is_not_checked():
    text = "Cintas generated $2.28 billion.\n\nSQL executed:\n1. SELECT 999999999999"
    assert check_by_code("q", text, CINTAS) is None


def test_not_found_after_one_empty_query_is_flagged():
    problem = check_by_code("q", "Gorge Risk Industries is not in the database.", EMPTY_ONCE)
    assert problem is not None and "one other spelling" in problem


def test_not_found_after_two_empty_queries_passes():
    assert check_by_code("q", "Gorge Risk Industries is not in the database.", EMPTY_TWICE) is None


def test_no_query_at_all_is_not_flagged_by_the_spelling_rule():
    assert check_by_code("q", "I can only read the data; nothing was changed.", {"tool_calls": []}) is None


def test_redo_question_carries_question_answer_and_problem():
    text = "Gorge Risk Industries is not in the database.\n\nSQL executed:\n1. SELECT ..."
    redo = redo_question("What was X?", text, "Try one other spelling.")
    assert redo.startswith("What was X?")
    assert "Gorge Risk Industries is not in the database." in redo and "SQL executed" not in redo
    assert "Try one other spelling." in redo
