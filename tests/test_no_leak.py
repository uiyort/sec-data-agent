"""3.3: no eval answer may hide in what the model reads (week-5 lesson: a tool description leaked the answer).

If an alias from the retrieval eval ("P&G", "Olive Garden") showed up in a prompt, docstring or note, the
end-to-end RAG cases would pass because of the prompt, not because of retrieval.
"""
import json
from pathlib import Path

import pytest

from agent import chart_tool, company_search, sql_agent, sql_tool
from agent.company_search import normalize

CASES = [json.loads(line) for line in Path("evals/cases_company_v0.jsonl").read_text(encoding="utf-8").splitlines()]
ALIASES = [c["query"] for c in CASES if c["category"] != "full name or case"]  # full names are not secrets
SQL_CASES = [json.loads(line) for line in Path("evals/cases_sql_v0.jsonl").read_text(encoding="utf-8").splitlines()]
ALIASES += [c["alias"] for c in SQL_CASES if "alias" in c]  # sql-v1: held-out aliases for the end-to-end RAG cases
HARD_CASES = [json.loads(line) for line in Path("evals/cases_hard_v0.jsonl").read_text(encoding="utf-8").splitlines()]
ALIASES += [c["alias"] for c in HARD_CASES if "alias" in c]  # week 12: hard cases for the reviewer experiment

MODEL_SEES = {
    "SYSTEM_PROMPT": sql_agent.SYSTEM_PROMPT,
    "RAG_SYSTEM_PROMPT": sql_agent.RAG_SYSTEM_PROMPT,
    "run_sql docstring": sql_tool.run_sql.__doc__,
    "EMPTY_NOTE": sql_tool.EMPTY_NOTE,
    "make_chart docstring": chart_tool.make_chart.__doc__,
    "find_company docstring": company_search.find_company.__doc__,
    "CONFIRMED_NOTE": company_search.CONFIRMED_NOTE,
    "WORDS_NOTE": company_search.WORDS_NOTE,
    "EMBEDDING_NOTE": company_search.EMBEDDING_NOTE,
}


@pytest.mark.parametrize("alias", ALIASES)
def test_alias_not_in_anything_the_model_reads(alias):
    leaks = [where for where, text in MODEL_SEES.items() if f" {normalize(alias)} " in f" {normalize(text)} "]
    assert leaks == [], f"{alias!r} appears in {leaks}"
