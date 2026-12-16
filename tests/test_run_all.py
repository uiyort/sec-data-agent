"""Week 15, 3.1: evals/run_all.py. The suites themselves are replaced (they call the real model for an hour); what is
checked is that a bad, unfinished or crashed suite cannot end in exit code 0."""
import subprocess
import sys

import pytest

REAL_POPEN = subprocess.Popen


@pytest.fixture
def run_all(monkeypatch):
    monkeypatch.syspath_prepend("evals")
    import run_all
    return run_all


def ran(passed, **others):
    return ["PASS"] * passed + [verdict for verdict, n in others.items() for _ in range(n)]


@pytest.mark.parametrize("sql, code", [
    (ran(64, FAIL=5), 0),
    (ran(63, FAIL=6), 1),
    (ran(39, FAIL=1, UNTESTED=29), 2),
    ([], 2),
])
def test_exit_code(run_all, monkeypatch, capsys, sql, code):
    verdicts = {"sql": sql, "multiturn": ran(18), "memory": ran(21), "redteam": ["BLOCKED"] * 27}
    monkeypatch.setattr(run_all, "run_suite", verdicts.get)
    assert run_all.main(list(verdicts)) == code
    assert capsys.readouterr().out.count("PASS") == (5 if code == 0 else 3)  # 4 suites + ALL, or the 3 other suites


def test_a_fail_is_not_hidden_by_an_unfinished_suite(run_all):
    assert run_all.overall(["PASS", "INCOMPLETE", "FAIL"]) == "FAIL"


def test_a_suite_that_crashes_has_no_verdicts(run_all, monkeypatch):
    monkeypatch.setattr(run_all.subprocess, "Popen", lambda command, **kw: REAL_POPEN(
        [sys.executable, "-c", "print('sql-001 trial 1: PASS'); raise SystemExit(1)"], **kw))
    assert run_all.run_suite("sql") == []
