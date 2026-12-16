"""Shared by all tests."""
import pytest

from agent import tracing


@pytest.fixture(autouse=True)
def no_trace_file(monkeypatch):
    """Week 15: tests that start the real API would turn tracing on and write to logs/traces.jsonl."""
    monkeypatch.setattr(tracing, "setup", lambda: None)
