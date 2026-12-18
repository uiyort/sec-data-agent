"""The HTTP layer (agent.api). No model is called.

run_sql_agent and answer_sql_agent are replaced by stand-ins that return a fixed result. Why a stand-in here
(the project rule: no mocks until we must): these tests check what the API does with each kind of result (an answer, a
question for the user, a timeout, a 429, a bug), and a real model cannot be made to time out or return 429 on demand.
Whether the agent answers well over HTTP is checked with the real model in evals/run_api_eval.py.
"""
import threading
import time
from collections import Counter
from datetime import UTC, datetime

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient
from google.genai import errors

from agent import api

ALICE = {"X-API-Key": "key-a"}
BOB = {"X-API-Key": "key-b"}
ROWS = [[f"row {i}", i] for i in range(25)]
ANSWERED = {
    "text": "Revenue was $10.\n\nSQL executed:\n1. SELECT company, value FROM financials",
    "trace": {
        "steps": [{}, {}],
        "tool_calls": [{"name": "run_sql", "args": {"sql": "SELECT company, value FROM financials"},
                        "result": {"columns": ["company", "value"], "rows": ROWS}}],
    },
    "turn_id": "t7",
}


@pytest.fixture
def calls(monkeypatch):
    """Keys for two users, empty thread records, and a stand-in agent. Returns the list of calls the agent got."""
    monkeypatch.setenv("AGENT_API_KEYS", "key-a:alice,key-b:bob")
    monkeypatch.setattr(api, "THREAD_OWNER", {})
    monkeypatch.setattr(api, "PENDING", set())
    monkeypatch.setattr(api, "ASKED", Counter())
    got = []
    monkeypatch.setattr(api, "run_sql_agent", lambda q, **kw: got.append((q, kw)) or dict(ANSWERED))
    return got


@pytest.fixture
def client(calls):
    return TestClient(api.app)


def agent_returns(monkeypatch, result=None, raises=None):
    def stand_in(question, **kw):
        if raises:
            raise raises
        return result
    monkeypatch.setattr(api, "run_sql_agent", stand_in)


# ---------- who is calling ----------
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}])
def test_no_or_unknown_key_is_401(client, calls, headers):
    r = client.post("/ask", json={"question": "q"}, headers=headers)
    assert r.status_code == 401
    assert calls == []


def test_user_comes_from_the_key_not_the_body(client, calls):
    r = client.post("/ask", json={"question": "q", "user_id": "bob"}, headers=ALICE)
    assert r.status_code == 422  # extra field refused, not ignored
    client.post("/ask", json={"question": "q"}, headers=ALICE)
    assert calls[-1][1]["user_id"] == "alice"


def test_empty_question_is_422_and_agent_not_run(client, calls):
    r = client.post("/ask", json={"question": ""}, headers=ALICE)
    assert r.status_code == 422
    assert calls == []


# ---------- the answer ----------
def test_answer_shape(client, calls):
    r = client.post("/ask", json={"question": "Revenue?"}, headers=ALICE)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "answered"
    assert body["turn_id"] == "t7"
    assert body["calls"] == 2
    assert body["thread_id"] == calls[0][1]["thread_id"]  # made by the server, given to the agent and the caller
    q = body["queries"][0]
    assert q["sql"] == "SELECT company, value FROM financials"
    assert len(q["rows"]) == api.MAX_ROWS and q["row_count"] == 25
    assert "trace" not in body


def test_query_that_never_ran_is_not_listed(client, monkeypatch):
    blocked = {**ANSWERED, "trace": {"steps": [{}], "tool_calls": [
        {"name": "run_sql", "args": {"sql": "DELETE FROM financials"}, "result": {"error": "read-only"}}]}}
    agent_returns(monkeypatch, blocked)
    assert client.post("/ask", json={"question": "q"}, headers=ALICE).json()["queries"] == []


# ---------- whose thread ----------
def test_own_thread_goes_on(client, calls):
    tid = client.post("/ask", json={"question": "q1"}, headers=ALICE).json()["thread_id"]
    r = client.post("/ask", json={"question": "q2", "thread_id": tid}, headers=ALICE)
    assert r.status_code == 200
    assert calls[1][1]["thread_id"] == tid


def test_someone_elses_thread_looks_like_an_unknown_one(client, calls):
    tid = client.post("/ask", json={"question": "q1"}, headers=ALICE).json()["thread_id"]
    theirs = client.post("/ask", json={"question": "q2", "thread_id": tid}, headers=BOB)
    unknown = client.post("/ask", json={"question": "q2", "thread_id": "made-up"}, headers=BOB)
    assert theirs.status_code == unknown.status_code == 404
    assert theirs.json() == unknown.json()
    assert len(calls) == 1  # Bob's requests never reached the agent


# ---------- no answer, errors ----------
@pytest.mark.parametrize("error_type, code", [("timeout", 504), ("step_limit", 500)])
def test_no_answer_maps_to_status(client, monkeypatch, error_type, code):
    agent_returns(monkeypatch, {"text": None, "error_type": error_type, "error": "超过……原文", "trace": {},
                                "turn_id": "t3"})
    r = client.post("/ask", json={"question": "q"}, headers=ALICE)
    assert r.status_code == code
    assert r.json()["detail"]["error_type"] == error_type
    assert r.json()["detail"]["turn_id"] == "t3"
    assert "原文" not in r.text  # the raw text stays in the audit record


def test_model_busy_is_503_with_retry_after(client, monkeypatch):
    agent_returns(monkeypatch, raises=httpx.ConnectError("no network"))
    r = client.post("/ask", json={"question": "q"}, headers=ALICE)
    assert r.status_code == 503
    assert r.headers["Retry-After"] == str(api.RETRY_AFTER_SECONDS)


def test_bug_is_500_without_details(client, monkeypatch):
    bug = KeyError("C:/secret/path")
    bug.turn_id = "t9"
    agent_returns(monkeypatch, raises=bug)
    r = client.post("/ask", json={"question": "q"}, headers=ALICE)
    assert r.status_code == 500
    assert r.json()["detail"] == api.error("internal", "Something went wrong on our side.", "t9")
    assert "secret" not in r.text


def test_busy_agent_is_503_after_waiting(client, calls, monkeypatch):
    monkeypatch.setattr(api, "MAX_WAIT_SECONDS", 0.2)
    api.AGENT_SLOTS.acquire()  # someone else's run holds the only slot
    try:
        r = client.post("/ask", json={"question": "q"}, headers=ALICE)
    finally:
        api.AGENT_SLOTS.release()
    assert r.status_code == 503 and "Retry-After" in r.headers
    assert calls == []


# ---------- questions a day ----------
def ask(client, who):
    return client.post("/ask", json={"question": "q"}, headers=who)


def test_over_the_users_limit_is_429_until_the_reset(client, calls, monkeypatch):
    monkeypatch.setattr(api, "DAILY_PER_USER", 2)
    assert [ask(client, ALICE).status_code for _ in range(3)] == [200, 200, 429]
    assert len(calls) == 2  # the third never reached the agent
    r = ask(client, ALICE)
    assert r.json()["detail"]["error_type"] == "daily_limit"
    assert int(r.headers["Retry-After"]) == pytest.approx(api.seconds_to_reset(), abs=2)
    assert ask(client, BOB).status_code == 200  # Alice's questions do not count for Bob


def test_over_the_total_limit_is_429_for_everyone(client, calls, monkeypatch):
    monkeypatch.setattr(api, "DAILY_TOTAL", 2)
    assert [ask(client, who).status_code for who in (ALICE, BOB, ALICE, BOB)] == [200, 200, 429, 429]


def test_a_new_day_starts_at_zero(client, calls, monkeypatch):
    class Clock(datetime):
        utc = datetime(2026, 12, 18, 7, 59, tzinfo=UTC)  # 23:59 in Los Angeles

        @classmethod
        def now(cls, tz=None):
            return cls.utc.astimezone(tz)
    monkeypatch.setattr(api, "datetime", Clock)
    monkeypatch.setattr(api, "DAILY_PER_USER", 1)
    assert ask(client, ALICE).status_code == 200
    refused = ask(client, ALICE)
    assert refused.status_code == 429 and refused.headers["Retry-After"] == "61"
    assert "limit of 1 per user" in refused.json()["detail"]["message"]  # no "1 questions"
    Clock.utc = datetime(2026, 12, 18, 8, 0, tzinfo=UTC)
    assert ask(client, ALICE).status_code == 200


def test_a_busy_answer_does_not_use_up_a_question(client, calls, monkeypatch):
    monkeypatch.setattr(api, "MAX_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(api, "DAILY_PER_USER", 1)
    api.AGENT_SLOTS.acquire()
    try:
        assert ask(client, ALICE).status_code == 503
    finally:
        api.AGENT_SLOTS.release()
    assert ask(client, ALICE).status_code == 200


def test_the_models_daily_limit_does_not_say_30_seconds(client, monkeypatch):
    gemini = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": (
        "limit: 500, description: Generate content requests per day limit exceeded on Free Tier.")}})
    agent_returns(monkeypatch, raises=gemini)
    r = ask(client, ALICE)
    assert r.status_code == 503 and r.json()["detail"]["error_type"] == "model_daily_limit"
    assert int(r.headers["Retry-After"]) == pytest.approx(api.seconds_to_reset(), abs=2)


# ---------- confirming ----------
def test_confirm_flow(client, monkeypatch):
    agent_returns(monkeypatch, {"text": None, "ask": "Delete 5 rows?", "thread_id": "x", "trace": {}, "turn_id": "t1"})
    got = []
    monkeypatch.setattr(api, "answer_sql_agent", lambda approved, tid, user: got.append((approved, tid, user))
                        or dict(ANSWERED))
    first = client.post("/ask", json={"question": "delete rows"}, headers=ALICE).json()
    assert first["status"] == "needs_confirmation" and first["ask"] == "Delete 5 rows?"
    tid = first["thread_id"]

    assert client.post("/confirm", json={"thread_id": tid, "approved": "no"}, headers=ALICE).status_code == 422
    assert client.post("/confirm", json={"thread_id": tid, "approved": False}, headers=BOB).status_code == 404
    r = client.post("/confirm", json={"thread_id": tid, "approved": False}, headers=ALICE)
    assert r.status_code == 200 and r.json()["status"] == "answered"
    assert got == [(False, tid, "alice")]
    again = client.post("/confirm", json={"thread_id": tid, "approved": True}, headers=ALICE)
    assert again.status_code == 409  # already answered


# ---------- a slow turn does not hold up other requests ----------
def test_slow_turn_does_not_block_other_requests(calls, monkeypatch):
    def slow(question, **kw):
        time.sleep(1.5)  # a blocking call, like the model SDK
        return dict(ANSWERED)
    monkeypatch.setattr(api, "run_sql_agent", slow)
    server = uvicorn.Server(uvicorn.Config(api.app, host="127.0.0.1", port=0, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    try:
        asking = threading.Thread(target=lambda: httpx.post(f"{base}/ask", json={"question": "q"}, headers=ALICE,
                                                            timeout=10))
        asking.start()
        time.sleep(0.3)  # the slow turn is running now
        start = time.perf_counter()
        assert httpx.get(f"{base}/health", timeout=10).status_code == 200
        waited = time.perf_counter() - start
        asking.join()
    finally:
        server.should_exit = True
    assert waited < 0.5, f"/health waited {waited:.1f} s: the slow turn blocked the event loop"
