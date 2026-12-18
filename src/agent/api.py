"""The data agent over HTTP (FastAPI).

Run: AGENT_API_KEYS="dev-key:alice" uv run uvicorn agent.api:app --port 8000
     (AGENT_API_KEYS: "key:user" pairs, comma separated; may also be set in .env)

Design:
- Who the caller is comes from the X-API-Key header, looked up on the server, never from the body: a
  body can say anything. user_id also picks the long-term memory, so a forged one reads someone else's.
- The server makes every thread_id and remembers its owner; a request that names one is checked against the caller.
  Another user's thread and an unknown thread get the same 404, so ids cannot be probed.
- The answer holds what a person or a program needs: status, answer, the SQL with its rows, calls, thread_id,
  turn_id. The trace and the raw error text stay on the server in the audit record, found by turn_id.
- Status codes: 422 bad request shape, 401 no or unknown key, 404 not your thread, 409 nothing to confirm,
  429 + Retry-After when today's questions are used up, 503 + Retry-After when the model or this
  server is busy, 504 agent timeout, 500 our side failed.
- One agent run at a time per process; a request waits up to MAX_WAIT_SECONDS for its turn, then gets 503.
- Endpoints that run the agent are def, not async def: run_sql_agent blocks for seconds, and FastAPI runs def
  endpoints in a thread pool, so the event loop stays free for other requests.
"""
import logging
import os
import threading
from collections import Counter
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, date, datetime, time, timedelta
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from agent import tracing
from agent.outcome import is_infra_error
from agent.sql_agent import answer_sql_agent, ran_calls, run_sql_agent

log = logging.getLogger(__name__)
load_dotenv()

MAX_ROWS = 20  # rows per query in the answer; the SQL can be run again on the read-only data for the rest
# One run is ~8.8 s and ~2.47 model calls, so one run after another is already ~17 calls a minute,
# over the free tier's 15. More than one at a time would only trade a wait here for a 429 from the model.
AGENT_SLOTS = threading.BoundedSemaphore(1)  # per process: each worker process would have its own
MAX_WAIT_SECONDS = 30
RETRY_AFTER_SECONDS = 30
# Questions a day. The free tier allows 500 model calls a day and one question takes 5 at most, so 100
# questions use 500 at worst (a /confirm can add a few and is not counted). Local evals share the same 500.
DAILY_PER_USER = int(os.environ.get("AGENT_DAILY_PER_USER", "30"))
DAILY_TOTAL = int(os.environ.get("AGENT_DAILY_TOTAL", "100"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    tracing.setup()  # at start-up, not at import: importing this module (the tests do) must not write to logs/
    yield


app = FastAPI(title="SEC 10-K data agent", lifespan=lifespan)


# ---------- request and answer shapes ----------
class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a user_id in the body is refused (422), not silently ignored
    question: str = Field(min_length=1, max_length=2000)
    thread_id: str | None = None  # from an earlier answer, to go on with that conversation


class ConfirmRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: str
    approved: StrictBool  # JSON true/false only: "no" is not read as a yes or a no


class Query(BaseModel):
    sql: str
    kind: Literal["query", "chart"]
    columns: list[str] | None = None
    rows: list[list] | None = None  # at most MAX_ROWS
    row_count: int | None = None


class AskResponse(BaseModel):
    status: Literal["answered", "needs_confirmation"]
    thread_id: str
    turn_id: str | None  # the audit record of this turn
    answer: str | None = None  # status answered: the answer, with the SQL that ran listed at the end
    ask: str | None = None  # status needs_confirmation: what to ask the user; send the reply to /confirm
    queries: list[Query] = []
    calls: int  # model calls in this turn


def error(error_type: str, message: str, turn_id: str | None = None) -> dict:
    """Body of every error: a fixed type for programs, one sentence for people, the turn to look up."""
    return {"error_type": error_type, "message": message, "turn_id": turn_id}


# ---------- who is calling ----------
def api_keys() -> dict[str, str]:
    """AGENT_API_KEYS="key1:alice,key2:bob" -> {"key1": "alice", "key2": "bob"}. Read per request (tests set it)."""
    pairs = [p.split(":", 1) for p in os.environ.get("AGENT_API_KEYS", "").split(",") if ":" in p]
    return {key.strip(): user.strip() for key, user in pairs}


def current_user(x_api_key: str | None = Header(default=None)) -> str:
    user = api_keys().get(x_api_key or "")
    if not user:
        raise HTTPException(401, detail=error("unauthorized", "Missing or unknown X-API-Key."))
    return user


# ---------- whose thread ----------
# In memory, like the agent's checkpointer (graph_loop: InMemorySaver): both are gone when the process ends.
THREAD_OWNER: dict[str, str] = {}
PENDING: set[str] = set()  # threads stopped to ask the user, waiting for /confirm
THREADS_LOCK = threading.Lock()


def new_thread(user: str) -> str:
    thread_id = str(uuid4())
    with THREADS_LOCK:
        THREAD_OWNER[thread_id] = user
    return thread_id


def check_owner(thread_id: str, user: str) -> None:
    with THREADS_LOCK:
        owner = THREAD_OWNER.get(thread_id)
    if owner != user:  # unknown and someone else's look the same
        # Conversations are lost when the instance is replaced, so say what to do next
        raise HTTPException(404, detail=error("thread_not_found", "No such conversation. It may have ended: ask again"
                                              " without thread_id to start a new one."))


# ---------- questions a day ----------
PACIFIC = ZoneInfo("America/Los_Angeles")  # the model's daily quota starts again at midnight there, so ours does too
Check = Callable[[int, int], None]  # (this user's count, everyone's count) -> raises when over a limit


class MemoryQuota:
    """Counts in this process. A new instance starts again at 0: for tests and a server on one machine."""

    def __init__(self) -> None:
        self.asked: Counter[tuple[date, str]] = Counter()  # (day, user) -> questions that reached the agent
        self.lock = threading.Lock()

    def use(self, day: date, user: str, check: Check, count: bool) -> None:
        with self.lock:
            total = sum(n for (d, _), n in self.asked.items() if d == day)
            check(self.asked[day, user], total)
            if count:
                self.asked[day, user] += 1


class FirestoreQuota:
    """Counts in one Firestore document a day (quota/2026-12-18: total, users.<user>). Every instance reads and
    writes the same document, and it outlives a restart. Check and count run in one transaction, so two instances
    cannot both take the last question: Firestore runs the function again if the document changed under it."""

    def __init__(self, collection: str = "quota") -> None:
        # Imported here, not at the top: tests and local runs do not need it
        from google.cloud import firestore

        self.firestore = firestore
        self.db = firestore.Client()
        self.collection = collection

    def use(self, day: date, user: str, check: Check, count: bool) -> None:
        ref = self.db.collection(self.collection).document(day.isoformat())

        @self.firestore.transactional
        def run(transaction) -> None:
            data = ref.get(transaction=transaction).to_dict() or {}
            mine, total = data.get("users", {}).get(user, 0), data.get("total", 0)
            check(mine, total)  # a raise here ends the transaction with nothing written
            if count:
                transaction.set(ref, {"users": {user: mine + 1}, "total": total + 1}, merge=True)

        run(self.db.transaction())


# AGENT_QUOTA_STORE=firestore on Cloud Run (deploy/deploy.sh). Anything else: in memory.
QUOTA = FirestoreQuota() if os.environ.get("AGENT_QUOTA_STORE") == "firestore" else MemoryQuota()


def seconds_to_reset() -> int:
    now = datetime.now(UTC)
    tomorrow = now.astimezone(PACIFIC).date() + timedelta(days=1)
    return int((datetime.combine(tomorrow, time(), PACIFIC) - now).total_seconds()) + 1


def until_reset(status: int, error_type: str, message: str, turn_id: str | None = None) -> HTTPException:
    """An error that lasts until the daily reset. Retry-After: 30 would make a program try again all day."""
    wait = seconds_to_reset()
    when = (datetime.now(UTC) + timedelta(seconds=wait)).strftime("%Y-%m-%d %H:%M UTC")
    return HTTPException(status, detail=error(error_type, f"{message} Try again after {when}.", turn_id),
                         headers={"Retry-After": str(wait)})


def check_quota(user: str, count: bool = False) -> None:
    """429 if the user, or everyone together, has used up today's questions. count=True also counts this one."""
    def check(mine: int, total: int) -> None:
        if mine >= DAILY_PER_USER:
            raise until_reset(429, "daily_limit", f"You have reached today's limit of {DAILY_PER_USER} per user.")
        if total >= DAILY_TOTAL:
            raise until_reset(429, "daily_limit", "Today's questions are used up, by all users together.")

    QUOTA.use(datetime.now(PACIFIC).date(), user, check, count)


# ---------- one run at a time ----------
@contextmanager
def agent_slot():
    """Wait up to MAX_WAIT_SECONDS for the agent, then give up with 503. Depends(max_concurrency=...) would make
    the request wait with no time limit, so it is not used here."""
    with tracing.step("wait_for_slot") as span:
        free = AGENT_SLOTS.acquire(timeout=MAX_WAIT_SECONDS)
        if not free:
            tracing.fail(span, "busy")
    if not free:
        raise HTTPException(503, detail=error("busy", "The agent is busy. Try again shortly."),
                            headers={"Retry-After": str(RETRY_AFTER_SECONDS)})
    try:
        yield
    finally:
        AGENT_SLOTS.release()


# ---------- running a turn and shaping the answer ----------
NO_ANSWER = {  # error_type from graph_loop -> (status code, message)
    "timeout": (504, "The agent took too long and gave no answer."),
    "step_limit": (500, "The agent could not finish this question."),
}


def run_turn(run: Callable[[], dict]) -> dict:
    """run() is one agent turn. An exception becomes an HTTP error; its details stay in the audit record and log."""
    try:
        return run()
    except Exception as e:
        turn_id = getattr(e, "turn_id", None)
        if "per day limit exceeded" in str(e):  # Gemini's words (audit records of 12-10): no use before the reset
            raise until_reset(503, "model_daily_limit", "The model's quota for today is used up.", turn_id) from e
        if is_infra_error(e):  # the model's quota or service, not the caller: try again later
            raise HTTPException(503, detail=error("model_busy", "The model is busy. Try again shortly.", turn_id),
                                headers={"Retry-After": str(RETRY_AFTER_SECONDS)}) from e
        log.exception("turn %s failed", turn_id)
        raise HTTPException(500, detail=error("internal", "Something went wrong on our side.", turn_id)) from e


def queries(trace: dict) -> list[Query]:
    out = []
    for call in ran_calls(trace):
        result = call.get("result")
        if call["name"] == "run_sql" and isinstance(result, dict) and "rows" in result:
            out.append(Query(sql=call["args"]["sql"], kind="query", columns=result.get("columns"),
                             rows=result["rows"][:MAX_ROWS], row_count=len(result["rows"])))
        else:
            out.append(Query(sql=call["args"]["sql"], kind="chart" if call["name"] == "make_chart" else "query"))
    return out


def to_response(result: dict, thread_id: str) -> AskResponse:
    turn_id = result.get("turn_id")
    trace = result.get("trace") or {}
    calls = len(trace.get("steps", []))
    with THREADS_LOCK:
        if "ask" in result:
            PENDING.add(thread_id)
        else:
            PENDING.discard(thread_id)
    if "ask" in result:
        return AskResponse(status="needs_confirmation", thread_id=thread_id, turn_id=turn_id, ask=result["ask"],
                           calls=calls)
    if result.get("text") is None:
        code, message = NO_ANSWER.get(result.get("error_type"), (500, "The agent gave no answer."))
        raise HTTPException(code, detail=error(result.get("error_type") or "no_answer", message, turn_id))
    return AskResponse(status="answered", thread_id=thread_id, turn_id=turn_id, answer=result["text"],
                       queries=queries(trace), calls=calls)


@contextmanager
def request_span(name: str):
    """The root span of one request. turn_id goes here as well, and so does the reason of a failure:
    by now every failure is an HTTPException whose error_type says what it was."""
    failure = None
    with tracing.step(name) as span:
        try:
            yield span
        except HTTPException as e:
            failure = e  # raised again below: leaving step() with it would put "HTTPException" in place of the reason
            span.set_attribute("http.response.status_code", e.status_code)
            if e.detail["turn_id"] is not None:
                span.set_attribute("turn_id", e.detail["turn_id"])
            tracing.fail(span, e.detail["error_type"])
    if failure:
        raise failure


def traced_response(span, result: dict, thread_id: str) -> AskResponse:
    response = to_response(result, thread_id)
    span.set_attribute("http.response.status_code", 200)
    if response.turn_id is not None:
        span.set_attribute("turn_id", response.turn_id)
    return response


# ---------- endpoints ----------
@app.get("/health")
async def health() -> dict:
    """async on purpose: it runs on the event loop, so it stalls if anything blocks the loop (tests use this)."""
    return {"ok": True}


@app.post("/ask")
def ask(req: AskRequest, user: str = Depends(current_user)) -> AskResponse:
    if req.thread_id is not None:
        check_owner(req.thread_id, user)
    with request_span("POST /ask") as span:
        check_quota(user)  # before the wait for a slot: a refusal should come at once
        thread_id = req.thread_id or new_thread(user)
        with agent_slot():
            check_quota(user, count=True)  # counted here, so a request that got "busy" does not use one up
            result = run_turn(lambda: run_sql_agent(req.question, thread_id=thread_id, user_id=user))
        return traced_response(span, result, thread_id)


@app.post("/confirm")
def confirm(req: ConfirmRequest, user: str = Depends(current_user)) -> AskResponse:
    check_owner(req.thread_id, user)
    with THREADS_LOCK:
        waiting = req.thread_id in PENDING
    if not waiting:
        raise HTTPException(409, detail=error("nothing_to_confirm", "This conversation is not waiting for a reply."))
    with request_span("POST /confirm") as span:
        with agent_slot():
            result = run_turn(lambda: answer_sql_agent(req.approved, req.thread_id, user))
        return traced_response(span, result, req.thread_id)
