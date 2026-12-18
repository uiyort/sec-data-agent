"""Week 13, 4.2: the same SQL cases, asked through the HTTP API instead of calling run_sql_agent directly.

Run: uv run python -X utf8 evals/run_api_eval.py
     EVAL_API_KEY=... uv run python -X utf8 evals/run_api_eval.py --url http://localhost:8000    (week 14)
     --url: ask a server that is already running, e.g. the container, instead of starting one here.
Output goes to logs/run_api_eval.log; every transcript is saved to logs/evals/<timestamp>.json.

What is compared (fixed before the run, docs/units/week13/exercises.md 4.1):
- 8 cases that grade() can judge from the answer text alone, all 3/3 in the direct run of 2026-12-12 (24/24).
- The server runs in its own process. Its API key is made up here and only put into that process's environment,
  so nothing is read from or written to .env. The user is new on every run, so it has no saved preferences.
  Known difference from the direct run: with a user, the agent is also offered the memory tools.
- 200 answered: graded by grade(). 503: UNTESTED (the model's quota, nothing learned). 504, 500, anything else: FAIL.
  429 (week 16, our own daily limit): UNTESTED too, for the same reason.
- Pass: at least 23/24, and no FAIL caused by the API layer (read every FAIL in the transcript).
"""
import argparse
import os
import secrets
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
from run_eval import load_cases, save_transcripts

from agent.llm import MODEL
from agent.outcome import summary
from agent.runlog import tee_to_log
from agent.sql_graders import grade
from agent.sql_tool import DB_PATH

CASES_FILE = Path("evals/cases_sql_v0.jsonl")
CASE_IDS = ["sql-001", "sql-002", "sql-003", "sql-004", "sql-007", "sql-010", "sql-012", "sql-020"]
TRIALS = 3
SLEEP_SECONDS = 20  # free tier: 15 requests/minute, one trial makes 2-4 requests
CLIENT_TIMEOUT = 120  # longer than the agent's own 30 s timeout plus the 30 s wait for a slot


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(key: str, user: str, port: int) -> subprocess.Popen:
    """Boilerplate: uvicorn in its own process, with only this run's key in its environment."""
    env = {**os.environ, "AGENT_API_KEYS": f"{key}:{user}"}
    # a 500's traceback ends up in this file; the child keeps its own copy of the handle after the with block
    with Path("logs/api_server.log").open("a", encoding="utf-8") as server_log:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "agent.api:app", "--host", "127.0.0.1", "--port", str(port)],
            env=env, stdout=server_log, stderr=subprocess.STDOUT)
    for _ in range(60):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return server
        except httpx.TransportError:
            time.sleep(0.5)
    server.kill()
    raise RuntimeError("server did not start")


def outcome(response: httpx.Response, case: dict) -> str:
    """The 4.1 ③ rules."""
    if response.status_code in (429, 503):
        return "UNTESTED"
    if response.status_code != 200:
        return "FAIL"
    body = response.json()
    if body["status"] != "answered":  # none of these cases should ask for confirmation
        return "FAIL"
    return "PASS" if grade(body["answer"], case["expected"], DB_PATH, case["question"]) else "FAIL"


def main(base_url: str, key: str) -> None:
    cases = [c for c in load_cases(CASES_FILE) if c["id"] in CASE_IDS]
    records = []
    with httpx.Client(base_url=base_url, headers={"X-API-Key": key}, timeout=CLIENT_TIMEOUT) as client:
        for case in cases:
            for trial in range(1, TRIALS + 1):
                time.sleep(SLEEP_SECONDS)  # not part of latency
                start = time.perf_counter()
                response = client.post("/ask", json={"question": case["question"]})
                latency_s = round(time.perf_counter() - start, 2)
                body = response.json()
                records.append({
                    "case_id": case["id"],
                    "trial": trial,
                    "question": case["question"],
                    "status_code": response.status_code,
                    "body": body,
                    "verdict": outcome(response, case),
                    "latency_s": latency_s,
                })
                r = records[-1]
                calls = body.get("calls", "-") if response.status_code == 200 else "-"
                note = "" if response.status_code == 200 else f"  {body.get('detail')}"
                print(f"{case['id']} trial {trial}: {r['verdict']}  HTTP {response.status_code}  calls {calls}"
                      f"  {latency_s}s{note}")
            print(f"{case['id']}  {summary([r['verdict'] for r in records if r['case_id'] == case['id']])}"
                  f"  ({case['category']})")
    print(f"TOTAL  {summary([r['verdict'] for r in records])}  (direct run 2026-12-12, same cases: 24/24)")
    print(f"Transcripts saved to {save_transcripts(records)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", help="a running server; its key comes from EVAL_API_KEY")
    url = parser.parse_args().url
    header = f"{MODEL} · {CASES_FILE.name} via HTTP · {TRIALS} trials · {len(CASE_IDS)} cases"
    if url:
        with tee_to_log("run_api_eval", f"{header} · {url}"):
            main(url, os.environ["EVAL_API_KEY"])
        sys.exit()
    key = secrets.token_urlsafe(24)
    user = f"eval-{datetime.now():%Y%m%d-%H%M%S}"
    port = free_port()
    server = start_server(key, user, port)
    try:
        with tee_to_log("run_api_eval", f"{header} · user {user}"):
            main(f"http://127.0.0.1:{port}", key)
    finally:
        server.terminate()
        server.wait(timeout=10)
