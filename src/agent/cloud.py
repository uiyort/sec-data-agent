"""Week 16, 2.1: where the audit record and the trace go when the agent runs on Cloud Run.

A file written there is gone when the instance stops, so each record becomes one JSON line on stdout instead.
Cloud Run hands every such line to Cloud Logging, and its fields can be searched (jsonPayload). The program cannot
change or delete a line it has written.

Cost of this choice: writing to SQLite fails loudly, printing does not. If the platform loses a line, nothing here
notices. The check is made from outside, after each deploy: ask one question, then look its turn_id up (4.2).
"""
import json
import os
import sys
import threading

LOCK = threading.Lock()  # requests run in several threads; two lines must not mix


def on_cloud() -> bool:
    """Cloud Run sets K_SERVICE in every container. A setting of our own could be forgotten in a deploy, and then the
    audit records would go to a disk that disappears, with no error."""
    return "K_SERVICE" in os.environ


def log_line(kind: str, fields: dict, severity: str = "INFO") -> None:
    """kind: "audit" or "trace". The log router picks the bucket by it: they are kept for different times."""
    line = json.dumps({"severity": severity, "kind": kind, **fields})
    with LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()  # the instance may be stopped right after the answer
