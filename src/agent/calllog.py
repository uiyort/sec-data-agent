"""Append one JSON line per model call to logs/calls.jsonl."""
import json
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG_FILE = PROJECT_ROOT / "logs" / "calls.jsonl"


def log_call(record: dict) -> None:
    """把一次调用的记录追加到 JSONL 文件，自动加上时间。"""
    LOG_FILE.parent.mkdir(exist_ok=True)
    record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
