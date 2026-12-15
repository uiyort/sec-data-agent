"""Week 14: start the API, after checking that everything it needs from outside is there. The container runs this.

Run: python -m agent.serve          (port 8000; the settings come from the environment, or from .env on a dev machine)

Without this check, a missing model key showed up as a 58-line traceback that started in uvicorn (3.2), and a missing
AGENT_API_KEYS did not show up at all: the server started and answered every request with 401.
All problems are listed at once, by the name of the setting and never by its value, and the exit code is 1, so
whatever started the container sees that it failed.
"""
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from agent.llm import MODEL
from agent.sql_tool import DB_PATH


def problems(env: Mapping[str, str], model: str = MODEL, db_path: Path = DB_PATH) -> list[str]:
    """One line per missing setting; [] = ready to start. It only checks that a key is there, not that it works."""
    out = []
    key_names = ("GEMINI_API_KEY", "GOOGLE_API_KEY") if model.startswith("gemini") else ("GROQ_API_KEY",)
    if not any(env.get(name) for name in key_names):
        out.append(f"No API key for the model {model}: set {' or '.join(key_names)}.")
    if ":" not in env.get("AGENT_API_KEYS", ""):
        out.append("Nobody can call the API: set AGENT_API_KEYS, e.g. some-long-key:alice")
    if not db_path.is_file():
        out.append(f"No database at {db_path.resolve()}: mount fsds.db there.")
    return out


if __name__ == "__main__":
    load_dotenv()
    if found := problems(os.environ):
        sys.exit("Cannot start:\n" + "\n".join(f"- {p}" for p in found))
    # One worker: conversations live in this process's memory (api.py).
    # 0.0.0.0: requests from outside the container get in, not only those from inside it.
    uvicorn.run("agent.api:app", host="0.0.0.0", port=8000)
