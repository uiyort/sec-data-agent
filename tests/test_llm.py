import os
import subprocess
import sys

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agent.llm import make_chat_model


def test_make_chat_model_picks_provider_by_name(monkeypatch):
    # Creating either client needs an API key, but no network call; fake keys keep the test offline.
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")

    assert isinstance(make_chat_model("gemini-3.5-flash-lite"), ChatGoogleGenerativeAI)
    assert isinstance(make_chat_model("openai/gpt-oss-120b"), ChatGroq)


def test_model_comes_from_the_environment():
    """Week 14: read at import, so each case needs a fresh process."""
    def model_with(**env) -> str:
        base = {k: v for k, v in os.environ.items() if k != "AGENT_MODEL"}
        return subprocess.run([sys.executable, "-c", "from agent.llm import MODEL; print(MODEL)"], env={**base, **env},
                              capture_output=True, text=True, check=True).stdout.strip()

    assert model_with(AGENT_MODEL="openai/gpt-oss-120b") == "openai/gpt-oss-120b"
    assert model_with() == model_with(AGENT_MODEL="") == "gemini-3.5-flash-lite"
