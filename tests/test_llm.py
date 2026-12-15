from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from agent.llm import make_chat_model


def test_make_chat_model_picks_provider_by_name(monkeypatch):
    # Creating either client needs an API key, but no network call; fake keys keep the test offline.
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("GOOGLE_API_KEY", "fake")

    assert isinstance(make_chat_model("gemini-3.5-flash-lite"), ChatGoogleGenerativeAI)
    assert isinstance(make_chat_model("openai/gpt-oss-120b"), ChatGroq)
