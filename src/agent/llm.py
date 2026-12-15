"""Model client setup shared by all scripts."""
import os
from functools import cache

from dotenv import load_dotenv
from google import genai

# Week 14: the environment can pick another model (docker run -e AGENT_MODEL=openai/gpt-oss-120b) without a new image.
# Read at import, before any .env is loaded: set it in the environment, not in .env.
MODEL = os.environ.get("AGENT_MODEL") or "gemini-3.5-flash-lite"  # 以 AI Studio 当前显示的为准

@cache
def get_client() -> genai.Client:
    """第一次调用时才创建 client。import 本模块不会读 .env，也不会连网，测试可以离线跑。"""
    load_dotenv()
    return genai.Client()

def make_chat_model(model_name: str):
    """Return a LangChain chat model for model_name. Groq models are named like "openai/gpt-oss-120b"."""
    if model_name.startswith("gemini"):
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model_name, max_retries=1)
    else:
        from langchain_groq import ChatGroq
        return ChatGroq(model=model_name, max_retries=1)
