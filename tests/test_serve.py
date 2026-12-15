"""Week 14, 3.2: what stops the API from starting. No server is started and no key is needed."""
import pytest

from agent.serve import problems

READY = {"GEMINI_API_KEY": "x", "AGENT_API_KEYS": "some-key:alice"}
GEMINI = "gemini-3.5-flash-lite"


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "fsds.db"
    path.touch()
    return path


def test_ready(db):
    assert problems(READY, GEMINI, db) == []
    assert problems({**READY, "GEMINI_API_KEY": "", "GOOGLE_API_KEY": "x"}, GEMINI, db) == []


def test_everything_missing_is_listed_at_once(tmp_path):
    found = problems({}, GEMINI, tmp_path / "fsds.db")
    assert len(found) == 3
    assert "GEMINI_API_KEY" in found[0] and "AGENT_API_KEYS" in found[1] and "fsds.db" in found[2]


def test_the_key_must_fit_the_model(db):
    """AGENT_MODEL picks a Groq model, but only the Gemini key was passed."""
    assert "GROQ_API_KEY" in problems(READY, "openai/gpt-oss-120b", db)[0]


def test_no_setting_is_ever_printed(tmp_path):
    secret = "a-secret-without-a-user"
    assert secret not in " ".join(problems({"AGENT_API_KEYS": secret}, GEMINI, tmp_path / "fsds.db"))
