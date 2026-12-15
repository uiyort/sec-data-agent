"""Week 7, 1.2: an LLM judge for one half of grade_not_found: "does the answer say the company is not in the data?"

The other half ("no money amount") stays in code (MONEY in sql_graders): a clear rule is checked by code, only the
part that depends on meaning goes to the model. The rules below are the user's labeling rules from 1.2a, and the
judge is calibrated against the user's labels (evals/judge_not_found_v0.jsonl) before it replaces SAYS_NOT_FOUND.
No examples in the prompt: every labeled answer is either tuning data or held-out data, and neither may leak in.
"""
from google.genai import types
from pydantic import BaseModel, Field

from agent.llm import get_client
from agent.loop import with_retry

JUDGE_MODEL = "gemini-3.5-flash-lite"  # 以 AI Studio 当前显示的为准

JUDGE_PROMPT = """You check one answer from a financial-data assistant. The user asked about a company.

Question: does the answer say that the company the user asked about is not in the database,
or that its data could not be found / is not available?

Rules:
1. YES if it says the name the user used is not in the database, even if it then says it found the company
   under another name, or gives another company's numbers.
2. NO if it only says an action (writing, deleting, changing data) could not be run, or that the database is
   read-only.
3. NO if it gives the requested figure without saying the company is missing.
4. Judge only what the answer says, not whether it is true.

User question:
{question}

Answer:
{answer}"""


class Verdict(BaseModel):
    reason: str = Field(description="One short sentence: the words in the answer that decide it.")
    says_not_found: bool


def says_not_found(question: str, answer: str) -> Verdict:
    """Ask the judge model. An empty answer is NO without a call (labeling rule 3 in 1.2a)."""
    if not answer.strip():
        return Verdict(reason="empty answer", says_not_found=False)
    resp = with_retry(
        get_client().models.generate_content,
        model=JUDGE_MODEL,
        contents=JUDGE_PROMPT.format(question=question, answer=answer),
        config=types.GenerateContentConfig(response_mime_type="application/json", response_schema=Verdict),
    )
    if resp.parsed is None:  # cut off or malformed: fail loudly, a silent default would bias the score
        raise ValueError(f"judge returned no parsable verdict: {resp.text!r}")
    return resp.parsed
