"""Week 6: value grounding for company names. Maps what the user said ("P&G") to names in the DB.

Design (exercises.md 2.2):
1. Word match first (the same idea as LIKE, done in Python on the list of names, so user text never goes into SQL).
2. Only if nothing matches: embedding similarity, top-k.
3. A name is "confirmed" only when exactly one name matches AND it equals the query once legal suffixes
   (INC, CORP, ...) are dropped. Everything else is a candidate, because similar is not the same (2.1, QX-7714).
"""
import json
import re
import time
from functools import cache
from pathlib import Path

from google.genai import types

from agent import sql_tool
from agent.llm import get_client

MODEL = "gemini-embedding-2"  # https://ai.google.dev/gemini-api/docs/embeddings (read 2026-12-06)
DIMS = 768
K = 5
BATCH = 90  # texts per embedding call
WAIT_SECONDS = 61  # free tier counts every text as one request: 100 per minute (429 message, 2026-12-06)
INDEX_PATH = Path("data/company_index.json")
QUERY = "task: search result | query: {}"  # prefixes from the docs' task-type table
DOC = "title: none | text: {}"
SUFFIXES = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "COMPANIES", "LTD", "PLC", "LP", "L", "P", "THE", "DE", "NV"}


def normalize(text: str) -> str:
    """Uppercase, every run of characters other than A-Z, 0-9 and & becomes one space. '1-800-Flowers.com' -> '1 800 FLOWERS COM'."""
    return " ".join(re.sub(r"[^A-Z0-9&]+", " ", text.upper()).split())


def core(name: str) -> str:
    """The normalized name without legal suffixes: 'NIKE, INC.' -> 'NIKE'."""
    return " ".join(w for w in normalize(name).split() if w not in SUFFIXES)


def word_matches(query: str, names: list[str]) -> list[str]:
    """Names that contain the query as whole words: 'Apple' does not match 'APPLIED DIGITAL CORP.'."""
    q = normalize(query)
    if not q:
        return []
    pattern = re.compile(rf"(?<![A-Z0-9&]){re.escape(q)}(?![A-Z0-9&])")
    return [n for n in names if pattern.search(normalize(n))]


def confirmed_name(query: str, matches: list[str]) -> str | None:
    """Confirmed only if exactly one name matched and it is the query itself, up to legal suffixes."""
    if len(matches) == 1 and core(matches[0]) == core(query):
        return matches[0]
    return None


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def embed(texts: list[str]) -> list[list[float]]:
    """One vector per text. Each text needs its own Content, otherwise the model averages them into one vector."""
    vectors = []
    for start in range(0, len(texts), BATCH):
        if start > 0:
            time.sleep(WAIT_SECONDS)  # let the one-minute window pass before the next batch
        result = get_client().models.embed_content(
            model=MODEL,
            contents=[types.Content(parts=[types.Part.from_text(text=t)]) for t in texts[start:start + BATCH]],
            config=types.EmbedContentConfig(output_dimensionality=DIMS),
        )
        vectors += [e.values for e in result.embeddings]
    return vectors


@cache
def company_names() -> tuple[str, ...]:
    result = sql_tool.query(sql_tool.DB_PATH, "SELECT DISTINCT company FROM financials ORDER BY company", max_rows=10_000)
    return tuple(row[0] for row in result["rows"])


@cache
def load_index() -> dict[str, list[float]]:
    """name -> vector. Built once and saved to INDEX_PATH; rebuilt when the model, size or list of names changes."""
    names = list(company_names())
    if INDEX_PATH.exists():
        saved = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        if saved["model"] == MODEL and saved["dims"] == DIMS and saved["names"] == names:
            return dict(zip(names, saved["vectors"], strict=True))
    vectors = embed([DOC.format(n) for n in names])
    INDEX_PATH.write_text(json.dumps({"model": MODEL, "dims": DIMS, "names": names, "vectors": vectors}), encoding="utf-8")
    return dict(zip(names, vectors, strict=True))


def similar_names(query: str, k: int = K) -> list[tuple[str, float]]:
    """Top-k names by embedding similarity. Always returns k names, even when none is a real match."""
    q_vec = embed([QUERY.format(query)])[0]
    scored = sorted(((name, dot(q_vec, vec)) for name, vec in load_index().items()), key=lambda p: p[1], reverse=True)
    return scored[:k]


def search(query: str, k: int = K) -> dict:
    """{"confirmed": name or None, "candidates": [names], "method": "words" or "embedding"}. Candidates are ranked."""
    names = list(company_names())
    matches = word_matches(query, names)
    if matches:
        return {"confirmed": confirmed_name(query, matches), "candidates": matches[:k], "method": "words"}
    return {"confirmed": None, "candidates": [n for n, _ in similar_names(query, k)], "method": "embedding"}


# Week 6, 3.4: notes the model reads together with the search result, at the moment they apply (same idea as 1.2).
CONFIRMED_NOTE = "This is the exact name in the database. Use it as written in your SQL."
WORDS_NOTE = (
    "These database names contain the words you searched. Pick the one the user meant. "
    "In your answer, say which database name you used."
)
# Week 7, 1.3: no default either way (the user's choice C). Week 6's version made "not in the database" the default
# and the model refused even when the first candidate was right. The model now has to say why a candidate is or is
# not the same company, and the answer must show the swap, so a wrong pick is visible to the user.
EMBEDDING_NOTE = (
    "No database name contains these words. These are the most similar names; some may be the company the user "
    "meant, and an unrelated name is always among them. For each likely candidate, decide: is it the same company "
    "the user named, under another name (its ticker, a brand it owns, a former name, a misspelling)? A different "
    "company that only has a similar name is not the same company. "
    "If one is the same company, query it, and in your answer state the name the user asked about, the database "
    "name you used, and in a few words why they are the same company. "
    "If none is, or you cannot tell, tell the user the company is not in the database and name the closest "
    "candidate, so they can ask again."
)


def find_company(name: str) -> dict:
    """Look up how a company is named in the database. Call this before writing SQL about a company.

    name: the company as the user wrote it, e.g. "J&J" or "Kleenex" (an abbreviation or a brand is fine).
    Returns {"confirmed": exact name or null, "candidates": [names], "method": "words" or "embedding", "note"}.
    """
    result = search(name)
    if result["confirmed"]:
        note = CONFIRMED_NOTE
    elif result["method"] == "words":
        note = WORDS_NOTE
    else:
        note = EMBEDDING_NOTE
    return {**result, "note": note}
