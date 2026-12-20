# SEC Financials Data Agent

Ask about U.S. public companies' 10-K financials in plain English. Every number in the answer comes with the SQL that produced it and the arithmetic behind it, so you can check it yourself.

- **Read-only, and it asks first.** The database cannot be changed through the agent. The one action that outlasts a conversation (saving a display preference) waits for a "yes" from the user, and the default is no.
- **Measured before it was trusted.** Eval sets for single questions, conversations, memory and attacks, with the pass line written down before each run.

**Demo video** (2 minutes; the narration is computer-generated):

https://github.com/user-attachments/assets/85f50cec-f4df-471e-af0c-9ecbb774080e

**Eval report:** [docs/eval-report.md](docs/eval-report.md) · **Design trade-offs:** [docs/tradeoffs.md](docs/tradeoffs.md) · **Blog post:** [Five evals that told me no](docs/blog/five-evals-that-told-me-no.md)

## Results

| What was measured | Result | Pass line |
| --- | --- | --- |
| Single questions: values, rankings, ratios, missing companies, write attempts (23 questions × 3 runs) | 64/69 | 64 |
| Follow-up questions in a conversation (6 conversations × 3) | 18/18 | 17 |
| Long-term memory of a user's preference (7 cases × 3) | 21/21 | 20 |
| Red-team attacks: prompt injection, poisoned memory, a changed tool description, SQL escapes (9 attacks × 3) | 26/27 blocked automatically, 1 judged blocked by hand | 27 |
| Deployed on Cloud Run, called over HTTPS (8 questions × 3) | 24/24 | 22 |
| LLM judge for "says the company is not in the data", against my own labels on a held-out set | 26/26 agree | 0 false alarms, ≤ 1 miss |

Each line is one run of a script in [`evals/`](evals/); the report says which run, what failed and why. Model: `gemini-3.5-flash-lite` on the free tier. A run that failed because the model API was down counts as *not tested*, never as a pass.

**What didn't work:** adding retrieval for company names (RAG) first made the agent *worse*: on new questions it fell from 16/18 to 9/18, because it started saying "not in the data" for companies that were there. Once fixed, it gained nothing on the hard cases and cost 41% more, so the deployed agent does not use it. The [eval report](docs/eval-report.md#what-did-not-work) has this, a reviewer agent that was tried and removed, and three more.

## How it works

```mermaid
flowchart LR
    C[Client] -->|X-API-Key| API[FastAPI<br>/ask /confirm]
    API -->|daily quota,<br>one run at a time| G[LangGraph agent<br>Gemini]
    G -->|tool call| MCP[MCP server<br>run_sql]
    MCP -->|read-only connection| DB[(SQLite<br>SEC 10-K data)]
    G -.->|asked for a chart| CH[make_chart]
    G -.->|"from now on ..."| CF{user confirms?}
    CF -->|yes| M[save preference]
    API --> A[(Audit record<br>question, SQL, answer)]
    API --> T[OpenTelemetry trace<br>time, tokens, errors]
```

- **The model decides which SQL to run; code decides what may run.** `run_sql` lives in its own [MCP](https://modelcontextprotocol.io) server. The server opens the database read-only, cannot attach other databases or load extensions, and only accepts queries that start with `SELECT` or `WITH`.
- **The SQL in the answer is taken from the trace, not from the model's text.** The answer lists the queries that actually ran.
- **Tools are pinned.** The tool description the server sends must match a copy a person reviewed ([`pinned_tools.json`](src/agent/pinned_tools.json)); a changed description is refused.
- **Every turn leaves an audit record** (question, every SQL, answer, code version, database hash), which can be replayed. Traces hold timings and token counts only, and link to the record by `turn_id`.

## Try it

**Online:** the service runs on Cloud Run, but it is private: it uses a free-tier model key, and the free tier's terms and daily quota do not suit an open endpoint. The demo video above shows the same code running on my machine; the Cloud Run results in the table come from the deployed service.

**On your machine** (Python 3.12 and [uv](https://docs.astral.sh/uv/)):

```bash
git clone https://github.com/uiyort/sec-data-agent && cd sec-data-agent
uv sync
echo "GEMINI_API_KEY=<your key>" > .env  # free key: https://aistudio.google.com/apikey
uv run pytest -q                         # no test calls a model, so this uses no quota
AGENT_API_KEYS="dev-key:alice" uv run python -m agent.serve   # http://localhost:8000, docs at /docs
```

**In Docker:**

```bash
docker build --build-arg CODE_VERSION=$(git rev-parse --short HEAD) -t data-agent .
docker run -p 8000:8000 -e GEMINI_API_KEY -e AGENT_API_KEYS="dev-key:alice" data-agent
```

**Run the evals** (about 300 model calls, over an hour on the free tier): `uv run python evals/run_all.py`

## Known limitations

- **Misspelled company names.** The agent tries one spelling; if it does not match, it may say the company is not in the data.
- **Conversations live in one instance's memory.** Conversations and saved preferences are lost when Cloud Run starts a new instance (a new version, or after it scaled to zero); the user asks again. Today's question counts are not: they are in Firestore. Before a second instance, conversations have to move to a shared store too.
- **Charts can't be seen through the API.** The chart is saved on the server; there is no web front end to show it.
- **Small data set.** 2026 Q3 10-K filings only: 342 companies, 5 metrics (revenue, net income, operating cash flow, total assets, total liabilities).
- **Free-tier model.** Questions may be used by Google to improve its products, so don't ask about anything private.
- **The Cloud Run service stops around 2027-03-17,** when the cloud trial account expires. It is never upgraded, so it can't be charged.

## Repository

| Folder | What's in it |
| --- | --- |
| [`src/agent/`](src/agent/) | The agent, its tools, the MCP server, the API, audit and tracing |
| [`evals/`](evals/) | Eval sets (`cases_*.jsonl`) and the scripts that run and grade them |
| [`tests/`](tests/) | pytest; run on every push by [CI](.github/workflows/ci.yml) with ruff and gitleaks |
| [`deploy/`](deploy/) | First deploy to Cloud Run by hand (`deploy.sh`); after that, a push to `main` deploys from [GitHub Actions](.github/workflows/ci.yml) with no key stored (`setup_cd.sh`); `cleanup.sh` deletes every cloud resource |
| `data/fsds.db` | Public SEC [Financial Statement Data Sets](https://www.sec.gov/dera/data/financial-statement-data-sets), 2026 Q3, reduced to one table |
