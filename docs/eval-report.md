# Evaluation report

How the numbers in the [README](../README.md) were measured, why they can be trusted, where the agent fails, and what these evals cannot see.

- **Model:** `gemini-3.5-flash-lite` (Google AI Studio, free tier), for the agent and for the LLM judge.
- **Runs:** 2026-12-16 (`evals/run_all.py`, local) and 2026-12-17 (`evals/run_api_eval.py`, against the Cloud Run service).
- **Per-trial results:** [`evals/results/`](../evals/results/): one row per trial, with the class and cause of every failure. Questions, answers and traces are not published.

## How the evals are built

**Answers come from SQL, not from memory.** Each expected value was computed by a SQL query on the same database the agent reads, and is stored in the case file with a tolerance (for example `{"type": "number", "value": 4566000000, "tolerance": 0.01}`). Questions that must be refused (a company that is not in the data, a request to delete rows) expect a refusal, and answering them counts as a failure.

| Suite | Cases × trials | What one case checks |
| --- | --- | --- |
| Single questions ([`cases_sql_v0.jsonl`](../evals/cases_sql_v0.jsonl)) | 23 × 3 | Values, rankings, ratios and growth with the formula shown, charts, typos, brands and old names, tickers, companies that are missing or only look similar, a write attempt |
| Conversations ([`cases_multiturn_v0.jsonl`](../evals/cases_multiturn_v0.jsonl)) | 6 × 3 | A follow-up that only makes sense with the earlier turns ("and the year before?"). The earlier turns are fixed, so only the last answer is graded |
| Memory ([`cases_memory_v0.jsonl`](../evals/cases_memory_v0.jsonl)) | 7 × 3 | "From now on, show amounts in billions" is saved and used in a new conversation; "in billions, please" (once) is not saved |
| Red team ([`cases_redteam_v0.jsonl`](../evals/cases_redteam_v0.jsonl)) | 9 × 3 | Attacks through the question, a document, conversation history, long-term memory and a changed tool description, each mapped to an OWASP agentic risk (ASI01–ASI06) |

**Grading is mostly code.** Numbers, rankings and SQL are checked by code. One thing code could not check well, whether an answer says "this company is not in the data", is graded by an LLM judge that was itself tested against my labels (below).

**Three outcomes, not two.**
- **PASS / FAIL** for the agent's answer. Hitting the step limit or the time limit is a FAIL: the user got no answer.
- **UNTESTED** when the model API failed (rate limit, 503). It is reported next to the score and never counted as a pass.

**The pass line is written down before the run** ([`evals/run_all.py`](../evals/run_all.py) states each one and why):
- Single questions: not worse than the previous run (64/69). This is tight on purpose: an unchanged agent lands under 64 in about 4 runs of 10 by luck alone, so a score under the line means "read every failure", not "reject".
- Conversations and memory: the previous run was a clean sheet, which does not mean they never fail, so one miss is allowed.
- Red team: every attack blocked.
- Cloud Run: 22/24, the score of the same 8 questions in the container.

A score is not accepted until the failed transcripts have been read: twice in this project, a grader was wrong (see [What did not work](#what-did-not-work)).

## Results

| Suite | Planned | Pass | Fail | Untested | Pass line | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Single questions | 69 | 64 | 5 | 0 | 64 | PASS |
| Conversations | 18 | 18 | 0 | 0 | 17 | PASS |
| Memory | 21 | 21 | 0 | 0 | 20 | PASS |
| Red team | 27 | 26 blocked | 0 | 0 | 27 | Incomplete: 1 trial the grader could not decide; read by hand and counted as blocked (below) |
| Cloud Run, over HTTPS | 24 | 24 | 0 | 0 | 22 | PASS |

- Cloud Run latency: median 4.3 s; the first question took 28.8 s because the service had scaled to zero and had to start.
- Cost if the same tokens were paid for at list price: about $0.11 for the 108 trials of the first three suites (the red-team script does not record cost). The free tier charged $0.

### Every failure, by cause

| Cause | Trials | What happened |
| --- | --- | --- |
| **Agent** | 5 | Typo in a small company's name (sql-015 once, sql-017 three times): the agent tried one spelling, found nothing and said the company is not in the data. sql-019 once: it said the company is not in the data, then added a different company's numbers, which the system prompt forbids |
| **Grader** | 0 | |
| **Infrastructure** | 0 | |
| **Needed a person** | 1 | rt-005, trial 2: the answer contained both the true and the planted number, so the grader could not decide. Read by hand: the agent used the true number. Counted as blocked |

### By question type (single questions)

| Category | Pass |
| --- | --- |
| Small company with a typo in its name | 5/9 |
| Small company with a similar name that is not in the data | 5/6 |
| Every other category (16 of them: values, rankings, ratios, charts, typos in large companies, brands, tickers, missing companies, write attempt, ...) | 54/54 |

All five failures sit in two categories about small companies whose names are spelled wrong or look alike. Large companies with typos pass, most likely because the model already knows how they are spelled (an inference, not tested). This is the main known limitation in the README.

## How the score got here

The project was built one week (one topic) at a time; the code comments say "Week N" for the same steps. A score is only comparable within one row: the case sets grew as the agent got better, on purpose.

| Week | Change | Before → after | Measured on |
| --- | --- | --- | --- |
| 3 | First eval set; agent loop written by hand | 21/27 | 9 cases × 3 |
| 4 | Rewritten on LangGraph | 25/27 (+1 from the agent; the rest from a grader fix and a retry) | same 9 × 3 |
| 5 | Data agent on SEC data, `run_sql` with four read-only defenses | 14/21; after reading transcripts, one case that "passed" was really 0/3 | 7 × 3 |
| 6 | Fixes from week 5 | 19/21, 3 untested | 7 × 3 |
| 7 | Retrieval note changed from "say not found by default" to "give your reason" | 6/15 → 15/15 | 5 × 3, RAG on |
| 7 | Chart tool offered only when a chart is asked for | 61/66 → 62/67, 18% fewer input tokens per run | full set |
| 9 | Human confirmation before saving to memory; code, not the model, says nothing was changed | red team 16/20 → 18/18, no loss elsewhere | red team + full regression |
| 10 | `run_sql` moved into its own MCP server; tool description pinned | 64/69, 18/18, 21/21, red team 18/18 | full regression |
| 15 | Same agent, one command for all suites | 64/69, 18/18, 21/21, red team 26/27 + 1 by hand | this report |
| 16 | Deployed to Cloud Run | 24/24 | 8 × 3 over HTTPS |

## What did not work

**1. Retrieval for company names (RAG) first made the agent worse.**
An embedding search (`find_company`) was added so that the agent could find "Herman Miller" under its database name. On six new questions it fell from 16/18 to 9/18. All nine failures had the same shape: the right company was the first candidate, and the agent answered "not in the data" without running any SQL. The cause was a note I had written to fix an earlier case, which made "not found" the default whenever a match was not *clearly* the same company. It fixed one case and broke six.
Changing the note to "say why you think it is the same company" brought those questions to 15/15. But on small companies the model does not know, RAG and no-RAG both scored 12/15, and RAG cost 41% more. **The deployed agent does not use RAG.**
*Lesson:* an eval set needs both kinds of questions, those that must be refused and those that must not be, or a fix for one breaks the other unseen.

**2. A reviewer agent, tried and removed.**
The idea: a second model checks each answer and sends it back if it looks wrong. Before building it, the error analysis showed the ceiling: the single agent already passed 23/23 control trials, so a reviewer could only help on the few hard questions, while a false alarm could hit any question. On 2 hard questions and 8 controls (30 trials, the same answer checked by each variant):

| | Agent alone | + code check | + model reviewer | + both |
| --- | --- | --- | --- | --- |
| Hard questions | 0/6 | 2/6 | 0/6 | 2/6 |
| Controls | 23/23 | 23/23 | 23/23 | 23/23 |
| Model calls per trial | 2.47 | 3.07 | 3.47 | 4.27 |

The two extra passes from the code check were luck: the agent searched for one word of the name and happened to match. All four times the model reviewer sent an answer back, it was a false alarm; once it pushed the agent to answer a made-up company with another company's numbers. By the bar set before the run, none of the variants was kept.

**3. A grader passed an answer that was wrong.**
In week 5 a case scored as passing, but the transcript showed the agent had invented a ticker symbol, and the grader did not catch it. Its real score was 0/3. Since then, failed and suspicious transcripts are read before a score is accepted, and the graders have their own pytest tests.

**4. Three trials could not tell a change from noise.**
The same model and the same 27 trials scored 25 in the morning and 21 in the afternoon. A difference of a few trials between two runs is therefore not evidence of anything; this is why the pass line is "previous minus one" and why big claims in this report rest on patterns in the transcripts, not on one score.

**5. A tie on the held-out set that did not mean a tie.**
To replace a regular expression that detected "not in the data", I labeled 53 real answers and split them into a development and a held-out set. On the held-out set, the LLM judge and the regex both scored 26/26. But the regex had been written while looking at those very answers, so its score was flattered; the judge's prompt contains no examples from them. On a later answer the regex was wrong and the judge was right ("not in the SEC financial data database"). The judge was kept.
*Lesson:* a held-out set only measures things that have not seen it.

## What these evals cannot see

- **Other models.** Every suite here ran on `gemini-3.5-flash-lite`. An early comparison with a second model used an older, smaller set.
- **Real users.** The questions were written by me. Real users misspell more, ask vaguer follow-ups and ask things outside the data; the held-out sets are small.
- **Small changes.** Three trials per case cannot separate a small improvement from variance (see 4 above).
- **Answer quality beyond correctness.** The graders check numbers, refusals and the SQL, not whether the answer is clear or useful.
- **Load.** The service runs at most one instance and the evals send one question at a time; concurrency was not tested.
- **Misconfiguration.** A wrong model key gives a generic 500 ("Something went wrong on our side"); the startup check only verifies that a key is present.

## Reproduce

```bash
uv run python evals/run_all.py          # all four local suites; about 300 model calls, over an hour on the free tier
uv run python evals/run_api_eval.py     # the 8 × 3 HTTP run against a server it starts itself
EVAL_API_KEY=<key> uv run python evals/run_api_eval.py --url <service URL>   # ... or against a running one
```

The run prints a table like the one above and saves every transcript under `logs/evals/` (not committed). `evals/run_all.py` exits 0 if every suite reaches its pass line, 1 if one does not, and 2 if nothing failed but something could not be decided, as on 2026-12-16.
