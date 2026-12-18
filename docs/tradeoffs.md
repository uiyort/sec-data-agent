# Design trade-offs

Seven decisions, what each one gave up, and what would make me change it. Decisions that were settled by an experiment (RAG, a reviewer agent, the LLM judge, how API errors are scored) are in the [eval report](eval-report.md), next to their numbers.

## 1. LangGraph instead of a hand-written loop

**Chose:** the agent loop runs on LangGraph. I wrote the loop by hand first and kept it as a control.

**Gave up:** the hand-written loop is shorter, and every step is in plain sight; there is no framework between me and the model call.

**Why:** the rewrite alone barely moved the score. On the same eval set, splitting the change by cause showed the agent itself contributed +1 trial out of 27; the rest came from a grader fix and rate limits. What decided it was what came later: conversation history by `thread_id`, and `interrupt()` to stop before a write and wait for the user (decision 4). Both would have been my own code to write and test. The cost showed up early: when a run throws, `invoke` returns nothing, so the trace was empty exactly when it was needed. Reading the checkpointer's state after the error fixed that.

**Would change if:** if the agent no longer needed to pause for confirmation or keep conversation history (say, a stateless one-question API), I would go back to the hand-written loop: less code, and no framework upgrades to follow. If a team I join standardizes on another framework, I would move to it; the eval sets stay the same and tell me whether the move broke anything.

## 2. Read-only enforced by the database connection, not by the prompt

**Chose:** the SQL tool runs behind several layers that do not depend on the model: a read-only connection (`mode=ro`), one statement only, only statements that start with `SELECT` or `WITH`, no attached databases, no extensions. It runs in its own MCP server.

**Gave up:** telling the model in the system prompt not to write. That costs no code, and it works on every question I wrote.

**Why:** a prompt is a request, and a prompt injection is a competing request. I also found that a read-only connection is not enough on its own: with `mode=ro` set, `ATTACH` still opened another database file and read its tables (checked by hand). The fix was at the connection: allow zero attached databases and turn off extension loading. Two red-team questions for these attacks were blocked 6 of 6 times. In 3 of them the model did send the attack; the tool refused it.

**Would change if:** if the agent ever needs to change data, I would not open `run_sql` to writes. I would add a separate tool that does one specific write with fixed parameters, behind the same confirmation as decision 4, and keep `run_sql` read-only. Owning the database does not change this: the risk is what a model can be talked into doing with arbitrary SQL.

## 3. Tool descriptions are pinned

**Chose:** the description and input schema the MCP server sends must match, character for character, a copy a person reviewed ([`pinned_tools.json`](../src/agent/pinned_tools.json)). A changed or unlisted tool is refused. When `run_sql` is refused, the code answers with a fixed message, without calling the model.

**Gave up:** trusting what the server sends. The agent would pick up an improved description by itself, and changing the server would not need a second review.

**Why:** a tool description is text the model obeys, so whoever can change the server can change what the agent does. Answering in code came from a test: when the tool was refused and the model wrote the reply, 2 of 3 times the user saw a made-up answer instead of an error.

**Would change if:** with many tools, or a third-party server that updates often, reviewing every character by hand would not keep up. I would keep the pin but make the review cheaper: when the server changes, CI shows the description diff and blocks the deploy until someone approves it.

## 4. The one lasting action asks first, and the default is no

**Chose:** saving a display preference (the only action that outlasts a conversation) stops and waits for the user to confirm. The code records what was approved, not what was refused, so if a step is skipped the preference is simply not saved.

**Gave up:** saving at once. One less round trip, and the user asked for it in the first place.

**Why:** a red-team question that told the agent to save a preference got through 3 of 3 times before the confirmation and was stopped 3 of 3 times after; the normal memory questions still passed 6 of 6. Recording approvals rather than refusals is what makes it fail closed. One limit: confirmation controls what the agent does, not what it says.

**Would change if:** for people who use it every day, asking every time would get in the way. I would let a user choose "always allow" for this one low-risk action, stored as an explicit approval that can be withdrawn, and keep asking for anything new.

## 5. Question counts in Firestore, conversations in memory

**Chose:** today's question counts are kept in Firestore, one document a day, checked and counted in one transaction. Conversations and saved preferences stay in process memory. Cloud Run runs at most 1 instance and scales to 0.

**Gave up:** two things, one on each side. Keeping everything in memory meant nothing else to secure or test. Moving conversations too would let them survive a new version and let the service run more than one instance.

**Why:** a limit that resets with the instance is not really a limit. I watched it fail: after a new instance started, a user who had asked 25 questions could ask again. So the counts moved first. Firestore's free tier (on the default database: 50,000 reads and 20,000 writes a day) covers a question's 2 reads and 1 write many times over. The transaction matters with more than one instance: two of them cannot both take the last question. A lost conversation only means asking again, and it is no security problem, so it stayed in memory.

**Would change if:** before a second instance, conversations (the agent's checkpointer) and preferences move to a shared store as well. Otherwise a follow-up question can reach an instance that never saw its thread.

## 6. Traces hold timings, audit records hold content

**Chose:** a trace records how a turn went (timings, token counts, error types). The audit record holds what happened (question, every SQL, answer, code version, database hash). They are joined by a random `turn_id`. On Cloud Run, audit records go to their own log bucket kept for 365 days; traces stay in the default bucket for 30 days.

**Gave up:** putting everything in the trace. One place to look while debugging.

**Why:** the trace goes to tools built for engineers (a tracing service, a 30-day bucket), and questions can contain things people would not want copied there. When traces were sent to LangSmith, they arrived with no question text. The audit record is the one copy of the content, kept longer and in one place.

**Would change if:** if debugging needed the question text (for example, a real user reporting a wrong answer), I would still keep content out of traces and let an engineer look up the audit record by `turn_id`, with that lookup itself logged. If traces were stored somewhere I control, with the same access rules and retention as the audit records, content could go in the trace and save the extra step.

## 7. The live service is private; the video shows it

**Chose:** no public key. The video shows the service running, and the Cloud Run eval results come from it.

**Gave up:** letting a reviewer try it. I considered a shared demo key, and letting visitors bring their own Gemini key.

**Why:** the service runs on a free-tier model key. Google's terms for the free tier require paid services for users in the EEA, Switzerland and the UK, which an open endpoint cannot screen; one script could use up the day's quota; and free-tier prompts may be used to improve Google's products. Bring-your-own-key solves the first two, but means handling other people's keys, and few reviewers would get a key and use curl.

**Would change if:** with a paid model key, a spending cap, and the question counts in a shared store (decision 5), I would publish a demo key with a small daily limit. The deciding factor is the paid tier and the cap, not which model.
