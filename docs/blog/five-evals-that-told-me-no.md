# Five evals that told me no

*An eval set is acceptance criteria written before the run. It earns its keep when it says no.*

Adding retrieval to my agent was supposed to make it better at finding companies. On six new questions, it took the agent from 16 passes out of 18 down to 9.

That result came from an eval: a fixed set of questions with known correct answers, run against the system the same way every time, so that "it seems better" becomes a number. Mine had been written before I added retrieval, and that is why it could say no.

This post is about that "no" and four others. Each one was a change I wanted to be true.

## The setup

The agent answers questions about US public companies from their annual reports (SEC 10-K filings). It writes SQL against a read-only database, runs it, and replies with the number, the SQL and the formula, so every answer can be checked. It runs on Google Cloud Run and uses `gemini-3.5-flash-lite` on the free tier.

The evals work in three ways that matter for what follows:

- **The correct answer comes from SQL, not from my memory.** Each expected value was computed by a query on the same database, with a tolerance.
- **The pass line is written down before the run.** If I decide what counts as good after I see the score, the eval can't tell me anything.
- **Each question runs three times.** A model API error (a rate limit, a 503) counts as *untested*, never as a pass.

Every number below is in the [evaluation report](https://github.com/uiyort/sec-data-agent/blob/main/docs/eval-report.md), next to the run it came from.

## 1. No to retrieval

Company names are messy. A user asks about "Herman Miller"; the database knows the company under a different name. So I added an embedding search, `find_company`, that returns the closest candidates, and the agent picks one.

I expected it to help. On six new questions written to test it, the score fell from 16/18 to 9/18.

The failures were not random. All nine had the same shape: the right company was the *first* candidate, and the agent answered "that company is not in the data" without running any SQL at all.

The cause was a note I had written myself. Earlier, one question had failed because the agent answered with another company's numbers. To fix it, I told the agent to treat "not found" as the default whenever a candidate was not *clearly* the same company. That fixed one case. It also taught the agent to refuse when it was unsure, and with messy names it was almost always a little unsure. One fix, six new failures.

What made this visible was that the eval set already held two kinds of questions: ones the agent **must** refuse (a company that is not in the data) and ones it **must not** refuse (a company that is there under another name). My fix had been checked against the first kind only. With both in the set, the trade showed up immediately.

I changed the note from "say not found by default" to "say why you think it is the same company". The five questions behind those failures went from 6/15 to 15/15.

Then the second no. On small companies that the model does not already know, the agent scored 12/15 with retrieval and 12/15 without it, and retrieval cost 41% more. The deployed agent does not use it.

**What I took from it:** an eval set needs questions that must be refused and questions that must not be. With only one kind, a fix for one quietly breaks the other.

## 2. No to a reviewer agent

The second idea was a common one: let a second model read each answer and send it back if it looks wrong.

Before building it, I looked at where the failures were. The single agent already passed 23 of 23 control trials. So a reviewer could only help on the few hard questions, while a false alarm could hit *any* question. The ceiling was low before I wrote a line.

I tested it anyway, because the hard questions were real. Two hard questions and eight controls, 30 trials, with the same answer checked by each variant:

| | Agent alone | + code check | + model reviewer | + both |
| --- | --- | --- | --- | --- |
| Hard questions | 0/6 | 2/6 | 0/6 | 2/6 |
| Controls | 23/23 | 23/23 | 23/23 | 23/23 |
| Model calls per trial | 2.47 | 3.07 | 3.47 | 4.27 |

The two extra passes from the code check were luck: the agent searched for one word of the name and happened to match. The model reviewer sent an answer back four times, and all four were false alarms. Once it pushed the agent to answer a question about a made-up company with another company's numbers, exactly what the agent is told never to do.

By the bar I had written before the run, none of the variants was kept.

## 3. No to my own grader

Early on, a question scored as passing. When I read the transcript, the agent had invented a ticker symbol, and the grader had not checked for it. The real score for that question was 0 out of 3.

A grader is code, and code has bugs. Since then, I read the failed and suspicious transcripts before I accept a score, and the graders have their own tests. Twice in this project, a grader turned out to be wrong.

## 4. No to a small difference

Same model, same 27 trials, same day: 25 passed in the morning and 21 in the afternoon.

The difference sat in two questions that were already unstable, which looks like ordinary run-to-run variation rather than a real change. It means a difference of a few trials between two runs is not evidence of anything, in either direction.

Two things follow. First, the pass line for my main suite is "not worse than the previous run", and a score below it means "read every failure", not "reject the change". Second, the claims I make about the agent rest on patterns in the transcripts (nine failures with the same shape), not on one score going up by two.

## 5. No to a tie

One part of the grading had to decide whether an answer says "this company is not in the data". I had a regular expression for it and wanted to replace it with an LLM judge.

I labeled 53 real answers by hand and split them into a development set and a held-out set. On the held-out set, the regex and the judge both scored 26/26. A tie.

It was not a tie. I had written the regex while looking at those very answers, so its score was flattered. The judge's prompt contains no examples from them. A later answer settled it: the agent said the company was "not in the SEC financial data database", the regex missed it, and the judge got it right. The judge was kept.

**What I took from it:** a held-out set only measures what has not seen it.

## What the five have in common

Each of these was a yes I wanted: retrieval should help, a reviewer should catch mistakes, my grader should be right, a higher score should be better, a tie should be a tie.

The eval said no each time because it was written down before I knew the answer: the questions, the correct values, the pass line. That is the whole trick. It is the same discipline as writing acceptance criteria before the work starts, applied to a system that gives a slightly different answer every time you ask.

The evals also have limits, and I list them in the report: every suite ran on one model, the questions were written by me, and three trials per question cannot separate a small improvement from noise. The [trade-offs document](https://github.com/uiyort/sec-data-agent/blob/main/docs/tradeoffs.md) covers the decisions these results led to.

If you are building evals for an agent, especially where answers have to be checkable, I would like to compare notes. Send me a message on LinkedIn.
