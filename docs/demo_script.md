# 5-minute video: demo script

Both demo questions come from the 30-question tuning set and were checked to replay **entirely from
the cache**: 0 Asta calls and 0 LLM calls, about a second each. They only stay cached with exactly the
settings below (`--config configs/agent_litsearch_dev.json`) and the same LLM settings.

## Before recording (PowerShell, in the project folder)

    $env:LLM_BASE_URL = "https://router.huggingface.co/v1"
    $env:LLM_MODEL = "Qwen/Qwen3.8-27B"
    $env:LLM_EXTRA_BODY = '{"reasoning":{"enabled":false}}'

No keys are needed for a cached replay. Make the terminal font large.

## Demo 1: a "which paper first did X" question (about 1 minute)

    python scripts/run_agent.py --config configs/agent_litsearch_dev.json --query "Which paper first applied the chain of thought concepts in 3D localization problem?"

| Printed step | What to say |
|---|---|
| `[analyze] type=topic, criteria=[...]` | The LLM turns the question into a type and the conditions a good paper must meet. |
| `[search_topic] 5 queries, ... 164 new candidates` | It writes keyword and sentence-style queries and searches titles, abstracts and passages inside papers through the Asta corpus tools. |
| `[judge_relevance] judged 97, relevant so far 8` | The LLM scores each candidate 0 to 3 against the conditions, using the abstract and matching passages. |
| `[expand_citations] 5 seeds, 78 new candidates` | It follows citations of the best papers, keeping only links made in a relevant context. |
| `[check_gaps] new queries: [...]` | It searches again with the words other communities would use. |
| `[finish] 30 papers returned out of 382 candidates` | Finally it compares the best candidates side by side and ranks them. |
| `1. (3) CoT3DRef: Chain-of-Thoughts Data-Efficient 3D Visual Grounding (2023)` | The paper the benchmark expects is first. The number in brackets is the judge's score. |

## Demo 2: a broad question that needs many papers (about 30 seconds)

    python scripts/run_agent.py --config configs/agent_litsearch_dev.json --query "Are there any studies that explore post-hoc techniques for hallucination detection at both the token- and sentence-level in neural sequence generation tasks?"

Say: 53 of 266 candidates were judged relevant and 63 papers are returned; the expected paper,
*Detecting Hallucinated Content in Conditional Neural Sequence Generation*, is first.

## Browser variant (looks more like Find Papers)

    python scripts/serve.py

Open http://127.0.0.1:8000, paste a demo question, click **Find papers**. The same steps appear
under "Steps" and the ranked papers, with links, under "Papers" (about a second for both demo
questions; checked with no new calls). Clicking a title opens the paper on Semantic Scholar.
Stop the page with Ctrl+C in the terminal.

## Suggested order for the 5 minutes

| Time | Content |
|---|---|
| 0:00-0:45 | The task, Asta Find Papers vs Google Scholar (Part 1 results) |
| 0:45-1:30 | Agent design: the steps above, one slide |
| 1:30-3:00 | Live demo 1 and 2 |
| 3:00-4:00 | Results tables (README "Results") and tuning 0.517 → 0.700 |
| 4:00-4:45 | Part 3: search until it is probably complete (`docs/part3_coverage.md`) |
| 4:45-5:00 | Limitations and future scope |

A new question that is not cached takes about 5 minutes (mostly waiting for the Asta tools), so do not
ask a new one live. If you want a different question, run it once before recording; questions of
type `known_paper` also make a title lookup that is not cached, which adds up to a minute.
