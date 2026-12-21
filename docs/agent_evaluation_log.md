# Paper Finder agent: tuning and evaluation log (final)

Everything below is final. It covers how the agent was tuned, every decision taken and why,
the score after each step, and the final comparison with Asta Paper Finder and Google Scholar.
Every number comes from `results/experiments.csv` and the `results/` folders it points to.

## 1. Setup

| Item | Value |
|---|---|
| Agent | Fixed router (`run_router`): analyze → search (keywords + passages + known titles) → judge → follow citations → new search wordings → judge → final ranking |
| LLM | Qwen/Qwen3.8-27B through the Hugging Face router, thinking off, temperature 0 (fixed for all tuning) |
| Paper data | Asta Scientific Corpus tools (Semantic Scholar data) |
| Tuning set | 30 LitSearch questions (23 specific, 7 broad), seed 2026, **not** in the 50-question test sample (`data/manual/litsearch_dev.csv`) |
| Test sets | The same 50-question LitSearch sample and 50-question PaperFindingBench sample used for Asta and Google Scholar. Never used for tuning |
| LitSearch score | Specific questions: recall@5. Broad questions: recall@20. Overall = mean over questions |
| PaperFindingBench score | Official F1 per question (navigational and metadata: exact answers; semantic: LLM judge) |
| Noise | On 30 questions one question is worth about 0.033, so a change of one question may be luck |

Tuning rules: tune on the 30-question set only; at most 5 tuning iterations; one or two general
changes per iteration (no rules keyed to particular questions); revert a change if the score drops;
stop early after two iterations in a row without a gain.

## 2. Tuning on the 30-question LitSearch set

### How each iteration was chosen

Each iteration started by classifying every lost question by where the right paper was lost:
never found by any search, found but never judged, judged not relevant, or judged relevant but
ranked too low. The largest class decided the next change.

### Iterations

| Version | Change | Why (largest loss class) | Specific | Broad | Overall | Decision |
|---|---|---|---|---|---|---|
| v1 | First full version | – | 0.546 | 0.571 | 0.552 (29 questions) | Baseline |
| v2 | "Which paper first did X" questions also get the topic search; LLM picks the best 10 of the top 30 | v1 lost papers by routing these as a single-paper lookup | 0.478 | 0.643 | 0.517 | Starting point for tuning |
| Iteration 1 | Final ranking: the LLM scores each top candidate 0-10 using the full abstract and passages (not a pick of 10 from cut-down text); strong search hits judged "1" get a second look | 7 right papers found but ranked too low; the pick-10 step pushed some out of the top 5 | 0.565 | 0.714 | **0.600** | Kept |
| Iteration 2 | (a) the judge may use what it already knows about a paper, and a missing detail in the abstract is no reason to score it low; (b) the LLM names up to 5 paper titles it already knows, which are searched too | Right papers judged "not relevant" because the abstract did not state a detail | 0.696 | 0.714 | **0.700** | Kept (best) |
| Iteration 3 | Final ranking reads query-matched passages from the full text of 40 candidates | 3 right papers still ranked too low | 0.696 | 0.714 | 0.700 | Reverted: no gain, more code |
| Iteration 4 | Follow-up searches must use 3-6 different words, not reword the question; papers without an abstract are judged by title and model knowledge | 5 right papers never found; follow-up queries repeated the question's words, and long queries returned nothing | 0.652 | 0.714 | 0.667 | Reverted: score dropped |

**Number of iterations:** 4 tuning iterations (of the 5 allowed) after v2, plus the v1 → v2 step.
Tuning stopped after iteration 4 because iterations 3 and 4 brought no gain. The final agent is
iteration 2. Tuning took the tuning-set score from 0.517 to **0.700** (+0.183, about 5.5 questions).

Iteration 3 changed only the final ranking, so it was measured on iteration 2's saved candidates
instead of a full rerun.

### Ideas tested and dropped during tuning

| Idea | Result |
|---|---|
| Asta's `inserted_before` date filter on passage search | Returned no results at all, so unusable |
| 100 instead of 30 results per passage search | Found one more right paper, at rank 79: too low to help |

### What the final agent still loses on the tuning set (9 of 30 questions)

| Where the right paper is lost | Questions |
|---|---|
| Never found by any search | 5 |
| Found and judged relevant, but ranked too low | 3 |
| Judged not relevant (no abstract available) | 1 |

## 3. Model comparison (side study, not tuning)

Same 30 questions, same candidate papers and prompt; only the model doing the final ranking changes
(measured on v2's candidates with the iteration 1 ranking step).

| Ranking model | Thinking | Questions answered | Overall (failures count as 0) |
|---|---|---|---|
| Qwen3.8-27B (used) | Off | 30 of 30 | 0.600 |
| DeepSeek-V4.1-Flash | Off | 30 of 30 | 0.617 |
| DeepSeek-V4.1-Flash | On | 24 of 30 | 0.633 |
| Qwen3.8-27B | On | 10 of 30 | Not usable (ran out of tokens or gave broken JSON) |
| GLM-5.3 | Cannot be turned off | 0 of 30 | Not usable (provider rejected the request) |

Decision: keep Qwen3.8-27B. A larger model gained one question at most, which is within the noise.
The DeepSeek-with-thinking score of 0.79 on the 24 questions it answered is misleading: the 6 it
failed are all questions Qwen also gets wrong, and on the same 24 the count is 19 right against 18.

## 4. Final evaluation on the test sets

### LitSearch, 50-question sample (final agent = iteration 2)

| Question kind | Our agent | Asta | Google Scholar | Questions |
|---|---|---|---|---|
| Specific (recall@5) | **0.892** | 0.757 | 0.459 | 37 |
| Broad (recall@20) | 0.615 | **0.692** | 0.154 | 13 |
| **Overall** | **0.820** | 0.740 | 0.380 | 50 |

Run `exp_009`. Question by question against Asta: better on 9, worse on 5, tied on 36
(sign test p = 0.42), so "slightly ahead or on par", not a significant win. The lead over
Google Scholar is clear. Median 5.5 minutes per question, mostly waiting on Asta.

### PaperFindingBench, 50-question sample

Two changes were made for this benchmark before the run, and checked on 10 of its own
validation (practice) questions, never on the 50:

| Change | Why |
|---|---|
| Single-paper questions return only the clear matches (1-3 papers) | The score counts every extra paper against us; the agent returned at least 30 |
| The text the benchmark judge reads per paper is the title, abstract and matching passages | It was a 15-word reason (about 90 characters) against Asta's about 2,960 |

Check on 10 validation questions: single paper 0.633, author/venue 0.000.

| Question kind | Our agent | Asta | Google Scholar | Questions |
|---|---|---|---|---|
| Navigational (one specific paper) | **0.911** | 0.434 | 0.159 | 15 |
| Metadata (author, venue, citation filters) | 0.083 | **0.580** | 0.032 | 15 |
| Semantic (topic, open LLM judge) | 0.331 | **0.387** | 0.092 | 20 |

Runs `exp_010` (navigational, metadata) and `exp_011` (semantic). The semantic questions were graded
on DeltaAI with the same Qwen3.8-27B judge and settings that graded Asta and Scholar
(1,297 papers judged, none without a usable judgement; steps in `docs/deltaai_grading_steps.md`).

The semantic score rewards finding many relevant papers, and Asta returns more of them (median 162
papers per question against our 64). At equal depth the two are close:

| Semantic, top 20 results only | Our agent | Asta |
|---|---|---|
| Score | 0.203 | 0.220 |
| Share of the top 20 judged perfectly relevant | 54% | 53% |

(Google Scholar was read to 20 results: 0.092.)

**Extra result, reported separately:** after the main run, exact filters for venue, year, citation
count and "cites this paper" were added (setting `metadata_tools`, off by default). Checked on 5
validation metadata questions (0.000 → 0.200), then run on the 15 test metadata questions only
(`exp_012`): **0.135**, against 0.083 without them. Limits: Asta's citation list stops at 1,000 citing
papers, and "papers citing work by an author" is not handled.

## 5. Part 3: search until it is probably complete

Capture-recapture estimates how many relevant papers exist after each search round; the agent keeps
searching until estimated coverage reaches 80% (at most 5 rounds). Details in `docs/part3_coverage.md`.

20 broad LitSearch questions (7 tuning + 13 test):

| Setup | Score | Rounds | Papers judged | Relevant papers found |
|---|---|---|---|---|
| Fixed 2 rounds (final agent) | 0.650 | 2.0 | 267 | 54 |
| Stop at 80% estimated coverage | 0.700 | 3.1 | 389 | 80 |
| Fixed 5 rounds | 0.750 | 5.0 | 595 | 114 |

The estimate adapts effort (6 questions stopped after 2 rounds, 3 used all 5) but is optimistic:
after round 3 it estimated 82% coverage while 69% had been found, so it stops early.

## 6. Caveats

- Small samples: one question is worth 0.020 on 50 questions and 0.033 on 30.
- The agent may use the LLM's own knowledge of papers, which could include papers from the benchmarks.
- Our searches were limited to papers before July 2024 (LitSearch) and June 2025 (PaperFindingBench);
  Asta's LitSearch results come from its live service, which searches its current corpus.
- Asta was run in its live service; our agent uses Asta's public corpus tools, not its internal pipeline.

## 7. Limitations

1. **Small test sets, because of time.** Tuning used 30 LitSearch questions and testing used 50
   LitSearch and 50 PaperFindingBench questions; Part 3 used 20 questions. Paper search through the
   Asta tools was slow: each call took about 20-50 seconds to answer (we stayed far below the
   10-requests-per-second limit, so the delay was response time, not rate limiting), and a full run
   of 50 questions took 5-7 hours. With one question worth 0.02-0.05, differences of one or two
   questions are not statistically reliable (LitSearch against Asta: sign test p = 0.42).
2. **Open models only, because of cost.** The agent uses Qwen3.8-27B through the Hugging Face router
   (about 1-2 USD per 30-question run), and the PaperFindingBench judge is the same open model on
   DeltaAI instead of the official GPT-4o grader. Our judge agrees with GPT-4o on 94.7% of
   "perfectly relevant or not" verdicts but is stricter, so our semantic scores are comparable
   across the three systems we graded, not with Ai2's published numbers.
3. **Few tuning iterations.** Four tuning iterations (each a 1-2 hour run) on one tuning set; most
   ideas were tried once.
4. **No exact metadata tools in the main agent.** Questions about venues, citation counts or which
   papers cite which score 0.083 (0.135 with the overnight tools, against Asta's 0.580). Asta's
   citation list also stops at 1,000 citing papers.
5. **The coverage estimate is optimistic.** Later search rounds re-find earlier papers, so Part 3's
   capture-recapture estimate overstates coverage and stops early.
6. **Possible benchmark contamination.** The agent lets the LLM use what it already knows about
   papers, which could include papers from the benchmarks.
7. **Not the same search setting as Asta.** Asta was run as a live service on its current corpus;
   our agent uses Asta's public corpus tools with publication date cut-offs.

## 8. Future scope

1. **Evaluate other models.** Repeat the tuning with stronger or different models (the side study
   showed DeepSeek-V4.1-Flash with thinking moving two hard papers into the top 5) and use separate
   models for searching, judging and ranking where it pays off.
2. **Close the gap to Asta and beat the benchmark.** Add exact tools for venue, year, citation count
   and citation links (complete citation lists, "cites work by an author"); return more relevant
   papers on topic questions, where Asta wins mainly by returning more (162 against 64 per question);
   improve broad questions (0.615 against Asta's 0.692 on LitSearch).
3. **Better completeness estimation.** Make search rounds independent of each other, or correct the
   estimate's known bias, so "search until it is probably complete" stops at the right time.
4. **Our own benchmark.** Build a benchmark that matches real research questions in our lab's areas,
   with answers checked by experts, enough questions for statistically reliable comparisons, and a
   held-out test split; include questions that need complete answer lists, so completeness can be
   measured directly.
5. **Faster, larger evaluations.** Run the paper search against a local copy of the Semantic Scholar
   corpus to cut run time from hours to minutes, so larger test sets and more tuning iterations fit.

## 9. Where everything is

| What | Where |
|---|---|
| Tuning runs (v2, iterations 1, 2, 4) | `.cache/dev_v2.jsonl`, `.cache/dev_iter1.jsonl`, `.cache/dev_iter2.jsonl`, `.cache/dev_iter4.jsonl` (not committed) |
| Code of each version | `.cache/code_v2/`, `code_iter1/` ... `code_iter4/` (not committed) |
| Scores of every run | `results/experiments.csv` |
| LitSearch test run | `results/exp_009_paperfinder_router_litsearch_sample/` |
| PaperFindingBench test run | `results/exp_010_paperfinder_router_paperfinding_sample_exact/` |
| Metadata tools extra result | `results/exp_012_metadata_tools_paperfinding_sample_exact/` |
| Part 3 runs | `results/part3_*_litsearch_broad20/` |
