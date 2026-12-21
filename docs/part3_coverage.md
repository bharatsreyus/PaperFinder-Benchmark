# Part 3: search until it is probably complete

## The idea

Find Papers, Google Scholar and our own agent all stop after a fixed amount of searching and never say
how much they missed. Undermind shows a completeness estimate to the user, but the estimate does not
steer its search. Our feature makes the estimate drive the search itself:

1. After every search round, estimate how many relevant papers exist with **capture-recapture**
   (Lincoln-Petersen, with Chapman's 1951 correction), the method ecologists use to count animals and
   systematic reviewers use to judge whether a literature search is complete (citation still to be
   checked and added for the report).
   The relevant papers found before this round are the first "catch", the relevant papers this
   round's searches found are the second. If the second catch is mostly papers we already had,
   few are left: `total = (n1 + 1)(n2 + 1)/(m + 1) - 1`, `coverage = found / total`.
2. If estimated coverage is below the target (80%), run another round: follow citations of the best
   papers, write new queries for what is missing, judge the new candidates.
3. Stop at the target or after 5 rounds, and report "found about N of an estimated M relevant papers".

Code: `estimate_coverage` in `src/paperfinder/tools.py` (20 lines) and the stop rule in
`run_router` (`src/paperfinder/agent.py`). It is off unless the config sets `coverage_target`.

## Evaluation

The 20 broad LitSearch questions (7 from the tuning set, 13 from the 50-question sample), where
finding many papers matters. Score is recall@20 of the known answers. Same model (Qwen3.8-27B),
same prompts; the three setups share their first rounds through the cache.

| Setup | Score | Search rounds | Papers judged | Relevant papers found |
|---|---|---|---|---|
| Fixed 2 rounds (our agent) | 0.650 | 2.0 | 267 | 54 |
| Stop at 80% estimated coverage | 0.700 | 3.1 | 389 | 80 |
| Fixed 5 rounds | 0.750 | 5.0 | 595 | 114 |

Configs: `configs/part3_agent_*.json`; results: `results/part3_*_litsearch_broad20/`.

**Is the estimate right?** In the 5-round run we compare each round's estimate with the share of the
round-5 relevant set that had been found by then (a lower bound on the true total, so actual coverage
is if anything lower than shown):

| After round | Estimated coverage | Actual share found | Mean error | Correlation |
|---|---|---|---|---|
| 2 | 0.65 | 0.50 | 0.22 | 0.49 |
| 3 | 0.82 | 0.69 | 0.15 | 0.43 |
| 4 | 0.88 | 0.86 | 0.09 | 0.13 |

## Findings

- The estimate moves the right way and adapts effort per question: 6 of 20 questions stopped after
  2 rounds, 3 ran all 5. Compared with the fixed 2 rounds it finds 46% more relevant papers and one
  more known answer (no question lost).
- It is **too optimistic**, by about 15 points after rounds 2 and 3. Capture-recapture assumes the two
  catches are independent, but our later queries are written from the papers already found, so they
  tend to re-find them. The agent therefore stops early: fixed 5 rounds finds 43% more relevant papers
  and one more known answer, at 53% more judging.
- Differences of one question out of 20 are not significant. The cost/coverage trade-off and the bias
  of the estimate are the solid results.

## What would improve it

Make the catches more independent (e.g. one round of citation following and one of fresh keyword
queries that are not shown the papers found so far), or correct the known bias by stopping at a higher
estimated coverage (e.g. 90%).
