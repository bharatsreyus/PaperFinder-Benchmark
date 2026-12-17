# Phase 1 report: benchmarks and how the existing experts score

**Goal.** Before building our own paper-finding agent, measure how well two existing tools find papers: **Asta Paper Finder** (Ai2's research agent) and **Google Scholar**. Our agent will later be scored the same way, so these numbers are the targets to beat.

## 1. The two benchmarks

A benchmark is a list of search questions with a known way to check the answers.

| | PaperFindingBench (Ai2, 2025) | LitSearch (Princeton, 2024) |
|---|---|---|
| Questions | 267 test questions | 597 questions |
| Kinds | **Navigational** (38): find one known paper. **Metadata** (35): find papers by author, venue or year. **Semantic** (194): find papers about a topic | **Specific** (about 1 to 2 right papers) and **Broad** (several right papers) |
| How answers are checked | Navigational and metadata: fixed answer list. Semantic: an AI judge reads each returned paper | Fixed answer list |
| Score | F1 (balance of "found the right ones" and "did not return wrong ones"). Semantic: recall combined with ranking quality | Recall@5 for specific, Recall@20 for broad (share of right papers in the top 5 or 20) |

Running a website by hand for hundreds of questions is not practical, so both tools were tested on a **fixed random sample of 50 questions per benchmark** (seed stored in `configs/manual_samples.json`). Asta's own published run covers the full PaperFindingBench test set, so that is scored in full as well.

## 2. How every system is scored

Every system goes through the same pipeline, so the comparison is fair.

```mermaid
flowchart LR
    Q[Benchmark question] --> S[System: Asta or Scholar]
    S --> R[Raw results]
    R --> C[Converter]
    C --> F[Shared format: ranked paper IDs]
    F --> X{Question type}
    X -->|fixed answer list| A[Compare with answer list]
    X -->|semantic| J[AI judge rates each paper]
    A --> SC[Score]
    J --> SC
```

**Where the results came from**

- **Asta on PaperFindingBench:** Ai2's published result log for its own run. We did not rerun the search. We rescored it with our scorer.
- **Asta on LitSearch:** the live Asta website, "Standard search" mode, top 20 results kept.
- **Google Scholar, both benchmarks:** searched in a signed-out browser, top 20 results kept. Scholar shows titles, not paper IDs, so each title was matched to the answer list by title similarity (at least 0.90). For semantic questions the judge needs the abstract, which was looked up in OpenAlex: found for 337 of 400 results, and the other 63 were judged on Scholar's own snippet.

**Check on the scorer.** For the 73 fixed-answer questions, our scores match Ai2's official per-question scores exactly (0 mismatches).

## 3. The AI judge for semantic questions

Semantic questions have no fixed answer list. Ai2's scorer shows each returned paper to GPT-4o and asks how well it meets the question's criteria. We cannot use OpenAI, so we replaced only the model and kept Ai2's prompt, parsing and scoring formula unchanged.

```mermaid
flowchart LR
    P[Question criteria + one returned paper] --> M[Judge: Qwen3.8-27B on a DeltaAI GPU]
    M --> L[Relevance level 0 to 3]
    L --> SS[Semantic score per question]
    G[GPT-4o's 9,206 logged judgements] -.->|1,000 sampled, same prompts| M
    M -.-> AG[Agreement check]
```

**Can the open judge be trusted?** Ai2's log contains 9,206 of GPT-4o's judgements with the exact prompts. We replayed a random 1,000 through our judge.

| Measure | Result |
|---|---|
| Usable answers from our judge | 1,000 of 1,000 |
| Same "perfectly relevant or not" verdict as GPT-4o | 94.7% (kappa 0.62) |
| Same 0 to 3 level | 61.4% (within one level: 92.2%) |
| Papers called perfectly relevant | GPT-4o 8.5%, ours 6.6% |

Reading: agreement is moderate and our judge is **stricter** than GPT-4o. Because every system is graded by this same judge, comparisons between systems remain fair, but our semantic numbers are not directly comparable with Ai2's published ones.

## 4. Results

**PaperFindingBench** (score is F1, 0 to 1, higher is better)

| Question kind | Asta | Google Scholar | Questions |
|---|---|---|---|
| Navigational | 0.434 | 0.159 | 15 (sample) |
| Metadata | 0.580 | 0.032 | 15 (sample) |
| Semantic, our judge | 0.387 | 0.092 | 20 (sample) |
Note: on all 73 navigational and metadata questions of the full test set, Asta scores 0.510 (from Ai2's published run; Scholar was only run on the sample). Ai2's GPT-4o gives Asta 0.438 on the same 20 semantic questions (ours: 0.387, correlation across questions 0.71).

On semantic questions Scholar was read to 20 results while Asta returns up to 250, and the score rewards finding many relevant papers. Cutting Asta to its top 20 as well gives 0.220 against Scholar's 0.092, and 54% of Asta's top 20 are judged perfectly relevant against 21% of Scholar's. Asta is ahead at equal depth too.

**LitSearch** (50-question sample)

| Question kind | Asta | Google Scholar | Questions |
|---|---|---|---|
| Specific, Recall@5 | 0.757 | 0.460 | 37 |
| Broad, Recall@20 | 0.692 | 0.154 | 13 |
| Overall | 0.740 | 0.380 | 50 |

**Takeaways**

1. Asta beats Google Scholar on every question kind measured so far, by a wide margin on metadata and broad questions.
2. Scholar is weakest when a question needs filtering (authors, venues) or many right papers. It was built for keyword lookup.
3. **Targets for our agent:** LitSearch overall 0.74 (headline), PaperFindingBench navigational 0.43, metadata 0.58, semantic 0.39 with our judge (0.22 if only the top 20 results count).

## 5. Limits and what is left

- Samples are small (15 to 37 questions per group), so small differences are not reliable.
- PaperFindingBench's semantic answer estimates were built with Ai2's own tool, which favours Asta.
- Our judge is stricter than GPT-4o (section 3). A thinking-mode variant of the judge is untested.
- Not done yet: the small hand-built question set.

Every number above is traceable: `results/experiments.csv` lists each run with its code version, settings file and data fingerprints.
