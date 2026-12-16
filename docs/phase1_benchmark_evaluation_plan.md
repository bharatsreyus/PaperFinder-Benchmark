# Phase 1: Establishing the benchmark and evaluating existing experts

Plan written 16 Dec 2026. Nothing in this plan has been coded yet.

## Goal

Measure how well the two existing experts, Asta Paper Finder and Google Scholar, find papers on two public benchmarks. Build the scoring pipeline once, so that our own agent can be scored the same way as soon as it exists.

**Done means:** a results table with a score for each expert on each benchmark, produced by scripts that anyone can re-run.

## The three systems

| # | System | Role in this phase |
| --- | --- | --- |
| Expert 1 | Asta Paper Finder (Ai2) | Evaluated |
| Expert 2 | Google Scholar | Evaluated |
| Ours | Our paper finder agent | Not built yet. This phase only makes the pipeline ready for it |

The PhD-rubric agent has been dropped.

## The two benchmarks

| | PaperFindingBench | LitSearch |
| --- | --- | --- |
| Made by | Ai2, 2025 | Princeton, 2024 |
| Queries | 267 test + 66 practice | 597 |
| Query types | Semantic (242), navigational (48), metadata (43) | Specific (442), broad (155) |
| Answer key | Exact for navigational and metadata. AI-judged for semantic | Exact for all. Almost always one right paper per question |
| Score | F1 (exact types). Recall + nDCG (semantic) | Recall@5 (specific), Recall@20 (broad) |

The small hand-built query set is postponed and is not part of this phase.

## The pipeline

Every system goes through the same seven steps. Only the first four differ between systems.

```mermaid
flowchart LR
    Q[Query] --> S[System]
    S --> R[Raw output]
    R --> C[Converter]
    C --> F[Shared format]
    F --> SC[Scorer]
    K[Answer key] --> SC
    SC --> X[Score]
```

What is built once and what is built per system:

```mermaid
flowchart TB
    subgraph PER_SYSTEM [Built once per system]
        C1[Converter: Asta log]
        C2[Converter: Google Scholar]
        C3[Converter: our agent]
    end
    subgraph SHARED [Built once, used by everyone]
        F[Shared results format]
        S1[Scoring rule: PaperFindingBench exact-answer]
        S2[Scoring rule: LitSearch]
        J[AI judge for semantic queries]
    end
    C1 --> F
    C2 --> F
    C3 --> F
    F --> S1
    F --> S2
    F --> J
```

### Shared results format

One line per query. A query ID, then the papers the system returned, best first, as Semantic Scholar corpus IDs.

```json
{"query_id": "specific_1", "system": "asta", "results": [{"paper_id": "13756489", "evidence": "..."}]}
```

`evidence` is only needed for PaperFindingBench semantic queries, where the judge reads it.

## Where each combination stands

| | PaperFindingBench | LitSearch |
| --- | --- | --- |
| Expert 1: Asta | Results downloaded (Ai2's own run, 267 test queries). Needs converter and scoring | No results. Collect by hand on a sample |
| Expert 2: Google Scholar | No results. Collect by hand on a sample | No results. Collect by hand on a sample |
| Our agent | Later phase | Later phase |

## Sub-phases

```mermaid
flowchart TB
    P0[1.0 Benchmarks chosen and downloaded - DONE]
    P1[1.1 Shared format and scorer]
    P2[1.2 Asta converter and scorer check]
    P3[1.3 Pick the query samples]
    P4[1.4 Collect results by hand]
    P5[1.5 Google Scholar converter]
    P6[1.6 AI judge on DeltaAI]
    P7[1.7 Score everything and write up]
    P0 --> P1 --> P2 --> P7
    P0 --> P3 --> P4 --> P5 --> P7
    P0 --> P6 --> P7
```

| Sub-phase | What happens | Output | Who | Estimate |
| --- | --- | --- | --- | --- |
| 1.0 | Survey benchmarks, choose two, download data and Asta's results | Data in `ResearchAgent` folder | Done | Done 15 to 16 Dec |
| 1.1 | Define the shared format. Write the scorer for LitSearch and for the exact-answer PaperFindingBench queries | `score.py` | Claude | 0.5 day |
| 1.2 | Convert Asta's log to the shared format. Score it. Confirm the numbers match Ai2's | Converter + a pass/fail check | Claude | 0.5 day |
| 1.3 | Choose the queries for manual runs with a fixed random seed, spread across query types | Frozen sample lists | Claude | 0.25 day |
| 1.4 | Run the samples by hand: Scholar on both benchmarks, Asta's live site on LitSearch. Record top 20 per query | Filled spreadsheets + saved pages | Sandeep | 1 to 2 days |
| 1.5 | Convert the spreadsheets to the shared format. This includes matching each paper title to its Semantic Scholar ID | Converter + matched results | Claude | 0.5 day |
| 1.6 | Serve an open model on DeltaAI as the judge. Check it against about 100 hand-labelled pairs. Judge the semantic queries | Judge setup + agreement rate | Both | 1 to 2 days |
| 1.7 | Score every cell. Build the results table. Write the findings | Results table + notes for the report | Claude | 0.5 day |

Estimates are rough guesses, not measurements. Sub-phases 1.1 to 1.2, 1.3 to 1.5, and 1.6 are three tracks that can run side by side.

```mermaid
gantt
    title Phase 1 timeline (estimated)
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    section Setup
    1.0 Benchmarks chosen and downloaded :done, p0, 2026-12-15, 2d
    section Scoring track
    1.1 Shared format and scorer         :p1, 2026-12-17, 1d
    1.2 Asta converter and scorer check  :p2, after p1, 1d
    section Manual track
    1.3 Pick the query samples           :p3, 2026-12-17, 1d
    1.4 Collect results by hand          :p4, after p3, 2d
    1.5 Google Scholar converter         :p5, after p4, 1d
    section Judge track
    1.6 AI judge on DeltaAI              :p6, 2026-12-17, 3d
    section Wrap-up
    1.7 Score everything and write up    :p7, after p5, 1d
```

## How we know the scorer is right (sub-phase 1.2)

Asta's log holds both the papers it returned and the score Ai2's official scorer gave. Our scorer must reproduce these numbers from the same papers:

| Query type (test set) | Queries | Ai2's logged average |
| --- | --- | --- |
| Navigational (`specific_*`) | 38 | 0.3885 |
| Metadata (`metadata_*`) | 35 | 0.6416 |
| Semantic (`semantic_*`) | 194 | 0.3548 (needs the judge, checked in 1.6) |
| All | 267 | 0.3972 |

## Decisions already made

- Benchmarks: PaperFindingBench and LitSearch.
- Asta on PaperFindingBench: reuse Ai2's published run. We cannot re-run Asta ourselves, because its open-source copy needs OpenAI, Cohere, Google and Semantic Scholar keys we do not have.
- AI judge: an open model on NCSA DeltaAI, not GPT-4o. Scores from it are comparable between our runs, not with Ai2's published 39.7, so Asta's papers get re-judged with the same judge.
- Every system searches all papers, not LitSearch's fixed library of 64,183. Our LitSearch numbers are therefore not comparable with the retriever scores in the LitSearch paper.
- Google Scholar and the live Asta site are run by hand, following the written procedure in the protocol doc.

## Decisions still open

| Question | Suggested answer |
| --- | --- |
| How many queries in each manual sample? | 50 per benchmark. With 50, a score carries roughly plus or minus 14 points of uncertainty |
| Does the Scholar sample on PaperFindingBench include semantic queries? | Yes, but they wait for the judge |
| Which open model is the judge? | Decide after checking what runs on DeltaAI |
| Date limits | PaperFindingBench: papers before 2025-06-01 (the benchmark's own rule). LitSearch: papers up to end of 2024 |

## Risks

| Risk | What we do about it |
| --- | --- |
| Manual collection is slow or error-prone | Fixed checklist, saved pages, a second pass on 5 queries |
| Titles from Scholar fail to match a Semantic Scholar ID | Log every failure and resolve by hand |
| The judge model disagrees with human labels | Measure agreement first. Move to a larger model if it is poor |
| DeltaAI setup problems (ARM processors, tunnelling) | Fallback is NCSA's batch tool, LLMFlux |
| PaperFindingBench favours Asta | Its semantic answer-set sizes were estimated by running Asta itself. State this in the report and lean on LitSearch as the independent check |

## Files and facts for whoever implements this

**Root folder:** `C:\Users\bsrey\Projects\ResearchAgent`

| Path under root | Contents |
| --- | --- |
| `astabench-data\astabenc-data\benchmark\tasks\paper_finder_bench\test_2025_05.json` | 267 test queries. Each item has `input.query_id`, `input.query`, `scorer_criteria` |
| `...\validation_2025_05.json` | 66 practice queries: 48 semantic, 10 navigational, 8 metadata |
| `...\normalizer_reference.json` | Used by the official semantic scorer |
| `astabench-data\astabenc-data\submissions\1.0.0-dev1\test\aryeh_tiktinsky_ai2_Asta_Paper_Finder_2025-08-07T19-03-14\*.eval` | Asta's run, 229 MB. A zip file holding `header.json` and one `samples/<query_id>_epoch_1.json` per query |
| `astabench-data\astabenc-data\extracted\asta_paper_finder_per_query.csv` | Per-query score, result count and top 20 IDs, pulled from the log |
| `litsearch-data\query\full-00000-of-00001.parquet` | 597 LitSearch questions. Columns: `query_set`, `query`, `specificity`, `quality`, `corpusids` |
| `litsearch-data\litsearch_queries.jsonl` | Same, as plain text, with an added `query_id` (`litsearch_000` to `litsearch_596`) |

**Facts checked by opening the files:**

- In the Asta log, each sample's returned papers are at `output.choices[0].message.content`, as JSON of the form `{"output": {"query_id": ..., "results": [{"paper_id": ..., "markdown_evidence": ...}]}}`.
- Each sample's official score is at `scores.score_paper_finder.value`, with details in `.metadata`.
- Navigational and metadata answer keys look like `{"corpus_ids": ["13756489"]}`.
- Semantic answer keys hold `known_to_be_good`, `known_to_be_bad`, and weighted `relevance_criteria`.
- Query ID prefixes give the type: `specific_` is navigational, `metadata_`, `semantic_`.
- LitSearch `specificity` is 1 for specific and 0 for broad. `query_set` values are `inline_acl`, `inline_nonacl`, `manual_acl`, `manual_iclr`.

**Facts read from Ai2's code, not yet run:**

- The official scorer lives in `astabench/evals/paper_finder/` in the `allenai/asta-bench` repository (`task.py`, `eval.py`, `relevance.py`).
- It keeps at most 250 results per query and drops papers dated on or after 2025-06-01.
- Its judge is set by `GRADER_MODEL_NAME = "openai/gpt-4o-2024-11-20"` in `relevance.py`.

**Access notes:**

- The `allenai/asta-bench` datasets are gated. Do not put their contents in a public repository.
- Available keys: Hugging Face token and Asta tool key. No OpenAI, Cohere, Google or search-service keys.
- API keys stay in a local `.env` file and are never pasted into chat or committed.

## Related documents

- Benchmark survey and recommendation: https://claude.ai/artifact/F9ayiLB4cu1QGGGykunY3x
- The two benchmarks, explained simply: https://claude.ai/artifact/N2c95BSFsNvp6yLLuwcBY6
- Benchmark test protocol (manual procedure, DeltaAI judge setup): https://claude.ai/artifact/DDkDkKooVASyP523mrcyfF
