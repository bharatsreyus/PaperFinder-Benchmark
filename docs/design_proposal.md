# Paper Finder agent: design proposal (v2, tool-based)

**Status:** proposed, awaiting approval. Replaces the earlier routed-pipeline proposal.
**Core change:** Paper Finder's fixed flows become **tools**. The same tools run under two orchestrators, a fixed router (Paper Finder style) and an LLM agent (PaperQA2 style), so the comparison between them is a result, not a guess.

## 1. Requirements

| Type | Requirement |
|---|---|
| Functional | Take a plain-language description; return a ranked list of papers (Semantic Scholar corpus IDs) with a one-line reason each |
| Functional | Handle three kinds of request: a known paper, a metadata request (author, venue, year), a topic |
| Functional | Run as a batch job over benchmark questions and as a live service with a web page |
| Quality | Beat or approach Asta: LitSearch 0.74; PaperFindingBench navigational 0.43, metadata 0.58, semantic 0.39 |
| Cost | Open models only, on DeltaAI. A bounded number of LLM calls per question |
| Reproducibility | Every run defined by a config file; every tool and LLM response cached and logged |
| Constraints | One developer, about 10 days, no paid LLM API, Asta tool key and Hugging Face token only |

Not in scope: building our own index of Semantic Scholar, multi-turn chat, user accounts.

## 2. Architecture

Four layers. Each layer talks only to the one below it, so any layer can be swapped without touching the others.

```mermaid
flowchart TD
    subgraph L4[Interfaces]
      UI[Gradio web page] --> API[FastAPI service]
      CLI[run_agent.py batch runner]
    end
    subgraph L3[Orchestrators: one is chosen in the config]
      RT[Fixed router]
      AG[LLM agent]
    end
    subgraph L2[Tools: shared by both orchestrators]
      T1[find_known_paper]
      T2[search_by_metadata]
      T3[search_topic]
      T4[expand_citations]
      T5[judge_relevance]
      T6[check_gaps]
      T7[finish]
    end
    subgraph L1[Clients: cached, retried, rate-limited]
      S2[Scholarly API client]
      LLM[LLM client]
      RR[Relevance scorer]
    end
    API --> RT
    API --> AG
    CLI --> RT
    CLI --> AG
    RT --> L2
    AG --> L2
    L2 --> L1
    S2 --> EXT1[(Semantic Scholar corpus<br/>via Asta tools + S2 Graph API)]
    LLM --> EXT2[(vLLM on DeltaAI<br/>or HF Inference Providers)]
```

**Design principles applied**

| Principle | How it shows up |
|---|---|
| Separation of concerns | Tools know *how* to search. Orchestrators know *when*. Clients know *where* the data is |
| Depend on interfaces | The relevance scorer is one interface with interchangeable backends: LLM judge, open reranker, and later Jev |
| Single source of state | One `SearchState` object holds everything for a question. Tools read and update it; nothing is hidden in prompts |
| Idempotent, cached calls | Same request, same cached answer. Reruns and ablations cost nothing and give identical inputs |
| Bounded work | Hard budgets on rounds, judged papers and tool calls, so no question can run away |
| Configuration over code | Orchestrator, models, budgets and switches live in a JSON config, as in Phase 1 |

## 3. The tools (the core logic)

Each tool is a reworked Paper Finder flow. Changes from Paper Finder are marked **new**.

| Tool | What it does | Change from Paper Finder |
|---|---|---|
| `find_known_paper` | Title search on the user's words, title search on an LLM title guess, snippet search; LLM verifies the top hits; returns 1 to 3 papers | Same idea |
| `search_by_metadata` | Resolves authors to IDs, lists their papers, filters venue and year in code | Same idea |
| `search_topic` | LLM writes 4 to 6 reformulations; each goes to snippet search and keyword search; results pooled and fused | Public snippet search replaces private dense indices |
| `expand_citations` | From highly judged papers only, fetches citers and references, then **keeps only citations whose citing sentence matches the query** | **New:** context-filtered citations (your idea 6); seeds limited to top-scored papers (PaperQA2) |
| `judge_relevance` | Scores each candidate against the query's sub-criteria, with a supporting quote | **New:** swappable scorer; optional cheap reranker stage before the LLM judge |
| `check_gaps` | Asks the LLM which sub-criteria are still poorly covered and returns targeted new queries | **New** layer (your idea 1, from OpenScholar) |
| `finish` | Ranks, writes reasons, returns the list | Same idea |

**How context-filtered citations work.** Semantic Scholar stores the sentence in which each citation is made. For a relevant paper P we fetch its citation records, score each citing sentence against the query with the relevance scorer, and add only the matches to the candidate pool. A paper cited by P for its dataset is dropped when the query is about methods. Fewer candidates reach the LLM judge, which cuts noise and cost together.

## 4. Two orchestrators over the same tools

```mermaid
flowchart LR
    subgraph R[Fixed router]
      A1[Analyse query] --> B1{Type?}
      B1 -->|known| C1[find_known_paper]
      B1 -->|metadata| D1[search_by_metadata]
      B1 -->|topic| E1[search_topic]
      E1 --> F1[judge_relevance] --> G1[expand_citations] --> H1[check_gaps]
      H1 -->|gaps and budget left| E1
      C1 --> Z1[finish]
      D1 --> Z1
      H1 --> Z1
    end
    subgraph G[LLM agent]
      A2[Analyse query] --> B2{LLM picks<br/>next tool}
      B2 --> T[Any tool] --> S[State summary] --> B2
      B2 -->|enough found<br/>or budget spent| Z2[finish]
    end
```

| | Fixed router | LLM agent |
|---|---|---|
| Who decides the next step | Code | The LLM, from a short state summary |
| Strength | Predictable cost, easy to debug | Can mix flows, for example metadata then topic, and stop early |
| Risk | Cannot adapt to unusual questions | A weaker open model may pick tools poorly |
| Evidence | Paper Finder, Undermind, OpenScholar | PaperQA2 reports the agent beats a fixed order |

The agent sees a compact summary (sub-criteria, counts, top titles, budget left), never the full candidate list. This keeps its context small and its decisions cheap.

## 5. Data model and contracts

```
SearchState
  query            original text
  analysis         type, filters, sub-criteria, qualifiers
  candidates       {corpus_id -> Candidate}
  trace            ordered list of tool calls with inputs, outputs, timings
  budget           rounds_left, judgements_left, tool_calls_left

Candidate
  corpus_id, title, abstract, year, venue, citation_count
  sources          which tool and query found it, with rank
  snippets         matching passages or citing sentences
  judgement        per-criterion scores, overall score, quote   (empty until judged)
```

Service contract: `POST /search {query, mode}` returns `{results: [{corpus_id, title, score, reason}], trace_id}`. The batch runner writes the shared Phase 1 format (ranked corpus IDs per question), so the existing scorers run unchanged.

## 6. Reliability, cost and observability

| Concern | Design |
|---|---|
| API limits and failures | One client with retry, exponential backoff and a rate limiter. A failed tool returns a partial result, never crashes the question |
| Caching | SQLite, keyed by a hash of the request. Covers API calls and LLM calls (temperature 0) |
| LLM output errors | JSON schema on every call; one repair retry; safe default on second failure |
| Runaway cost | Defaults: 3 rounds, 300 judged papers, 12 agent tool calls per question |
| Observability | Each question saves a trace file: every tool call, LLM call count, seconds. Feeds the cost columns of the evaluation |
| Load | Benchmarks: about 860 questions, run with a small worker pool. Demo: one user. No scaling work is needed |

## 7. Technology choices

| Part | Choice | Why this and not more |
|---|---|---|
| Orchestration | LangGraph | Expresses both the router graph and the tool-calling agent; small enough for a 10-day project |
| Agent LLM | Open model served by vLLM on DeltaAI, from a different family than the Qwen judge | Avoids the judge favouring its own outputs; chosen by a 10-question pilot |
| Paper data | Asta Scientific Corpus tools; Semantic Scholar Graph API for references and citing sentences | Same corpus IDs as the benchmarks |
| Service and UI | FastAPI and a single Gradio page that also shows the tool trace | One command to start; the trace makes the demo video self-explaining |
| Storage | SQLite cache and JSON trace files | No server to run |

## 8. Trade-offs made explicit

| Decision | Gain | Cost |
|---|---|---|
| Build both orchestrators | A direct, fair comparison for the report | About one extra day |
| No own dense index | Feasible in the time; no storage | Recall is capped by what the public APIs return |
| LLM judge on every final candidate | Best precision | Most of the run time; the reranker stage is there to cut it |
| Open models only | Free and reproducible | Weaker tool choice than GPT-4-class models |

## 9. Evaluation

Same samples, scorers and judge as Phase 1. Each row is one config file.

| Experiment | Question it answers |
|---|---|
| Router against agent | Does letting the LLM choose tools help with an open model? |
| Citations: none, all, context-filtered | Does your citation filter raise precision without losing recall? |
| Scorer: none, reranker, LLM judge, reranker then judge | How much relevance checking is worth its cost? |
| With and without `check_gaps` | Does the new layer find papers the first round missed? |
| Two or three agent LLMs | How much does the model matter? |
| Full sets with the best config | Headline numbers against Asta and Google Scholar |

## 10. Build order

1. Clients with cache and retry. Smoke test on 3 questions, including whether citing sentences come back as expected.
2. `SearchState`, the tools, and unit tests on cached responses.
3. Fixed router and the batch runner. First benchmark numbers.
4. LLM agent over the same tools.
5. DeltaAI job file and the experiment configs.
6. FastAPI service and Gradio page.

## 11. Open items and what to revisit

- **Verify first:** DeltaAI compute nodes can reach the internet; rate limits of the Asta key; coverage of citing sentences (not every citation has one, so the filter falls back to title and abstract).
- **Later:** Jev as a fourth relevance scorer, if access comes through.
- **Part 3 hooks:** a coverage estimate with principled stopping (Undermind), and user-editable sub-criteria (Elicit). Both attach to `SearchState` without changing the tools.
- **If this grew:** replace SQLite with a shared cache, add our own dense index over a subject subset, and run tools concurrently.

Background: `how_paper_finder_works.md` and `existing_frameworks.md` in this folder.
