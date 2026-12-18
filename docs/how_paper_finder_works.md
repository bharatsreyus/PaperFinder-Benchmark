# How Asta Paper Finder works (and what we reuse)

**In one line.** Paper Finder is a fixed pipeline, not a free-roaming agent: an LLM reads the question, the code picks a search route, several search tools collect candidate papers, an LLM judges each candidate, and a formula sorts them.

## 1. The pipeline

```mermaid
flowchart TD
    Q[User question] --> A[Query analyzer LLM<br/>intent, filters, qualifiers]
    A --> P{Planner<br/>picks a flow}
    P -->|wants one paper| K[Known-paper flow]
    P -->|author, venue, year| M[Metadata flow]
    P -->|papers about X| T[Topic flow]
    K --> J[Relevance judge LLM]
    M --> J
    T --> J
    J -->|topic flow only: needs more| T
    J --> R[Ranker formula] --> O[Sorted list with reasons]
```

**Intent identification** is the first LLM call. It turns free text into a small form: *does the user want one paper or a set? which authors, venues, years? any words like "recent" or "classic"? what is the topic?* The planner then reads that form and picks a flow with ordinary code. The form, not the raw question, is what later steps receive.

| Flow | Example question | What it does |
|---|---|---|
| **Known paper** (navigational) | "the paper that introduced LoRA" | Three tries in parallel: title search, an LLM guesses the title and it is verified, and a search of sentences where other papers cite it |
| **Metadata** | "papers by Yoav Goldberg at ACL 2023" | Finds the author's ID, lists their papers, filters by venue and year in code. No topic search needed |
| **Topic** (semantic) | "methods that shrink LLMs without retraining" | Many searches, LLM judging, citation tracking, repeated for a few rounds (section 4) |

## 2. Do the flows have their own LLMs and contexts?

No flow keeps a chat history. Each step is a **separate, short LLM call** with its own prompt and a JSON answer. Steps pass data (the form, the candidate list), not conversation.

| Step | Model in Ai2's released code | Context it sees |
|---|---|---|
| Query analysis, query rewriting, title guess, relevance judging | Gemini 2.0 Flash | Only the question, or the question plus one paper |
| Metadata planning | GPT-4o | The analysed form |
| Reranking citation results | Cohere `rerank-english-v3.0` (not an LLM) | Query plus one text |

"LLM tools" here are plain functions the code calls, not tools the LLM chooses: Semantic Scholar search, title match, author lookup, citations, snippet search and dense search.

## 3. Where the papers live (the corpus)

We do not download papers. They sit in **Semantic Scholar's database**, run by Ai2, and we query it over the internet. Each paper has a fixed **corpus ID**, which is also what the benchmarks use as answers.

```mermaid
flowchart LR
    subgraph S2[Semantic Scholar servers]
      G[Paper records: title, abstract, authors,<br/>venue, year. Over 200 million papers]
      C[Citation graph:<br/>who cites whom]
      X[Snippet index: 285.6M passages<br/>from 11.7M full-text papers]
    end
    Agent[Our agent] -->|keyword / title / author search| G
    Agent -->|citations, references| C
    Agent -->|snippet search| X
```

**Our corpus is the same one**, reached with your Asta tool key. Limit: full text exists for only 11.7M open-access papers. The rest are searchable by title and abstract only.

## 4. The search terms, explained

| Term | Meaning | Algorithm behind it |
|---|---|---|
| **Keyword search** | Match the query's words against titles and abstracts | Classic word matching (BM25-style scoring), then Semantic Scholar's own learned ranker |
| **Dense search** | Match by meaning, not exact words | Text and query become vectors (embeddings); nearest vectors win |
| **Snippet search** | Search inside paper bodies. Returns passages (up to 480 tokens), each tied to its paper | Hybrid: 0.6 x embedding similarity + 0.4 x BM25. Embedding model: `mxbai-embed-large-v1` |
| **Query reformulation** | The LLM rewrites the question several ways (keywords, synonyms, a different angle) because one phrasing misses papers that use other words | One LLM call returning several queries; results are pooled |
| **Reranker** | A small model that reads query and text *together* and gives a match score. More accurate than search, cheaper than an LLM | Cross-encoder (Cohere rerank) |
| **Relevance judge** | The LLM splits the topic into sub-criteria, scores each for a paper, and combines them | One LLM call per paper, using title, abstract and snippets |
| **Ranker** | The final sort | A formula: mostly the judge's score, plus recency or citation count when the user says "recent" or "classic" |

**Search, rerank and judge form a funnel.** Each stage is slower and smarter than the one before, so it only sees what survived:

```mermaid
flowchart LR
    A[Search<br/>thousands of papers<br/>milliseconds] --> B[Rerank<br/>hundreds<br/>cheap model] --> C[LLM judge<br/>up to 250<br/>one call each] --> D[Ranker<br/>final list]
```

**Citation tracking.** Semantic Scholar already extracted every paper's reference list, so the graph is ready to query. From a paper judged relevant we ask two things:

```mermaid
flowchart LR
    R[Older papers it cites<br/>backward / references] --> P((Relevant paper)) --> F[Newer papers citing it<br/>forward / citations]
```

Both sets join the candidate pool and get judged. This finds papers that no query wording would reach. The topic flow repeats search, judge and citation tracking until it has enough relevant papers or has judged too many candidates.

## 5. What we copy and what we change

| Paper Finder | Our agent |
|---|---|
| Gemini 2.0 Flash, GPT-4o | One open model on DeltaAI |
| Private dense indices | Public snippet search (same hybrid idea) |
| Cohere reranker | LLM judge only at first; a reranker is an optional add-on |
| Semantic Scholar corpus and citation graph | Same, through the Asta tools |

## Sources

- Ai2, *Paper Finder* blog: https://allenai.org/blog/paper-finder (flows, iteration, judging, ranking)
- `allenai/asta-paper-finder` code overview: https://deepwiki.com/allenai/asta-paper-finder (which model runs which step, reranker)
- Singh et al., *Ai2 Scholar QA*, 2025: https://arxiv.org/abs/2504.10861 (snippet index size, 0.6/0.4 hybrid, embedding model)
- Asta Scientific Corpus tools: https://allenai.org/asta/resources/mcp

Notes on certainty: the snippet index figures come from Ai2's Scholar QA paper, which uses the same index. Semantic Scholar does not publish the exact keyword-search formula, so that row describes its general design. The corpus size is approximate.
