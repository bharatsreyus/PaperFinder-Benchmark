# Existing frameworks: five LLM search systems to borrow from

Asta Paper Finder is one of several systems that put an LLM inside a literature search loop. This note covers five others, three research systems and two products, with the flow of each and the one idea worth taking. Our reference point is Paper Finder's fixed pipeline (see `how_paper_finder_works.md`).

## At a glance

| System | Kind | Who drives the search | Corpus | Signature idea |
|---|---|---|---|---|
| **PaSa** (ByteDance, ACL 2025) | Paper, open source | A trained LLM agent | arXiv via Google | The searcher is *trained* with reinforcement learning |
| **PaperQA2** (FutureHouse, 2024) | Paper, open source | An LLM agent choosing tools | Papers it downloads and parses | Summarise-then-score each passage |
| **OpenScholar** (UW and Ai2, 2024) | Paper, open source | Fixed pipeline with a feedback loop | 45M papers, 234M passages | The draft answer criticises itself and triggers new searches |
| **Undermind** | Product | Fixed pipeline, adaptive rounds | Semantic Scholar, about 200M papers | Estimates what share of relevant papers it has found |
| **Elicit** | Product | User-steered pipeline | 138M papers, PubMed, ClinicalTrials.gov | Explicit screening criteria with a quote for every decision |

## 1. PaSa: a searcher trained by reinforcement learning

```mermaid
flowchart LR
    Q[Query] --> C[Crawler LLM]
    C -->|Search: write a query| G[Google, arXiv only]
    C -->|Expand: pick a section| X[That section's references]
    G --> PQ[Paper queue]
    X --> PQ
    PQ -->|Stop: next paper, fresh context| C
    PQ --> S[Selector LLM: relevant? yes or no]
    S --> O[Results]
```

Two fine-tuned Qwen2.5-7B models. The **Crawler** reads one paper at a time and chooses an action: search, expand a section's references, or stop and move to the next paper. The **Selector** gives each queued paper a yes or no. The Selector's verdict is also the Crawler's training reward, so the Crawler learns which actions surface relevant papers. On 50 real queries it reaches Recall@20 of 0.58 against Google Scholar's 0.15.

**Idea to take:** citation expansion by *section*. It follows only the references of the section that matters ("Related work on pruning"), not all 60 references. Also: a small 7B model, trained for the job, beat a GPT-4o version of the same agent.

## 2. PaperQA2: the agent decides what to do next

```mermaid
flowchart TD
    Q[Question] --> A{Agent LLM<br/>picks a tool}
    A --> PS[Paper search:<br/>keyword query, parse full text]
    A --> GE[Gather evidence:<br/>top 30 chunks by embedding,<br/>LLM summarises and scores each 0 to 10]
    A --> CT[Citation traversal:<br/>citers and references of papers scoring 8+]
    PS --> A
    GE --> A
    CT --> A
    A -->|5+ good pieces of evidence| ANS[Answer with citations, or 'cannot answer']
```

No fixed order. The agent loops over three tools until it has enough evidence. Its key step, **RCS** (rerank and contextual summarisation), has an LLM rewrite each passage as a short summary *about the question* and score it, shrinking about 2,250 tokens to 200 to 400. The authors report the fixed-order version scored significantly lower. On LitQA2 it reached 85.2% precision against 73.8% for PhD-level humans.

**Idea to take:** only chase citations from papers the judge scored highly (8 of 10 or more), and let the system say "not enough evidence" rather than pad the list.

## 3. OpenScholar: the answer asks for more searching

```mermaid
flowchart LR
    Q[Query] --> R1[Dense search:<br/>own 234M-passage index]
    Q --> R2[Semantic Scholar<br/>keyword search]
    Q --> R3[Web search:<br/>arXiv, PubMed]
    R1 --> RR[Reranker:<br/>cross-encoder + citation count]
    R2 --> RR
    R3 --> RR
    RR --> D[Draft answer]
    D --> F[Self-feedback:<br/>what is missing?]
    F -->|new query| R1
    F --> V[Verify every citation] --> O[Final answer]
```

Three retrieval sources feed one reranker, which caps each paper at three passages and mixes in citation counts. After drafting, the model writes up to three feedback notes on its own draft. If a note says something is missing, it issues a new query. OpenScholar with an 8B model beat GPT-4o on correctness, and plain GPT-4o fabricated 78 to 90% of its citations.

**Idea to take:** gap-driven search. Ask the LLM "which part of the question is not yet covered by what we found?" and search for exactly that. The reranker was trained on labels made by a larger LLM, a cheap way to get one.

## 4. Undermind: knows when to stop

```mermaid
flowchart LR
    Q[Topic described<br/>in detail] --> S[Search: embeddings<br/>+ citations]
    S --> J[LLM sorts each paper:<br/>highly, closely, not relevant]
    J --> AD[Adapt: search again<br/>from what was relevant]
    AD --> S
    J --> E[Discovery curve:<br/>are new relevant papers<br/>still appearing?]
    E -->|still finding| AD
    E -->|flattened| O[Report + 'about 90% found']
```

Closed source, so this comes from its whitepaper as read by librarian Aaron Tay. It runs about three adaptive rounds over 3 to 5 minutes. As rounds go on it tracks how often a new relevant paper turns up. When that rate drops, it reports an estimate such as "about 90% of relevant papers found" and lets the user extend the search.

**Idea to take:** the coverage estimate. No other system tells the user how complete the search is, and Paper Finder does not either. This is a strong Part 3 candidate.

## 5. Elicit: visible criteria and human control

```mermaid
flowchart LR
    Q[Research question] --> SE[Search: semantic or Boolean,<br/>up to 1,000 papers]
    SE --> CR[Auto-written screening criteria,<br/>user can edit]
    CR --> SC[LLM checks each paper<br/>against each criterion,<br/>with a supporting quote]
    SC --> TH[User sets the score threshold]
    TH --> EX[Extract data into table columns]
    EX --> RP[Report: top 80 papers]
```

Built for systematic reviews. The screening criteria are shown to the user, who can edit them and move the threshold. Every include or exclude decision comes with a quote from the paper.

**Idea to take:** show the sub-criteria and let the user fix them before the expensive judging starts. Paper Finder also splits a query into sub-criteria but keeps them hidden.

## What this means for our agent

| Idea | From | Where it fits |
|---|---|---|
| Follow citations only from highly scored papers | PaperQA2 | Part 2, topic flow |
| Gap-driven follow-up queries | OpenScholar | Part 2, topic flow |
| Quote-backed, per-criterion judging | Elicit, Paper Finder | Part 2, relevance judge |
| Section-level citation expansion | PaSa | Part 2 if full text is available, otherwise Part 3 |
| Coverage estimate and principled stopping | Undermind | Part 3 candidate |
| User-editable criteria | Elicit | Part 3 candidate |
| Free agent or fixed pipeline | PaperQA2 against Paper Finder | An ablation: the evidence is split |

One open tension: PaperQA2 found that a free agent beat a fixed order, while Paper Finder, Undermind and OpenScholar all chose fixed pipelines. A later article by Tay notes that products are now moving toward agents, at a cost in predictability. Testing both on our benchmarks would be a finding in itself.

## Sources

- PaSa: https://arxiv.org/abs/2501.10120 (code: https://github.com/bytedance/pasa)
- PaperQA2: https://arxiv.org/abs/2409.13740
- OpenScholar: https://arxiv.org/abs/2411.14199
- Undermind: Aaron Tay's review, https://aarontay.substack.com/p/undermindai-different-type-of-ai-agent , and Undermind's whitepaper, https://www.undermind.ai/whitepaper.pdf
- Elicit: https://support.elicit.com/en/articles/7927169 and https://elicit.com/blog/systematic-review
- Fixed pipelines versus agents: https://aarontay.substack.com/p/from-fixed-search-workflows-to-agentic

Notes on certainty: Undermind and Elicit do not publish their internals, so their diagrams show documented behaviour, not code. The Undermind section relies on a 2024 review and the product has changed since. Community sources used were librarian blogs and reviews. My search did not surface Reddit threads with technical detail, so none are cited.
