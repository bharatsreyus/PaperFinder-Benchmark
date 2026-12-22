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

## More example questions (all cached)

Each was checked to replay with 0 Asta and 0 LLM calls, with the benchmark's answer paper at rank 1.
Paste them exactly as written (one changed character means a new 5-minute search).

| Question | Rank 1 |
|---|---|
| Which paper first applied the chain of thought concepts in 3D localization problem? | CoT3DRef (2023) |
| Have any research papers critically analyzed the performance speed of non-autoregressive translation models compared to autoregressive models | Non-Autoregressive Machine Translation: It's Not as Fast as it Seems (2022) |
| What are some scholarly articles that explore scaling laws for parameter-efficient prompt tuning techniques for fine-tuning language models? | The Power of Scale for Parameter-Efficient Prompt Tuning (2021) |
| What sources offer research on maintaining factual accuracy at the entity level in abstractive summary generation? | Entity-level Factual Consistency of Abstractive Text Summarization (2021) |
| Which vision-language model paper in 2023 developed techniques that reduce input tokens to improve model inference speed? | PuMer (2023) |
| What work first uses LLM to code robotic simulation tasks and show sim-to-real benefits with policy pre-training in simulation? | GenSim (2023) |
| Which machine learning paper proposed certified robustness in the malware detection domain? | DRSM (2023) |
| Is there a dataset that allows to perform aspect-based sentiment classification on French news? | MAD-TSC (multilingual news dataset) |
| Is there a theory paper that explains why sometimes tuning momentum does not boost performance for training a neural network? | The Marginal Value of Momentum for Small Learning Rate SGD (2023) |
| Is there a method that measures the information provided in a (model generated) rationale beyond what the original context provided? | REV (2022) |
| Can you suggest any literature that explores the idea of training neural networks to translate text passages into related questions? | Learning to Ask (2017) |
| Are there any studies that explore post-hoc techniques for hallucination detection at both the token- and sentence-level in neural sequence generation tasks? | Detecting Hallucinated Content in Conditional Neural Sequence Generation (2020) |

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

---

# In-depth walkthrough (node by node, and five questions dissected)

## How to present this, and how long it takes

All of it read aloud takes about **9-10 minutes**: 14 nodes at about 20 seconds each, plus the five
questions. **That does not fit in a 5-minute video.** Suggested cut:

| Show on screen (about 3 minutes) | Keep as backup (for questions) |
|---|---|
| Nodes 1 Understand, 3 Search, 4 Candidate pool, 5 Judge, 7 Dig deeper, 9 Final ranking | Nodes 2, 6, 8, 10, 11, 12, 13, 14 |
| Question 002 (hallucination) end to end: everything works, right paper rank 1 | Questions 011, 082 (also work) |
| Question 097 in one sentence: an honest failure (no abstract, judged 0) | Question 086 (never found) |

Order: run question 002 in the web page, then open each node's code while pointing at the matching
step line in "Steps". Line numbers below are from the current files.

## A. Node by node

Each block: **What** (with a real example), **Why**, **How**, **Where** (file, function, lines).

**1. Understand (analyze)**
- What: one LLM call turns the request into a form. Question 002 became type "topic" with four conditions, such as "operates at both token and sentence levels".
- Why: every later step needs the same clear conditions; the judge scores against them.
- How: one call with a JSON schema (`ANALYSIS_SCHEMA`), temperature 0.
- Where: `src/paperfinder/tools.py`, `analyze`, lines 158-173.

**2. Route by type**
- What: code, not the LLM, picks the path: one known paper, papers by named authors, or a topic. All five questions were "topic".
- Why: Find Papers showed a fixed route is predictable and cheap; "which paper first did X" questions still get the topic search.
- How: if/else on the type, the same as Asta's planner.
- Where: `src/paperfinder/agent.py`, `run_router`, lines 15-27; known paper `tools.py` `find_known_paper` 176-184; authors `search_by_metadata` 187-206.

**3. Search, round 1 (query writing, keyword, passages, recalled titles)**
- What: the LLM writes 4 queries; with the request itself that is 5. For 082 one was "RST Chinese news corpus". It also names titles it knows: for 011, 3 titles. Question 002 found 122 candidates.
- Why: different wordings reach different papers; passage search finds details missing from abstracts.
- How: each query runs as a passage search (`snippet_search`) and, if 8 words or fewer, a keyword search; 30 results each, 4 in parallel.
- Where: `tools.py`, `search_topic` 291-312, `_search` 94-99, `_run_searches` 102-116.

**4. Candidate pool and rank fusion**
- What: every paper found goes into one pool with a score. In 002 the right paper was returned 10 times, for example position 1 in one keyword search, so it was first of 266 in the pool.
- Why: a paper that many different searches agree on is more likely right.
- How: reciprocal rank fusion with k = 60: each hit adds 1/(60 + position).
- Where: `tools.py`, `_add`, lines 63-84; the formula is line 84.

**5. Judge**
- What: the LLM scores candidates 0 to 3 against the conditions. In 002 it judged 58 papers in round 1 and found 24 relevant.
- Why: search ranks by words, so a judge is needed to check meaning.
- How: the 100 best pool papers per round (300 per question), 8 per LLM call, 8 calls in parallel; it reads the abstract plus matching passages.
- Where: `tools.py`, `judge_relevance` 380-420; paper text built in `_describe` 133-138.

**6. Relevant set**
- What: papers with score 2 or 3. 002 ended with 53 relevant out of 266 candidates.
- Why: one clear line between "keep" and "drop" drives citations, gap check and coverage.
- How: filter on the judge score, sorted by score, then by the fusion score.
- Where: `tools.py`, `State.relevant`, lines 51-53.

**7. Dig deeper: citations**
- What: the agent follows citations of the 5 best papers. For 002 the seeds included "Detecting Hallucinated Content..."; this added 86 candidates.
- Why: good papers cite and are cited by other good papers (from PaperQA2).
- How: up to 60 citing and 60 cited papers per seed; the LLM keeps only those cited in a fitting sentence. Papers cited in 2 or more matching passages are added too.
- Where: `tools.py`, `expand_citations`, lines 319-367.

**8. Dig deeper: gap check**
- What: the LLM sees what was found and writes up to 3 new queries. For 002: "reference-free hallucination detection token sentence level NMT summarization". They added 58 candidates.
- Why: catch papers that use other words (from OpenScholar).
- How: one LLM call, then the same search and judge steps run again.
- Where: `tools.py`, `check_gaps` 423-435; loop in `agent.py` `run_router` 30-38.

**9. Final ranking (0-10)**
- What: the LLM rates the best 30 side by side. For 002: 10/10 for the right paper, 8/10 for the next.
- Why: the 0-3 judge leaves many ties; Find Papers loses points on order.
- How: one listwise LLM call over up to 30 papers: the 20 best relevant ones, topped up with the strongest near misses (judge score 1); stable sort by rating.
- Where: `tools.py`, `finish`, lines 469-501; the rating is 489-495.

**10. Answer**
- What: the ranked list with a reason for each paper. 002 returned 63 papers; the right one is first.
- Why: a researcher needs the order and a reason to trust it.
- How: relevant papers first, short list (1-3) for one-paper requests when switched on.
- Where: `tools.py`, `finish` 496-501; shown by `scripts/serve.py` and `scripts/run_agent.py`.

**11. Part 3: enough found? (optional)**
- What: after each round the agent estimates what share of the relevant papers it has. In the Part 3 run of question 002 it was 55% after round 2, so it searched again, then 80%, so it stopped. (The demo settings leave this off and always stop after 2 rounds.)
- Why: no system says when a search is complete; this sets effort per question.
- How: capture-recapture with Chapman's estimator: (n1+1)(n2+1)/(m+1) - 1; stop at 80% or 5 rounds.
- Where: `tools.py`, `estimate_coverage` 448-466; stop rule `agent.py` lines 39-42.

**12. Orchestrator loop**
- What: the code that runs the steps in order and repeats round 2.
- Why: a fixed order is reproducible and was what we could test in time.
- How: router with 2 rounds by default; an LLM-driven mode (`run_agent`) exists but was not scored.
- Where: `agent.py`, `run_router` 15-43; `run_agent` 61-94.

**13. Cache**
- What: every Asta answer and LLM answer is stored. That is why question 002 replays in about 1 second.
- Why: repeatable results, and no cost for reruns.
- How: SQLite table keyed by a SHA-256 hash of the exact request; failed calls are not stored.
- Where: `src/paperfinder/clients.py`, `_cached` 41-58, used by `asta` 86-111 and `chat` 114-138.

**14. Web page**
- What: question box, live steps, ranked list with both scores.
- Why: a service like Find Papers, not just a script.
- How: standard-library HTTP server on 127.0.0.1; steps stream to the browser as server-sent events.
- Where: `scripts/serve.py`, `Handler` lines 78-131.

## B. Five questions dissected

The first five questions of `data/manual/litsearch_dev.csv`, replayed from the cache with the demo
settings and the network blocked. Each replay returned exactly the same ranked list as the saved final
run. Questions 002, 011 and 086 made 0 new calls. 082 and 097 also make 3 and 1 Asta citation lookups
that failed in the original run too (failures are not cached); they change nothing but add waiting
time live, so use 002, 011 or 086 on camera.

**002 (broad, top 20 counts): post-hoc hallucination detection at token and sentence level.** Works.

| Step | What happened |
|---|---|
| Understand | topic; 4 conditions (post-hoc; hallucination detection; token and sentence level; sequence generation) |
| Search 1 | 5 queries, 0 recalled titles; 122 candidates. Example query: "post-generation factuality verification subword and clause granularity NLP" |
| Fusion | right paper found 10 times, e.g. keyword search position 1 (+0.0167), passage search position 4 (+0.0159); pool rank 1 of 266 |
| Judge 1 | 58 judged, 24 relevant |
| Citations | 5 seeds (first: "Detecting Hallucinated Content..."), 86 new |
| Gap check | 3 queries, e.g. "uncertainty-based hallucination detection token granularity sequence generation"; 58 new |
| Judge 2 | 100 judged, 53 relevant |
| Final 0-10 | 10 Detecting Hallucinated Content; 8 Hallucination Detection and Mitigation; 6 Survey of Hallucination in NLG; 5 Evaluating the Factual Consistency...; 5 (next) |
| Result | 63 papers. Right papers at rank 1 (judge 3, rating 10) and rank 4 (judge 2, rating 5). Both count. |

**011 (broad): evaluating text generation on several dimensions, T5 / FLAN-T5.** Works.

| Step | What happened |
|---|---|
| Understand | topic; 4 conditions (evaluation methods; T5 or FLAN-T5; summary level; turn level) |
| Search 1 | 5 queries + 3 recalled titles; 233 candidates |
| Fusion | right paper found 3 times: keyword search position 11, recalled-title search position 25, cited in matching passages |
| Judge 1 | 100 judged, 27 relevant |
| Citations | 5 seeds (DecompEval, X-Eval, Fusion-Eval, ...), 59 new |
| Gap check | 3 queries, e.g. "multi-dimensional evaluation framework text generation T5 FLAN-T5"; 98 new |
| Judge 2 | 100 judged, 47 relevant |
| Final 0-10 | 10 DecompEval; 9 GPTScore; 9 X-Eval; 9 Towards a Unified Multi-Dimensional Evaluator (right paper); 8 Fusion-Eval |
| Result | right paper at rank 4 (judge 2: "does not mention T5"; rating 9 lifted it). Counts. |

**082 (specific, top 5 counts): a Chinese newswire discourse treebank.** Works.

| Step | What happened |
|---|---|
| Understand | topic; 3 conditions (discourse treebank; Chinese newswire; large enough for splits) |
| Search 1 | 5 queries, 0 titles; 168 candidates. Example: "RST Chinese news corpus" |
| Fusion | right paper found 12 times, e.g. passage search position 1 twice; pool rank 3 of 285 |
| Judge 1 | 100 judged, 20 relevant |
| Citations | 5 seeds; 3 seed lookups failed at Asta, 69 new |
| Gap check | 3 queries, e.g. "Chinese discourse parsing benchmark newswire corpus"; 48 new |
| Judge 2 | 100 judged, 33 relevant |
| Final 0-10 | 10 The Chinese Discourse TreeBank; 9 Building Chinese Discourse Corpus (right paper); 6 PDTB-style Discourse Annotation of Chinese Text; 4 CNA; 4 (next) |
| Result | right paper at rank 2 (judge 2, rating 9). Counts. |

**086 (broad): guidelines for probing models without training on a new task.** Missed.

| Step | What happened |
|---|---|
| Understand | topic; 4 conditions (guidelines; probing; what models capture; no new task) |
| Search 1 | 5 queries + 5 recalled "titles" (really keywords, e.g. "probing classifiers"); 330 candidates |
| Judge 1 | 100 judged, 25 relevant |
| Citations | 5 seeds (DirectProbe, Probing Classifiers: Promises..., ...), 149 new |
| Gap check | 3 queries drifted off topic, e.g. "activation patching causal tracing mechanistic interpretability"; 151 new |
| Judge 2 | 100 judged, 65 relevant |
| Final 0-10 | 9 What you can cram into a single vector; 9 Understanding intermediate layers...; 8 DirectProbe; 8 Local Interpretations...; 8 (next) |
| Result | 75 papers, but the right paper ("Does My Representation Capture X? Probe-Ably") was **never found by any search**: lost at the search step. |

**097 (specific): open information extraction beyond verbs (nouns, adjectives).** Missed.

| Step | What happened |
|---|---|
| Understand | topic; 2 conditions (beyond verbs; nouns and adjectives) |
| Search 1 | 5 queries + 3 recalled titles; 209 candidates |
| Fusion | right paper ("Open Language Learning for Information Extraction", 2012) found 4 times, e.g. keyword position 1 and 3; pool rank 9 of 356 |
| Judge 1 | 100 judged, 9 relevant |
| Citations | 5 seeds (Boosting Open IE with Noun-Based Relations, ...); 1 seed lookup failed at Asta; 70 new |
| Gap check | 3 queries, e.g. "Nominal Open Information Extraction techniques"; 77 new |
| Judge 2 | 100 judged, 21 relevant |
| Final 0-10 | 10 Boosting Open IE with Noun-Based Relations; 9 The Triplex Approach...; 7 Demonyms and Compound Relational Nouns...; 6 ReNoun; 4 (next) |
| Result | right paper found early but **judged 0**: Asta has no abstract for it ("No abstract provided; cannot verify"). Lost at the judge step, so it never reached the final ranking. |

Summary: 3 of 5 right (002, 011, 082). The two misses show the two main loss types of the final agent:
never found (086) and judged without text (097).
