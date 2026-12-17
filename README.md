# PaperFinder Benchmark

**What is this?** A small toolkit that measures how good a tool is at finding research papers.

We used it to test two existing tools, **Asta Paper Finder** and **Google Scholar**. Next we will build our own paper-finding agent and test it the same way.

Full write-up: [`docs/phase1_report.md`](docs/phase1_report.md)

## The idea in one picture

```mermaid
flowchart LR
    Q[A search question] --> S[A tool searches]
    S --> R[Its list of papers]
    R --> G[We grade the list]
    G --> N[A score from 0 to 1]
```

We ask each tool the same questions, grade its answers the same way, and compare the scores.

## The questions

We use two public sets of test questions.

| Set | What the questions look like | How answers are graded |
|---|---|---|
| **PaperFindingBench** | "Find this exact paper", "Find papers by these authors", "Find papers about this topic" | Against a known answer list. For topic questions, an AI judge reads each paper |
| **LitSearch** | Questions a researcher would ask while writing a paper | Against a known answer list |

## Results so far

Higher is better. 1.0 would be perfect.

| Test | Asta | Google Scholar |
|---|---|---|
| LitSearch, overall | **0.74** | 0.38 |
| PaperFindingBench, find an exact paper | **0.43** | 0.16 |
| PaperFindingBench, find by author or venue | **0.58** | 0.03 |
| PaperFindingBench, find by topic | **0.39** | not run yet |

Asta wins everywhere. These are the scores our own agent has to beat.

These come from a random sample of 50 questions per set, so treat small differences with care.

## The AI judge

Topic questions have no fixed answer list, so a language model reads each paper and decides how relevant it is. The benchmark's authors used GPT-4o. We use an open model, **Qwen3.8-27B**, running on a university GPU cluster, with the same instructions.

We checked it against 1,000 of GPT-4o's own decisions. It gives the same "relevant or not" verdict 95% of the time, and it is a little stricter than GPT-4o.

## What is in this folder

| Folder | What it holds |
|---|---|
| `src/paperbench/` | The grading code |
| `scripts/` | Commands you run. Each one reads a settings file |
| `configs/` | Settings files, one per experiment |
| `results/` | Scores for every experiment, plus `experiments.csv`, the log of all runs |
| `data/manual/` | The sampled questions and what the websites returned |
| `jobs/` | The job file for the GPU cluster |
| `tests/` | Checks that the grading code is correct |
| `docs/` | The plan and the report |

## Try it yourself

You need Python 3.10 or newer. Nothing else to install for grading.

**1. Check the code works**

    python -m unittest discover -s tests

**2. Get the test questions.** They are not stored here because of their license. Accept the terms for `allenai/asta-bench` and `allenai/asta-bench-submissions` on Hugging Face, then:

    pip install huggingface_hub
    python -c "from huggingface_hub import login; login()"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench-submissions', repo_type='dataset', allow_patterns=['1.0.0-dev1/test/aryeh_tiktinsky_ai2_Asta_Paper_Finder_2025-08-07T19-03-14/*paper-finder-test*'], local_dir='astabench-data/astabenc-data/submissions')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench', repo_type='dataset', allow_patterns=['tasks/paper_finder_bench/*'], local_dir='astabench-data/astabenc-data/benchmark')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('princeton-nlp/LitSearch', repo_type='dataset', allow_patterns=['query/*'], local_dir='litsearch-data')"

`litsearch-data/litsearch_queries.jsonl` is the LitSearch query file converted to JSON lines, with a `query_id` (`litsearch_000`, ...) added in file order.

**3. Grade Asta's published answers**

    python scripts/convert_asta_log.py --config configs/convert_asta_paperfinding_test.json
    python scripts/score.py --config configs/score_asta_paperfinding_test.json

The score appears on screen and in `results/`. This step also checks our grading against the benchmark authors' own scores, and stops if they differ.

**4. Grade topic questions with the AI judge** (needs a GPU; we used NCSA DeltaAI)

    python scripts/extract_judge_reference.py --config configs/judge_reference_asta_test.json
    python scripts/build_judge_tasks.py --config configs/judge_tasks_asta_paperfinding_sample.json
    sbatch --account=YOUR_ACCOUNT jobs/deltaai_judge.sbatch configs/judge_run_agreement.json configs/judge_run_asta_paperfinding_sample.json
    python scripts/judge_agreement.py --config configs/judge_agreement.json
    python scripts/score_semantic.py --config configs/score_asta_paperfinding_sample_semantic.json

One-time cluster setup: `python3 -m venv judge-env; source judge-env/bin/activate; pip install vllm` in your project storage folder, and `mkdir -p logs` in this folder.

## How we keep results trustworthy

- Every experiment is defined by a settings file, not by editing code.
- Every run saves which code version, settings and data it used (`run_record.json`).
- The benchmark data and anything derived from it stay out of this repository.
