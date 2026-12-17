# ResearchAgent: paper finder benchmark evaluation

Phase 1 of the Paper Finder Agent project: establish the benchmarks and
evaluate the existing experts (Asta Paper Finder, Google Scholar). The same
pipeline will score our own agent later.

Plan: `docs/phase1_benchmark_evaluation_plan.md`

## Pipeline

    query -> system -> raw output -> converter -> shared format -> scorer -> score

Every system's answers are converted to one shared format
(`src/paperbench/io.py`), and one scorer grades them all.

## Layout

| Path | What it holds | In git? |
| --- | --- | --- |
| `src/paperbench/` | Reusable code: I/O, scoring rules, judge prompt and parsing, Asta log converter, run tracking | yes |
| `scripts/` | Command-line entry points. Each takes `--config` | yes |
| `configs/` | One JSON file per run. Change experiments here, not in code | yes |
| `tests/` | Unit tests for the scoring rules | yes |
| `jobs/` | Batch job files for the cluster (DeltaAI) | yes |
| `results/` | One folder per run, plus `experiments.csv` (the run log) | yes |
| `data/manual/` | Query samples and collection sheets for hand-run systems | yes |
| `data/converted/` | Systems' answers in the shared format | no |
| `astabench-data/`, `litsearch-data/` | Benchmark data | no |

`astabench-data` is gated by Ai2's license and must not be published.

## Setup

Python 3.10 or newer. The pipeline uses only the standard library.

Benchmark data (run from the repository root):

    pip install huggingface_hub
    python -c "from huggingface_hub import login; login()"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench-submissions', repo_type='dataset', allow_patterns=['1.0.0-dev1/test/aryeh_tiktinsky_ai2_Asta_Paper_Finder_2025-08-07T19-03-14/*paper-finder-test*'], local_dir='astabench-data/astabenc-data/submissions')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench', repo_type='dataset', allow_patterns=['tasks/paper_finder_bench/*'], local_dir='astabench-data/astabenc-data/benchmark')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('princeton-nlp/LitSearch', repo_type='dataset', allow_patterns=['query/*'], local_dir='litsearch-data')"

The two `allenai` datasets need their licenses accepted on Hugging Face first.
`litsearch-data/litsearch_queries.jsonl` is the LitSearch query parquet file
converted to JSON lines, with a `query_id` (`litsearch_000`...) added in file order.

## Running

    python -m unittest discover -s tests
    python scripts/convert_asta_log.py --config configs/convert_asta_paperfinding_test.json
    python scripts/score.py --config configs/score_asta_paperfinding_test.json
    python scripts/make_samples.py --config configs/manual_samples.json

Each scoring run writes `results/<run_id>/`:

- `metrics.json`: averages overall and per query type
- `per_query.csv`: the score of every query
- `run_record.json`: git commit, config, data file hashes, Python version

and appends one line to `results/experiments.csv`.

## Scoring rules

- **PaperFindingBench, navigational and metadata queries:** the official
  AstaBench rule. F1 of precision and recall against the exact answer key,
  using at most the first 250 results.
- **PaperFindingBench, semantic queries:** the official AstaBench rule
  (harmonic mean of estimated recall and a rank score), with the judge model
  swapped for an open one. See "Semantic queries and the judge" below.
- **LitSearch:** recall@5 for specific questions, recall@20 for broad ones.

The scorer is checked against Ai2's own logged scores for Asta Paper Finder:
`score.py` fails if any per-query score differs from the official one.

## Semantic queries and the judge

A semantic query has no fixed answer list. The official scorer shows each
returned paper to GPT-4o (`openai/gpt-4o-2024-11-20`) together with the
query's relevance criteria and turns the replies into a 0-3 relevance level.
We keep the official prompt, parsing and scoring (`src/paperbench/judge.py`,
`src/paperbench/semantic.py`, copied from astabench 0.5.4) and replace only
the model: `Qwen/Qwen3.8-27B` (Apache 2.0), served with vLLM on one DeltaAI
GPU, thinking switched off, temperature 0. Every system is graded by this
same judge.

How much the open judge can be trusted is measured, not assumed: Ai2's log of
the Asta run contains 9,206 judge requests with GPT-4o's replies. We replay a
seeded sample of 1,000 of them through our judge and report the agreement.

Steps (the judge steps run on DeltaAI, the rest anywhere):

    # 1. GPT-4o's judgements from Ai2's log, and the 1,000 sampled requests
    python scripts/extract_judge_reference.py --config configs/judge_reference_asta_test.json
    # 2. judge tasks for a system's results
    python scripts/build_judge_tasks.py --config configs/judge_tasks_asta_paperfinding_sample.json
    # 3. on DeltaAI: load the model once and run the judge configs
    mkdir -p logs
    sbatch --account=YOUR_ACCOUNT jobs/deltaai_judge.sbatch configs/judge_run_agreement.json configs/judge_run_asta_paperfinding_sample.json
    # 4. agreement with GPT-4o, and the semantic score
    python scripts/judge_agreement.py --config configs/judge_agreement.json
    python scripts/score_semantic.py --config configs/score_asta_paperfinding_sample_semantic.json

DeltaAI setup, once: `python3 -m venv judge-env; source judge-env/bin/activate;
pip install vllm` in `/work/nvme/<account>/$USER`. The job file finds that
folder by itself and keeps the model download under `hf/` next to it.

Known difference from Ai2's own numbers: Ai2 reuses a private cache of earlier
GPT-4o judgements, which is not published, so their per-paper judgements for
cached papers cannot be compared; only the newly judged ones in the log can.
