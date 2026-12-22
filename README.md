# PaperFinder-Benchmark

Code, configs and results for the report **"Finding Papers Like an Expert: Studying Asta Find Papers,
Building a Paper Finder Agent, and Teaching It When to Stop"** ([`report/main_v4.pdf`](report/main_v4.pdf)).

- **Part 1:** a 100-question evaluation set (50 LitSearch + 50 PaperFindingBench) and one scoring
  pipeline, used to measure Asta Find Papers and Google Scholar.
- **Part 2:** our own paper-finding agent on one open model (Qwen3.8-27B), tuned on 30 separate
  practice questions and tested once on the same 100 questions.
- **Part 3:** the agent estimates how complete its search is (capture-recapture) and keeps searching
  until about 80% of the relevant papers are estimated to be found.

## Results

Same questions and same scoring for every system (higher is better).

| Questions (metric) | n | Our agent | Asta Find Papers | Google Scholar |
|---|---|---|---|---|
| LitSearch, specific (Recall@5) | 37 | **0.892** | 0.757 | 0.459 |
| LitSearch, broad (Recall@20) | 13 | 0.615 | **0.692** | 0.154 |
| LitSearch, overall | 50 | **0.820** | 0.740 | 0.380 |
| PaperFindingBench, navigational (F1) | 15 | **0.911** | 0.434 | 0.159 |
| PaperFindingBench, metadata (F1) | 15 | 0.083 | **0.580** | 0.032 |
| PaperFindingBench, semantic (LLM-judged) | 20 | 0.331 | **0.387** | 0.092 |

Part 3, on the 20 broad LitSearch questions: stopping at 80% estimated coverage scores 0.700 against
0.650 for the fixed two rounds, and finds 46% more relevant papers. Every run is one line in
[`results/experiments.csv`](results/experiments.csv), with its config file and code version.

## How to run

Python 3.10 or newer, no extra packages.

### Run the web page

1. Open a terminal in the project folder (after cloning: `cd PaperFinder-Benchmark`).
2. Set the LLM settings (needed every time you open a new terminal). Use the lines for your terminal:

   | Windows Command Prompt | Windows PowerShell | Mac / Linux |
   |---|---|---|
   | `set LLM_BASE_URL=https://router.huggingface.co/v1` | `$env:LLM_BASE_URL="https://router.huggingface.co/v1"` | `export LLM_BASE_URL=https://router.huggingface.co/v1` |
   | `set LLM_MODEL=Qwen/Qwen3.8-27B` | `$env:LLM_MODEL="Qwen/Qwen3.8-27B"` | `export LLM_MODEL=Qwen/Qwen3.8-27B` |
   | `set LLM_EXTRA_BODY={"reasoning":{"enabled":false}}` | `$env:LLM_EXTRA_BODY='{"reasoning":{"enabled":false}}'` | `export LLM_EXTRA_BODY='{"reasoning":{"enabled":false}}'` |
   | `set HF_TOKEN=<your token>` | `$env:HF_TOKEN="<your token>"` | `export HF_TOKEN=<your token>` |
   | `set ASTA_API_KEY=<your key>` | `$env:ASTA_API_KEY="<your key>"` | `export ASTA_API_KEY=<your key>` |

   The first three are required. `HF_TOKEN` (or `LLM_API_KEY` for another provider) is needed only for
   new questions. `ASTA_API_KEY` is optional (higher rate limits). Never put keys in files.
3. Optional check of the LLM settings (needs `HF_TOKEN`, costs a fraction of a cent): `python scripts/check_llm.py`
4. Start the page: `python scripts/serve.py`, then open **http://127.0.0.1:8000** in a browser
   (only this computer can reach it).
5. Stop it with `Ctrl+C` in the terminal.

A new question takes about 5 minutes and a few cents, mostly waiting for the search service.
A question asked before returns in about a second from the cache in `.cache/`, but only if its text
and the three LLM settings are exactly the same as in the earlier run.

### Other commands

```
python scripts/run_agent.py --query "papers on ..."           # one question on the command line
python scripts/run_agent.py --config configs/agent_litsearch_sample.json             # a benchmark sample
python scripts/score.py --config configs/score_paperfinder_router_litsearch_sample.json
python scripts/run_agent.py --config configs/part3_agent_coverage.json                # Part 3
```

**Benchmark data** (needed only to run or score the benchmarks; not stored here because of its
license). Accept the terms for `allenai/asta-bench` and `allenai/asta-bench-submissions` on Hugging
Face, then:

    pip install huggingface_hub
    python -c "from huggingface_hub import login; login()"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench', repo_type='dataset', allow_patterns=['tasks/paper_finder_bench/*'], local_dir='astabench-data/astabenc-data/benchmark')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('allenai/asta-bench-submissions', repo_type='dataset', allow_patterns=['1.0.0-dev1/test/aryeh_tiktinsky_ai2_Asta_Paper_Finder_2025-08-07T19-03-14/*paper-finder-test*'], local_dir='astabench-data/astabenc-data/submissions')"
    python -c "from huggingface_hub import snapshot_download; snapshot_download('princeton-nlp/LitSearch', repo_type='dataset', allow_patterns=['query/*'], local_dir='litsearch-data')"

`litsearch-data/litsearch_queries.jsonl` is the LitSearch query file as JSON lines, with a `query_id`
(`litsearch_000`, ...) added in file order. To score Ai2's published Find Papers run (Part 1; this
also checks our scorer against Ai2's own scores):

    python scripts/convert_asta_log.py --config configs/convert_asta_paperfinding_test.json
    python scripts/score.py --config configs/score_asta_paperfinding_test.json

Semantic PaperFindingBench questions are graded by an LLM judge on a GPU: see
[`docs/deltaai_grading_steps.md`](docs/deltaai_grading_steps.md).

Tests: `python -m unittest discover -s tests`

## Repository

| Folder | Contents |
|---|---|
| `src/paperfinder/` | The agent: clients (Asta tools, LLM, cache), tools, router |
| `src/paperbench/` | Scoring and the LLM judge |
| `scripts/` | Commands: `run_agent.py`, `serve.py`, `score.py`, `check_llm.py`, judge and data scripts |
| `configs/` | One settings file per experiment |
| `results/` | Scores of every run and `experiments.csv` |
| `data/manual/` | The sampled question lists and Google Scholar / Asta captures |
| `jobs/` | GPU cluster job for the judge |
| `docs/` | Notes behind the report |
| `report/` | The report (LaTeX and PDF) |

More detail: [`docs/agent_evaluation_log.md`](docs/agent_evaluation_log.md) (tuning and results),
[`docs/part3_coverage.md`](docs/part3_coverage.md) (Part 3), [`docs/demo_script.md`](docs/demo_script.md)
(video demo), [`docs/phase1_report.md`](docs/phase1_report.md) (Part 1).

## Limitations

Small samples (13 to 37 questions per class), so the LitSearch lead over Find Papers is not
significant (p = 0.42). One open model is both agent and semantic judge, and our judge is stricter
than the official GPT-4o, so semantic scores compare our three systems only. The agent has no exact
metadata filters, and the Part 3 estimate runs about 15 points too high.

## Attribution

This work uses the **Asta Scientific Corpus tools** from the Allen Institute for AI (Ai2), under a
non-commercial research key, and the Semantic Scholar data behind them. Find Papers results,
PaperFindingBench and its scoring come from AstaBench; LitSearch questions come from
`princeton-nlp/LitSearch`. Please cite:

> Jonathan Bragg, Mike D'Arcy, Nishant Balepur, Dan Bareket, Bhavana Dalvi, Sergey Feldman, Dany
> Haddad, Jena D. Hwang, et al. AstaBench: Rigorous Benchmarking of AI Agents with a Scientific
> Research Suite. In *International Conference on Learning Representations (ICLR)*, 2026.
> arXiv:2510.21652.
