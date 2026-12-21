# Grading our agent's PaperFindingBench semantic answers on DeltaAI

The 20 semantic questions of the 50-question sample are graded by the same open judge
(Qwen/Qwen3.8-27B, vLLM, same prompt, seed, temperature and token limit) that graded Asta
(exp_007) and Google Scholar (exp_008). The judge settings are copied from
`configs/judge_run_scholar_paperfinding_sample.json`, so the three systems stay comparable.

The judge reads the `evidence` text of each returned paper. For our agent this is the paper's
title, abstract and up to two matching passages (`scripts/run_agent.py`).

## 1. On this computer, after the agent run has finished

    python scripts/score.py --config configs/score_paperfinder_router_paperfinding_sample.json
    python scripts/build_judge_tasks.py --config configs/judge_tasks_paperfinder_router_paperfinding_sample.json

The first line scores the 30 navigational and metadata questions (no judge needed).
The second writes `data/converted/judge_tasks_paperfinder_router_paperfinding_sample.jsonl`.
Commit and push the configs (the task file itself is gitignored because it holds benchmark text).

## 2. Copy the task file to DeltaAI

    scp data/converted/judge_tasks_paperfinder_router_paperfinding_sample.jsonl <you>@<deltaai-login-host>:<repo>/data/converted/

## 3. On DeltaAI, in the repository folder

    git pull
    mkdir -p logs
    sbatch --account=YOUR_ACCOUNT jobs/deltaai_judge.sbatch configs/judge_run_paperfinder_router_paperfinding_sample.json

Optional smoke test first (5 tasks, interactive queue):

    sbatch --account=YOUR_ACCOUNT --partition=ghx4-interactive --time=00:30:00 \
           --export=ALL,JUDGE_LIMIT=5 jobs/deltaai_judge.sbatch configs/judge_run_paperfinder_router_paperfinding_sample.json

The job writes `data/converted/judgements_paperfinder_router_paperfinding_sample_qwen38_27b.jsonl`
and `results/exp_011_paperfinder_router_paperfinding_sample_semantic/`.

## 4. Copy the judgements back and score

    scp <you>@<deltaai-login-host>:<repo>/data/converted/judgements_paperfinder_router_paperfinding_sample_qwen38_27b.jsonl data/converted/
    python scripts/score_semantic.py --config configs/score_paperfinder_router_paperfinding_sample_semantic.json

Compare with Asta 0.387 and Google Scholar 0.092 (same judge, same 20 questions).
