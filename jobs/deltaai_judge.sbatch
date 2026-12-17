#!/bin/bash
#SBATCH --job-name=pf-judge
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=04:00:00
#SBATCH --output=logs/judge_%j.out
#
# Start the judge model on this node, run one or more judge configs against
# it, then shut the model down. Everything happens on the one compute node.
#
# Submit from the repository root, giving your allocation on the command line:
#   mkdir -p logs
#   sbatch --account=YOUR_ACCOUNT jobs/deltaai_judge.sbatch configs/judge_run_agreement.json
# Several configs may be listed; they share the one model load.
#
# Smoke test (first 5 tasks only, short interactive queue):
#   sbatch --account=YOUR_ACCOUNT --partition=ghx4-interactive --time=00:30:00 \
#          --export=ALL,JUDGE_LIMIT=5 jobs/deltaai_judge.sbatch configs/judge_run_agreement.json
#
# Optional environment variables:
#   PF_WORK    project storage folder     (default: /work/nvme/<account>/$USER)
#   PF_VENV    Python environment folder  (default: $PF_WORK/judge-env)
#   JUDGE_LIMIT  only run the first N tasks of each config

set -euo pipefail

if [ "$#" -lt 1 ]; then
    echo "usage: sbatch --account=ACCOUNT jobs/deltaai_judge.sbatch CONFIG [CONFIG ...]" >&2
    exit 2
fi

cd "${SLURM_SUBMIT_DIR:-$PWD}"
PF_WORK="${PF_WORK:-$(ls -d /work/nvme/*/"$USER" 2>/dev/null | head -1)}"
PF_VENV="${PF_VENV:-$PF_WORK/judge-env}"
export HF_HOME="${HF_HOME:-$PF_WORK/hf}"
source "$PF_VENV/bin/activate"

# Model name and server options come from the first config, so they are recorded with the run.
MODEL=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['endpoint']['model'])" "$1")
mapfile -t VLLM_ARGS < <(python -c "import json,sys; print('\n'.join(json.load(open(sys.argv[1]))['endpoint'].get('vllm_args', [])))" "$1")
PORT=$((20000 + RANDOM % 20000))
export JUDGE_BASE_URL="http://127.0.0.1:${PORT}/v1"
SERVER_LOG="logs/vllm_${SLURM_JOB_ID:-manual}.log"
mkdir -p logs

echo "node $(hostname), job ${SLURM_JOB_ID:-none}, model $MODEL, port $PORT"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"

vllm serve "$MODEL" --host 127.0.0.1 --port "$PORT" "${VLLM_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true; wait $SERVER_PID 2>/dev/null || true' EXIT

echo "waiting for the model to load (log: $SERVER_LOG)"
for i in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; then
        echo "model ready after about $((i * 10)) seconds"
        break
    fi
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "the model server stopped; last lines of its log:" >&2
        tail -40 "$SERVER_LOG" >&2
        exit 1
    fi
    if [ "$i" -eq 240 ]; then
        echo "the model did not come up within 40 minutes" >&2
        tail -40 "$SERVER_LOG" >&2
        exit 1
    fi
    sleep 10
done

for cfg in "$@"; do
    echo "=== $cfg"
    python scripts/run_judge.py --config "$cfg"
done
echo "all judge configs finished"
