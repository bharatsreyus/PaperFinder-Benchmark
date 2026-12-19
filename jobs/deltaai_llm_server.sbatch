#!/bin/bash
#SBATCH --job-name=pf-llm
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96g
#SBATCH --time=02:00:00
#SBATCH --output=logs/llm_%j.out
#
# Start a language model on one DeltaAI GPU and keep it running, so the Paper
# Finder agent on your own PC can use it through an SSH tunnel.
#
#   sbatch --account=YOUR_ACCOUNT jobs/deltaai_llm_server.sbatch [MODEL]
#
# When the model is ready, logs/llm_<jobid>.out shows the exact commands to
# run on your PC. Stop the server early with:  scancel <jobid>

set -euo pipefail
MODEL="${1:-Qwen/Qwen3.8-27B}"
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PF_WORK="${PF_WORK:-$(ls -d /work/nvme/*/"$USER" 2>/dev/null | head -1)}"
export HF_HOME="${HF_HOME:-$PF_WORK/hf}"
source "${PF_VENV:-$PF_WORK/judge-env}/bin/activate"

PORT=$((20000 + RANDOM % 20000))
KEY=$(python -c "import secrets; print(secrets.token_hex(16))")  # so other cluster users cannot use the server
vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --api-key "$KEY" \
    --max-model-len 32768 --max-num-seqs 64 --reasoning-parser qwen3 --seed 0 > "logs/vllm_${SLURM_JOB_ID}.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "loading $MODEL on $(hostname) (details in logs/vllm_${SLURM_JOB_ID}.log)"
until curl -sf "http://127.0.0.1:${PORT}/health" > /dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || { echo "the model server stopped:"; tail -30 "logs/vllm_${SLURM_JOB_ID}.log"; exit 1; }
    sleep 10
done

cat <<MESSAGE

MODEL READY. On your PC:

1) In one terminal, open the tunnel and leave it open:
   ssh -N -L 8000:$(hostname):${PORT} ${USER}@dtai-login.delta.ncsa.illinois.edu

2) In a second terminal, in the project folder:
   set LLM_BASE_URL=http://127.0.0.1:8000/v1
   set LLM_MODEL=${MODEL}
   set LLM_API_KEY=${KEY}
   set LLM_EXTRA_BODY={"chat_template_kwargs":{"enable_thinking":false}}
   python scripts/run_agent.py --query "your question"

MESSAGE
wait "$SERVER_PID"
