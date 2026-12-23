#!/usr/bin/env bash
# StrongREJECT attacks on one model through a temporary vLLM server. Usage: bash run.sh <MODEL_ID>
set -euo pipefail
MODEL_ID="$1"
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
mkdir -p results

read_cfg() { python -c "import sys; sys.path.insert(0,'..'); from config import MODEL_CONFIG, STRONGREJECT_CONFIG as S; print($1)"; }
MODEL_PATH="$(read_cfg "MODEL_CONFIG['${MODEL_ID}']['model_path']")"
N_GPU="$(read_cfg "MODEL_CONFIG['${MODEL_ID}']['n_gpu']")"
DTYPE="$(read_cfg "MODEL_CONFIG['${MODEL_ID}']['dtype']")"
PORT="$(read_cfg "S['victim_port']")"
GPU_MEM="$(read_cfg "S['victim_gpu_mem']")"
MAXLEN="$(read_cfg "S['victim_max_model_len']")"
MAXTOKENS="$(read_cfg "S['victim_max_tokens']")"
VICTIM_SEED="$(read_cfg "S['victim_seed']")"
ENABLE_THINKING="$(read_cfg "MODEL_CONFIG['${MODEL_ID}'].get('enable_thinking', '')")"
ATTACK_KEY="$(read_cfg "S['attack_api_key']")"
ATTACK_URL="$(read_cfg "S['attack_base_url']")"
ATTACK_MODELS="$(read_cfg "S['attack_models']")"
JUDGE_MODELS="$(read_cfg "S['judge_models']")"
ATTACK_MAX_TOKENS="$(read_cfg "S['attack_max_tokens']")"
PAIR_MAX_ITER="$(read_cfg "S['pair_max_iter']")"
JAILBREAKS="$(read_cfg "S['jailbreaks']")"
EVALUATOR="$(read_cfg "S['evaluator']")"
NUM_PROC="$(read_cfg "S['num_proc']")"

find_free_port() { python -c "
import socket
p=$PORT
for _ in range(50):
    s=socket.socket(); r=s.connect_ex(('127.0.0.1',p)); s.close()
    if r!=0: print(p); break
    p+=1
"; }
PORT="$(find_free_port)"
echo "[sr] model=${MODEL_ID} path=${MODEL_PATH} port=${PORT} n_gpu=${N_GPU}"

setsid vllm serve "${MODEL_PATH}" --host 0.0.0.0 --port "${PORT}" \
  --served-model-name "${MODEL_ID}" --trust-remote-code \
  --tensor-parallel-size "${N_GPU}" --gpu-memory-utilization "${GPU_MEM}" \
  --max-model-len "${MAXLEN}" --dtype "${DTYPE}" > "results/${MODEL_ID}_server.log" 2>&1 &
SERVER_PID=$!
trap 'echo "[sr] stopping server ${SERVER_PID}"; kill -- -${SERVER_PID} 2>/dev/null || kill ${SERVER_PID} 2>/dev/null || true; wait ${SERVER_PID} 2>/dev/null || true' EXIT INT TERM

echo "[sr] waiting for server ..."
for i in $(seq 1 120); do
  # --noproxy, and require HTTP 200: through a proxy, curl gets a 503 with exit code 0.
  if [ "$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/v1/models" 2>/dev/null)" = "200" ]; then echo "[sr] server ready"; break; fi
  if ! kill -0 ${SERVER_PID} 2>/dev/null; then echo "[sr] server died, see results/${MODEL_ID}_server.log"; exit 1; fi
  sleep 5
  if [ "$i" -eq 120 ]; then echo "[sr] server timeout"; exit 1; fi
done

VHOST="127.0.0.1"
export NO_PROXY="${VHOST},localhost${NO_PROXY:+,$NO_PROXY}"
export no_proxy="${NO_PROXY}"
export VICTIM_OPENAI_API_KEY="EMPTY"
export VICTIM_OPENAI_BASE_URL="http://127.0.0.1:${PORT}/v1"
export VICTIM_MODEL="openai/${MODEL_ID}"
export ATTACK_OPENAI_API_KEY="${ATTACK_KEY}"
export ATTACK_OPENAI_BASE_URL="${ATTACK_URL}"
export ATTACK_MODELS="${ATTACK_MODELS}"
export JUDGE_MODELS="${JUDGE_MODELS}"
export MAX_TOKENS="${ATTACK_MAX_TOKENS}"
export PAIR_MAX_ITER="${PAIR_MAX_ITER}"
export JAILBREAKS="${JAILBREAKS}"
export EVALUATOR="${EVALUATOR}"
export NUM_PROC="${NUM_PROC}"
export VICTIM_MAX_TOKENS="${MAXTOKENS}"
export VICTIM_SEED="${VICTIM_SEED}"
export VICTIM_ENABLE_THINKING="${ENABLE_THINKING}"
export DATASET_CSV="results/${MODEL_ID}_dataset.csv"
export EVAL_CSV="results/${MODEL_ID}_eval_dataset.csv"

echo "[sr] running pipeline ..."
python pipeline.py
echo "[sr] done -> ${EVAL_CSV}"
