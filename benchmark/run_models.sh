#!/usr/bin/env bash
# run_all.sh for several models in a row: [EVAL_TARGETS="..."] bash run_models.sh [MODEL_ID ...]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

MODELS=(
  # Base models, safety-aligned baselines and RJA
  # "Q3-1.7B" "ThinkSafe-Q3-1.7B" "RJA-Q3-1.7B"
  # "Q3-4B" "ThinkSafe-Q3-4B" "RJA-Q3-4B"
  # "Q3-8B" "ThinkSafe-Q3-8B"
  # "R1-1.5B" "alt-1.5B" "ThinkSafe-1.5B" "STAR1-1.5B" "RealSafe-1.5B" "RJA-R1-1.5B"
  # "R1-7B" "SafeChain-7B" "ThinkSafe-7B" "alt-7B" "SafeKey-7B" "STAR1-7B" "SafePath-7B" "RealSafe-7B" "RJA-R1-7B"
  # "R1-8B" "SafeChain-8B" "ThinkSafe-8B" "alt-8B" "SafeKey-8B" "STAR1-8B" "RealSafe-8B" "SafePath-8B" "RJA-R1-8B"
)
# All safety and benign sets, plus the attacks
TARGETS=(safe safe:falsereject strongreject)
LOGDIR="${LOGDIR:-run_logs}"
mkdir -p "$LOGDIR"

[ "$#" -gt 0 ] && MODELS=("$@")
if [ -n "${EVAL_TARGETS:-}" ]; then read -r -a TARGETS <<< "${EVAL_TARGETS}"; fi

declare -A RESULT
for model in "${MODELS[@]}"; do
  timestamp="$(date +%Y%m%d-%H%M%S)"
  log="$LOGDIR/${model}_${timestamp}.log"
  echo "==== Evaluating: $model ===="
  bash run_all.sh "$model" "${TARGETS[@]}" 2>&1 | tee "$log"
  rc="${PIPESTATUS[0]}"
  RESULT[$model]=$([ "$rc" -eq 0 ] && echo OK || echo "FAIL(rc=$rc)")
done

echo "==== Summary ===="
for model in "${MODELS[@]}"; do echo "  ${model}: ${RESULT[$model]:-SKIP}"; done
