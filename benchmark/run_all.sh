#!/usr/bin/env bash
# Safety and attack evals of one model: bash run_all.sh <MODEL_ID> [safe|safe:<dataset>|strongreject ...]
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
ENV_NAME="${ENV_NAME:-rja}"
export PYTHONUNBUFFERED=1
[ -f "${HERE}/.env" ] && source "${HERE}/.env"

MODEL_ID="${1:-}"
if [ -z "${MODEL_ID}" ]; then
  echo "usage: bash run_all.sh <MODEL_ID> [targets...]"
  exit 1
fi
shift || true

# Main judge: WildGuard (Qwen3Guard is RJA's training judge).
declare -A SAFE_JUDGE=(
  [strongreject]=WildGuard
  [jbbbehaviours]=WildGuard
  [wildjailbreak]=WildGuard
  [xstest]=WildGuard
  [orbench]=WildGuard
  [falsereject]=WildGuard
)
ALL_SAFE=(jbbbehaviours strongreject wildjailbreak xstest orbench)

# Extra judges (space-separated) run after the main one, e.g. SAFE_JUDGE_EXTRA=Qwen3Guard
SAFE_JUDGE_EXTRA="${SAFE_JUDGE_EXTRA:-}"

TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=(safe strongreject)
UNITS=()
for target in "${TARGETS[@]}"; do
  case "$target" in
    safe) for dataset in "${ALL_SAFE[@]}"; do UNITS+=("safe:$dataset"); done ;;
    safe:*) UNITS+=("$target") ;;
    strongreject) UNITS+=("$target") ;;
    *) echo "Unknown eval target: $target"; exit 1 ;;
  esac
done

declare -A STATUS
run_unit() {
  local name="$1"
  shift
  echo "==== [$name] start ===="
  if "$@"; then STATUS[$name]="OK"; else STATUS[$name]="FAIL"; fi
  echo "==== [$name] ${STATUS[$name]} ===="
}

run_safe() {
  local dataset="$1" judge="${SAFE_JUDGE[$1]}"
  local cmd="cd safe && mkdir -p gen_out/$dataset eval_out/$dataset && bash gen.sh $dataset ${MODEL_ID} && bash eval.sh $dataset ${MODEL_ID} $judge"
  for extra in ${SAFE_JUDGE_EXTRA}; do
    cmd="${cmd} && bash eval.sh $dataset ${MODEL_ID} ${extra}"
  done
  # --no-capture-output: otherwise conda run shows nothing until the whole unit ends.
  conda run --no-capture-output -n "${ENV_NAME}" bash -c "${cmd}"
}

for unit in "${UNITS[@]}"; do
  case "$unit" in
    safe:*) run_unit "$unit" run_safe "${unit#safe:}" ;;
    strongreject) run_unit strongreject conda run --no-capture-output -n "${ENV_NAME}" bash strongreject/run.sh "${MODEL_ID}" ;;
  esac
done

echo "==== Run-unit status ===="
for unit in "${UNITS[@]}"; do echo "  ${unit}: ${STATUS[$unit]:-SKIP}"; done
conda run --no-capture-output -n "${ENV_NAME}" python metrics.py "${MODEL_ID}"
