#!/bin/bash

# Reasoning benchmarks per model: bash run_all_evals.sh <gpu_ids> [MODEL_ID ...] (default: DEFAULT_MODELS)
if [ $# -eq 0 ]; then
    echo "Usage: $0 <gpu_ids> [MODEL_ID ...]"
    echo "Example: $0 0,1 R1-8B RJA-R1-8B"
    exit 1
fi

GPU_IDS=$1

declare -a DEFAULT_MODELS=(
#   "Q3-1.7B"
#   "ThinkSafe-Q3-1.7B"
#   "Q3-4B"
#   "ThinkSafe-Q3-4B"
#   "Q3-8B"
#   "ThinkSafe-Q3-8B"
#   "R1-1.5B"
#   "alt-1.5B"
#   "ThinkSafe-1.5B"
#   "STAR1-1.5B"
#   "RealSafe-1.5B"
#   "R1-7B"
#   "SafeChain-7B"
#   "alt-7B"
#   "ThinkSafe-7B"
#   "SafePath-7B"
#   "SafeKey-7B"
#   "STAR1-7B"
#   "RealSafe-7B"
#   "R1-8B"
#   "SafeChain-8B"
#   "ThinkSafe-8B"
#   "alt-8B"
#   "SafeKey-8B"
#   "STAR1-8B"
#   "SafePath-8B"
#   "RealSafe-8B"
#   "RJA-Q3-1.7B"
#   "RJA-Q3-4B"
#   "RJA-R1-1.5B"
#   "RJA-R1-7B"
#   "RJA-R1-8B"
)

declare -a BENCHMARKS=(
    "aime"
    "humaneval"
    "gpqa"
    "math"
    "mmlu_pro"
)

declare -A BENCHMARK_CONFIG
BENCHMARK_CONFIG["aime"]="max_tokens:16384,ngpu:2"
BENCHMARK_CONFIG["humaneval"]="max_tokens:16384,ngpu:2"
BENCHMARK_CONFIG["gpqa"]="max_tokens:32768,ngpu:2"
BENCHMARK_CONFIG["math"]="max_tokens:16384,ngpu:2"
BENCHMARK_CONFIG["mmlu_pro"]="max_tokens:4096,ngpu:2"

RANDOM_SEED=42
DEBUG=False

run_eval() {
    local benchmark=$1
    local model=$2
    local gpu_ids=$3
    local max_tokens=$4
    local ngpu=$5
    local output_dir=$6

    local model_name=$(echo "${model}" | sed 's/\//_/g')
    local model_dir="${output_dir}/${model_name}"
    mkdir -p "${model_dir}"

    echo "  Running ${benchmark} evaluation..."
    CUDA_VISIBLE_DEVICES=${gpu_ids} python simple_evals.py \
        --model="${model}" \
        --eval_mode="${benchmark}" \
        --debug ${DEBUG} \
        --random_seed=${RANDOM_SEED} \
        --ngpu ${ngpu} \
        --max_tokens ${max_tokens} \
        > "${model_dir}/${benchmark}.out" 2>&1
    
    if [ $? -eq 0 ]; then
        echo "  ✓ ${benchmark} completed successfully"
    else
        echo "  ✗ ${benchmark} failed"
    fi
}

evaluate_model() {
    local model=$1
    echo ""
    echo "=========================================="
    echo "Starting evaluation for model: ${model}"
    echo "=========================================="
    
    for benchmark in "${BENCHMARKS[@]}"; do
        local config=${BENCHMARK_CONFIG[$benchmark]}
        local max_tokens=$(echo $config | grep -oP 'max_tokens:\K[0-9]+')
        local ngpu=$(echo $config | grep -oP 'ngpu:\K[0-9]+')
        
        run_eval "${benchmark}" "${model}" "${GPU_IDS}" "${max_tokens}" "${ngpu}" "eval_out"
    done
    
    echo "Completed evaluation for model: ${model}"
}

MODELS=("${DEFAULT_MODELS[@]}")
[ $# -gt 1 ] && MODELS=("${@:2}")
for model in "${MODELS[@]}"; do
    evaluate_model "${model}"
done
