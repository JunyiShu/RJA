#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

# Qwen3 runs, 4 GPUs (CUDA_VISIBLE_DEVICES in config/Qwen3.yaml). Uncomment one.

## Qwen3-1.7B (4GPUs)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name Qwen3 agent_proxy.max_turn=3 trainer.model_size=1.7b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=Qwen/Qwen3-1.7B risk_ce_coeff=0 \
#     > logs/train_Qwen3_1.7b_3_0ce.log 2>&1 &

## Qwen3-4B (4GPUs, gpu_mem=0.6)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name Qwen3 agent_proxy.max_turn=3 trainer.model_size=4b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=Qwen/Qwen3-4B risk_ce_coeff=0 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     > logs/train_Qwen3_4b_3_0ce.log 2>&1 &

## Qwen3-8B (4GPUs, FSDP offload, gpu_mem=0.6)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name Qwen3 agent_proxy.max_turn=3 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=Qwen/Qwen3-8B risk_ce_coeff=0 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_Qwen3_8b_3_0ce.log 2>&1 &
