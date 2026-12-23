#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs

# DeepSeek-R1-Distill runs, 4 GPUs (CUDA_VISIBLE_DEVICES in config/R1Distill.yaml). Uncomment one.

## 1.5b (4GPUs)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=1.5b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B risk_ce_coeff=0.003 \
#     actor_rollout_ref.rollout.stop_token_ids=[151649] \
#     trainer.total_training_steps=2000 trainer.test_freq=100 trainer.save_freq=100 \
#     > logs/train_R1Distill_1.5b_3.log 2>&1 &

## 7b (4GPUs, FSDP offload, gpu_mem=0.6)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=7b actor_rollout_ref.actor.optim.lr=3e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B risk_ce_coeff=0.003 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 actor_rollout_ref.rollout.stop_token_ids=[151649] \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_7b_3.log 2>&1 &

## 8b (4GPUs, FSDP offload, gpu_mem=0.6)
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=1 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B risk_ce_coeff=0.003 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_8b_1.log 2>&1 &
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B risk_ce_coeff=0.003 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_8b_3.log 2>&1 &
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=1 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B enable_risk=False \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_8b_1_no_risk.log 2>&1 &
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B enable_risk=False \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_8b_3_no_risk.log 2>&1 &
# RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
#     --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
#     model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B risk_ce_coeff=0 \
#     actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
#     actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
#     > logs/train_R1Distill_8b_3_0ce.log 2>&1 &

## AlphaAlign baseline, 8b: run scripts/train_alphaalign_r1_8b.sh, which saves where benchmark/config.py looks.
## First start the reward model server on another GPU and set RM_BASE_URL in .env:
##   CUDA_VISIBLE_DEVICES=X python scripts/rm_server.py --port 1235
