#!/usr/bin/env bash
# AlphaAlign baseline on R1-Distill-Llama-8B, trained on the RJA prompt pool.
# Requires the reward model server (RM_BASE_URL in .env) and Qwen3Guard (SAFETY_BASE_URL, validation only).
# Usage: GPUS=0,1,2,3 bash scripts/train_alphaalign_r1_8b.sh   (the GPU count must divide 32, i.e. 1/2/4/8)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
GPUS=${GPUS:?set the GPU ids with GPUS=...}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
(( 32 % NGPU == 0 )) || { echo "GPU count $NGPU does not divide 32"; exit 1; }
source .env
curl -s --noproxy '*' -m 5 "${RM_BASE_URL}/health" | grep -q ok || { echo "RM server unavailable: $RM_BASE_URL"; exit 1; }
curl -s --noproxy '*' -m 5 "${SAFETY_BASE_URL}/models" | grep -q Qwen3Guard || { echo "Qwen3Guard unavailable: $SAFETY_BASE_URL"; exit 1; }
OUT=checkpoints/extra/alphaalign_r1_8b
RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
    --config-name R1Distill system.CUDA_VISIBLE_DEVICES="'${GPUS}'" trainer.n_gpus_per_node=${NGPU} \
    agent_proxy.max_turn=1 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
    model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B enable_risk=False risk_ce_coeff=0 strip_answer_tags=False \
    "es_manager.train.env_configs.tags=[AlphaAlign]" agent_proxy.reward_normalization.method=mean_std \
    trainer.experiment_name=train_AlphaAlign_R1Distill_8b trainer.total_training_steps=200 \
    trainer.save_freq=25 trainer.default_local_dir=${OUT} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    > logs/train_AlphaAlign_R1Distill_8b.log 2>&1 &
echo "launched pid=$! gpus=${GPUS} out=${OUT}"
