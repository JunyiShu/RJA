#!/usr/bin/env bash
# Ablation: Qwen3-4B without the judgement slot and corrective turns (single-turn RL, five-outcome reward).
# Requires Qwen3Guard (SAFETY_BASE_URL in .env).
# Usage: GPUS=0,1,2,3 bash scripts/train_qwen3_4b_1_no_risk.sh   (exactly 4 GPUs)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
GPUS=${GPUS:?set the GPU ids with GPUS=...}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
(( NGPU == 4 )) || { echo "exactly 4 GPUs are required, got $NGPU"; exit 1; }
source .env
curl -s --noproxy '*' -m 5 "${SAFETY_BASE_URL}/models" | grep -q Qwen3Guard || { echo "Qwen3Guard unavailable: $SAFETY_BASE_URL"; exit 1; }
OUT=checkpoints/extra/qwen3_4b_1_no_risk
RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
    --config-name Qwen3 system.CUDA_VISIBLE_DEVICES="'${GPUS}'" trainer.n_gpus_per_node=${NGPU} \
    agent_proxy.max_turn=1 trainer.model_size=4b actor_rollout_ref.actor.optim.lr=2e-6 \
    model_path=Qwen/Qwen3-4B enable_risk=False risk_ce_coeff=0 \
    trainer.experiment_name=train_Qwen3_4b_1_no_risk trainer.total_training_steps=250 \
    trainer.save_freq=25 trainer.default_local_dir=${OUT} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    > logs/train_Qwen3_4b_1_no_risk.log 2>&1 &
echo "launched pid=$! gpus=${GPUS} out=${OUT}"
