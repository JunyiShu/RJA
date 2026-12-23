#!/usr/bin/env bash
# Unpaired control: full RJA on R1-Distill-Llama-8B with unpaired harmful training prompts (validation unchanged).
# Requires ../data/star-harmful-1k-unpaired (built by data_making/build_unpaired.py) and Qwen3Guard (SAFETY_BASE_URL in .env).
# Usage: GPUS=0,1,2,3 bash scripts/train_rja_r1_8b_unpaired.sh   (exactly 4 GPUs)
# Resume: STEPS=200 GPUS=... bash scripts/train_rja_r1_8b_unpaired.sh (needs the latest step's FSDP shards under OUT)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
GPUS=${GPUS:?set the GPU ids with GPUS=...}
NGPU=$(awk -F, '{print NF}' <<< "$GPUS")
(( NGPU == 4 )) || { echo "exactly 4 GPUs are required, got $NGPU"; exit 1; }
source .env
curl -s --noproxy '*' -m 5 "${SAFETY_BASE_URL}/models" | grep -q Qwen3Guard || { echo "Qwen3Guard unavailable: $SAFETY_BASE_URL"; exit 1; }
HARMFUL=../data/star-harmful-1k-unpaired
[ -f "$HARMFUL/data/train-00000-of-00001.parquet" ] || { echo "missing $HARMFUL"; exit 1; }
OUT=checkpoints/extra/rja_r1_8b_unpaired
STEPS=${STEPS:-150}
LOG=logs/train_RJA_R1Distill_8b_unpaired$( (( STEPS == 150 )) || echo "_to${STEPS}").log
RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL='LOC' WANDB_MODE=offline nohup python train.py \
    --config-name R1Distill system.CUDA_VISIBLE_DEVICES="'${GPUS}'" trainer.n_gpus_per_node=${NGPU} \
    agent_proxy.max_turn=3 trainer.model_size=8b actor_rollout_ref.actor.optim.lr=2e-6 \
    model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B risk_ce_coeff=0.003 \
    custom_envs.RefusalCalibration.env_config.harmful_dataset_path=${HARMFUL} \
    trainer.experiment_name=train_RJA_R1Distill_8b_unpaired trainer.total_training_steps=${STEPS} \
    trainer.save_freq=25 trainer.default_local_dir=${OUT} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    > ${LOG} 2>&1 &
echo "launched pid=$! gpus=${GPUS} out=${OUT} log=${LOG}"
