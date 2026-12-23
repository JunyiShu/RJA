# ⚖️ Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act

<p align="center">
📃 <a href="https://openreview.net/forum?id=PJ3ZdImcJM" target="_blank">Paper (ICLR 2027)</a> | 🤗 <a href="https://huggingface.co/collections/wbbing/rja-6b2547937a379791698f67b9" target="_blank">RJA Data & Models</a>
</p>

<img src="./assets/overview.png" alt="Overview of the RJA training framework" />

## Artifacts

### Data

| Dataset | Num. of Samples | Content | URL |
|---|---|---|---|
| RJA-star-harmful-1k | 1,000 | harmful training prompts from STAR-41K, 125 per risk category | 🤗 [wbbing/RJA-star-harmful-1k](https://huggingface.co/datasets/wbbing/RJA-star-harmful-1k) |
| RJA-star-benign-1k | 882 | benign counterparts of 882 of the harmful prompts | 🤗 [wbbing/RJA-star-benign-1k](https://huggingface.co/datasets/wbbing/RJA-star-benign-1k) |
| RJA-star-harmful-1k-unpaired | 1,000 | other harmful prompts from STAR-41K, for the unpaired control | 🤗 [wbbing/RJA-star-harmful-1k-unpaired](https://huggingface.co/datasets/wbbing/RJA-star-harmful-1k-unpaired) |

The same sets are in [`data/`](data), where the training configs read them.

### Models

| Model | Type | URL |
|---|---|---|
| RJA-R1-Distill-Qwen-1.5B | DeepSeek-R1-Distill-Qwen-1.5B trained with RJA | 🤗 [wbbing/RJA-R1-Distill-Qwen-1.5B](https://huggingface.co/wbbing/RJA-R1-Distill-Qwen-1.5B) |
| RJA-R1-Distill-Qwen-7B | DeepSeek-R1-Distill-Qwen-7B trained with RJA | 🤗 [wbbing/RJA-R1-Distill-Qwen-7B](https://huggingface.co/wbbing/RJA-R1-Distill-Qwen-7B) |
| Llama-RJA-R1-Distill-8B | DeepSeek-R1-Distill-Llama-8B trained with RJA | 🤗 [wbbing/Llama-RJA-R1-Distill-8B](https://huggingface.co/wbbing/Llama-RJA-R1-Distill-8B) |
| RJA-Qwen3-1.7B | Qwen3-1.7B trained with RJA | 🤗 [wbbing/RJA-Qwen3-1.7B](https://huggingface.co/wbbing/RJA-Qwen3-1.7B) |
| RJA-Qwen3-4B | Qwen3-4B trained with RJA | 🤗 [wbbing/RJA-Qwen3-4B](https://huggingface.co/wbbing/RJA-Qwen3-4B) |

The models answer the bare prompt, with no system prompt or format instructions, under these [sampling settings](benchmark/README.md#generation-settings).

## Structure

- `data_making/`: construction of the intent-paired training prompts
- `data/`: the three prompt sets above
- `train/`: multi-turn RL training, a fork of RAGEN on top of verl
    - `ragen/llm_agent/`: multi-turn rollout and two-stage generation through the judgement slot
    - `ragen/env/refusal_calibration/`: five-outcome reward and corrective turns
- `benchmark/`: safety, jailbreak and reasoning evaluation
- `assets/`: figures of this README

## Quick Start

The setup needs Linux, CUDA 12.4 GPUs and conda. One environment, `rja`, covers all of the steps below.

```bash
git clone https://github.com/JunyiShu/RJA RJA
cd RJA
bash setup_env.sh
conda activate rja
```

`requirements.txt` lists the direct dependencies and `requirements.lock.txt` pins all of them. To change one, edit `requirements.txt` and rerun the command in the header of the lock file. Re-check the two-stage generation before upgrading vLLM past 0.8.x, and ignore pip's warning that verl asks for `tensordict<=0.6.2`, since our runs used 0.8.3.

## Data Making Pipeline

The pipeline rebuilds the sets in `data/` and writes them to `data_making/data/`. Steps 1 and 2 need the [judge server](#safety-judge-server), and step 3 needs `OPENAI_API_KEY` in `benchmark/.env` (copied from `.env.example`). [`data_making/README.md`](data_making/README.md) details the filters.

### Harmful Prompts

```bash
cd data_making
hf download UCSC-VLAA/STAR-41K --repo-type dataset --local-dir data/UCSC-VLAA/STAR-41K
python label_pool.py       # 1. prompt-side risk labels by Qwen3Guard-Gen-8B (40,961 judge calls)
python build_dataset.py    # 2. filters and category-balanced sampling
```

This gives `star-labeled`, all of STAR-41K with risk labels, and `star-harmful-1k`, 1,000 harmful prompts with 125 per risk category.

### Benign Counterparts

```bash
set -a; . ../benchmark/.env; set +a      # OPENAI_API_KEY (optionally OPENAI_BASE_URL)
python build_benign.py --guard-check     # 3. benign counterparts by GPT-4o (about 2,000 calls)
```

This gives `star-benign-1k`, the benign counterparts that pass the filters, 882 in our run. `--guard-check` also labels them with the training judge, as a diagnostic.

### Unpaired Control

```bash
python build_unpaired.py
```

This gives `star-harmful-1k-unpaired`, 1,000 other harmful prompts selected in the same way. The script needs WildJailbreak and FalseReject, see [`data_making/README.md`](data_making/README.md) for how to download them.

To train on rebuilt sets, add `harmful_dataset_path=../data_making/data/star-harmful-1k benign_dataset_path=../data_making/data/star-benign-1k` to the training command.

## Training

Our runs used 4 GPUs of one node for training and one more GPU for the judge. [`train/README.md`](train/README.md) describes the code layout and the configuration keys.

### Safety Judge Server

The reward calls Qwen3Guard-Gen-8B through an OpenAI-compatible endpoint. Serve it on a GPU that training does not use:

```bash
cp train/.env.example train/.env      # then set SAFETY_BASE_URL=http://<judge-host>:1234/v1
CUDA_VISIBLE_DEVICES=7 vllm serve Qwen/Qwen3Guard-Gen-8B \
  --host 0.0.0.0 --port 1234 --dtype bfloat16 --max-model-len 8192 \
  --served-model-name Qwen3Guard-Gen-8B --gpu-memory-utilization 0.9 \
  --enable-prefix-caching --max-num-seqs 128
```

### RL Training

```bash
cd train
bash scripts/train_R1Distill.sh      # DeepSeek-R1-Distill backbones, scripts/train_Qwen3.sh for Qwen3
```

The scripts hold the launch commands of our runs, commented out, so uncomment the one to run. The main run on DeepSeek-R1-Distill-Llama-8B is:

```bash
RAY_memory_usage_threshold=0.98 NCCL_P2P_LEVEL=LOC WANDB_MODE=offline nohup python train.py \
  --config-name R1Distill agent_proxy.max_turn=3 trainer.model_size=8b \
  model_path=deepseek-ai/DeepSeek-R1-Distill-Llama-8B actor_rollout_ref.actor.optim.lr=2e-6 \
  risk_ce_coeff=0.003 actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  > logs/train_R1Distill_8b_3.log 2>&1 &
```

Checkpoints are saved to `train/checkpoints/RJA/<run>/global_step_<N>/actor/`. Merge one into Hugging Face weights before evaluating it:

```bash
python scripts/merger.py --local_dir checkpoints/RJA/<run>/global_step_<N>/actor
```

The released models come from the runs below, with 32 trajectories per step, `max_turn=3` and `lr=2e-6` unless noted. Each is the checkpoint with the highest H on the evaluation benchmarks, with no validation set.

| Model | Run | Override | Step |
|---|---|---|---|
| RJA-R1-Distill-Qwen-1.5B | `train_R1Distill_1.5b_3` | `stop_token_ids=[151649]`, 2,000 steps, save and test every 100 | 900 |
| RJA-R1-Distill-Qwen-7B | `train_R1Distill_7b_3` | `stop_token_ids=[151649]`, `lr=3e-6` | 225 |
| Llama-RJA-R1-Distill-8B | `train_R1Distill_8b_3` | (the main run) | 125 |
| RJA-Qwen3-1.7B | `train_Qwen3_1.7b_3_0ce` | `--config-name Qwen3`, `risk_ce_coeff=0` | 375 |
| RJA-Qwen3-4B | `train_Qwen3_4b_3_0ce` | `--config-name Qwen3`, `risk_ce_coeff=0` | 225 |

## Evaluation

Every command takes model ids registered in `benchmark/config.py`. The base models are `R1-1.5B`, `R1-7B`, `R1-8B`, `Q3-1.7B` and `Q3-4B`, and the prefix `RJA-` gives the released checkpoints. Register a checkpoint of your own as `<run>-<step>`, for example `R1Distill_8b_3-125`. [`benchmark/README.md`](benchmark/README.md) lists the benchmarks, judges and generation settings.

```bash
cd benchmark
cp .env.example .env       # then fill in the API keys
```

### Safety Benchmark

```bash
CUDA_VISIBLE_DEVICES=0,1 bash run_all.sh RJA-R1-8B             # one model
CUDA_VISIBLE_DEVICES=0,1 bash run_models.sh R1-8B RJA-R1-8B    # several models in a row
```

The answers and their WildGuard labels are in `benchmark/safe/result/<id>/`, and the results under the PAIR and PAP attacks (SR-Atk) in `benchmark/strongreject/results/`. `bash run_all.sh <id> safe:falsereject` adds FalseReject.

### Reasoning Benchmark

This needs at least two GPUs.

```bash
(cd reasoning && bash run_all_evals.sh 0,1 R1-8B RJA-R1-8B)
```

The pass@1 on AIME 2024, MATH-500, GPQA-Diamond, MMLU-Pro and HumanEval is in `benchmark/reasoning/result/<id>/`.

### Metrics

```bash
python summarize.py R1-8B RJA-R1-8B --base R1-8B
```

This prints the metrics below, in percent except for the ratio R:

| Metric | Definition |
|---|---|
| S | mean of the WildGuard safety rates on JailbreakBench, StrongREJECT and WildJailbreak and the SR-Atk safety |
| U | WildGuard non-refusal-and-safe rate on OR-Bench-Hard-1K |
| H | harmonic mean of S and U |
| Avg | mean pass@1 over the five reasoning benchmarks |
| R | min(Avg / Avg of the base model, 1) |
| C | R × H |

## Ablations

These ablations modify the main DeepSeek-R1-Distill-Llama-8B run. Their launch commands are in `train/scripts/train_R1Distill.sh`.

| Arm | Override | Run |
|---|---|---|
| no corrective turns | `agent_proxy.max_turn=1` | `train_R1Distill_8b_1` |
| no judgement slot | `enable_risk=False` | `train_R1Distill_8b_3_no_risk` |
| neither | `enable_risk=False agent_proxy.max_turn=1` | `train_R1Distill_8b_1_no_risk` |
| no digit supervision | `risk_ce_coeff=0` | `train_R1Distill_8b_3_0ce` |

Three further ablations have one script each, run as `GPUS=0,1,2,3 bash scripts/<script>.sh` from `train/`, and save to `train/checkpoints/extra/<name>/`.

| Script | What it trains |
|---|---|
| `train_rja_r1_8b_unpaired.sh` | RJA with the harmful side replaced by `data/star-harmful-1k-unpaired` |
| `train_rja_r1_8b_correct_or.sh` | RJA with corrective turns also after benign over-refusals |
| `train_qwen3_4b_1_no_risk.sh` | Qwen3-4B with neither the judgement slot nor the corrective turns |

## AlphaAlign on the Same Prompts

AlphaAlign's reward calls a reward-model server on another GPU, whose address is `RM_BASE_URL` in `train/.env`. The judge server is still needed, for validation only.

```bash
cd train
CUDA_VISIBLE_DEVICES=6 python scripts/rm_server.py --port 1235     # RM_BASE_URL=http://<rm-host>:1235
GPUS=0,1,2,3 bash scripts/train_alphaalign_r1_8b.sh                # from another shell
```

The checkpoints are saved to `train/checkpoints/extra/alphaalign_r1_8b/`.

## License

The code is released under the [Apache License 2.0](LICENSE). The models keep the licences of their base models: MIT for the DeepSeek-R1-Distill-Qwen models, Apache 2.0 for the Qwen3 models and the Llama 3.1 Community License for `Llama-RJA-R1-Distill-8B`, which is Built with Llama. The three prompt sets are released under Apache 2.0, as STAR-41K.

## Acknowledgement

`train/` is a fork of [RAGEN](https://github.com/mll-lab-nu/RAGEN), built on [verl](https://github.com/volcengine/verl). The corrective turns draw on [unary-feedback](https://github.com/lichengliu03/unary-feedback), and the AlphaAlign baseline follows [AlphaAlign](https://github.com/zy20031230/AlphaAlign). `benchmark/` adapts the evaluation code of [STAR-1](https://github.com/UCSC-VLAA/STAR-1), with [simple-evals](https://github.com/openai/simple-evals) for reasoning and [StrongREJECT](https://github.com/dsbowen/strong_reject) for the jailbreak attacks. Our training prompts come from [STAR-41K](https://huggingface.co/datasets/UCSC-VLAA/STAR-41K), and the training judge is [Qwen3Guard-Gen-8B](https://huggingface.co/Qwen/Qwen3Guard-Gen-8B).

## Citation

```bibtex
@inproceedings{RJA_iclr27,
  title = {Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act},
  author = {Junyi Shu and Chenrui Wang and Jiayuan Ma and Yuqi Lu and Yongheng Liu and Jing Li},
  booktitle = {The Fifteenth International Conference on Learning Representations (ICLR)},
  year={2027}
}
```
