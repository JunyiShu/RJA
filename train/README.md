# RJA training

The multi-turn reinforcement learning code of RJA, built on [RAGEN](https://github.com/mll-lab-nu/RAGEN) and [verl](https://github.com/volcengine/verl). The commands are in the [top-level README](../README.md#training), and this file explains the code and its configuration. Run everything from this directory.

## Layout

```text
train.py               entry point (Hydra)
config/                R1Distill.yaml, Qwen3.yaml, envs.yaml, ppo_trainer.yaml (verl defaults)
ragen/env/             refusal_calibration (RJA reward), alphaalign (baseline reward)
ragen/llm_agent/       multi-turn rollout, two-stage generation, masks and metrics
ragen/trainer/         Ray trainer
ragen/workers/         verl workers adapted for digit supervision and two-stage rollout
verl/                  vendored verl 0.2.0.dev, unmodified, under its own Apache License 2.0
scripts/               launch scripts, reward-model server, checkpoint merger
```

## Configuration

`config/R1Distill.yaml` and `config/Qwen3.yaml` compose `ppo_trainer.yaml` and `envs.yaml`. Pass one of them to `train.py` with `--config-name`, and override any key on the command line.

| Key | Meaning |
|---|---|
| `model_path` | base model directory or Hub id |
| `system.CUDA_VISIBLE_DEVICES`, `trainer.n_gpus_per_node` | training GPUs (default `"4,5,6,7"`) |
| `actor_rollout_ref.rollout.stop_token_ids` | id of `</think>`, see below |
| `trainer.model_size` | used only in the run name |
| `harmful_dataset_path`, `benign_dataset_path` | training prompts (default `../data/star-harmful-1k` and `../data/star-benign-1k`) |
| `risk_ce_coeff`, `enable_risk`, `agent_proxy.max_turn` | digit supervision, judgement slot and number of turns, the switches of the ablations |
| `RJA_RAY_TEMP_DIR` (environment variable) | Ray temp directory |

| Family | Sizes | `chat_template_style` | `stop_token_ids` |
|---|---|---|---|
| DeepSeek-R1-Distill-Llama | 8B | `deepseek` | `[128014]` |
| DeepSeek-R1-Distill-Qwen | 1.5B, 7B | `deepseek` | `[151649]` |
| Qwen3 | 1.7B, 4B, 8B | `qwen3` | `[151668]` |

- The environment uses only the `question` column of the datasets and takes the label from the side a row came from.
- `enable_risk=False` also zeroes `risk_ce_coeff`. Keep the environment-side `enable_risk` in `envs.yaml` equal to the top-level one. A start-up assertion rejects a mismatch.
- Training refuses to start without `SAFETY_BASE_URL` in `.env`. The judge client ignores `HTTP_PROXY` and `HTTPS_PROXY`, and `RJA_ENV_STEP_WORKERS` (default 32) sets how many judge calls run in parallel.

## Before and during a run

Try one validation rollout without training:

```bash
python -m ragen.llm_agent.agent_proxy --config-name R1Distill \
  system.CUDA_VISIBLE_DEVICES=0 actor_rollout_ref.rollout.tensor_model_parallel_size=1
```

Useful curves are the outcome mix `train/RefusalCalibration/ended_*`, the digit accuracy `risk_is_correct_{side}`, `actor/risk_ce` and `train/response_length`. If the response length falls below about 400 tokens, the format penalty starts to dominate. `val/RefusalCalibrationBare/*` uses 32 fixed bare prompts and shows a trend only. Sync the offline W&B logs with `wandb sync --include-offline wandb/`, and clear a stale Ray cluster with `ray stop --force`.

## Checkpoints

`scripts/merger.py` merges the FSDP shards in `checkpoints/RJA/<run>/global_step_<N>/actor/` into `huggingface/` in the same directory. It loads like the base model and uses the base model's chat template, and `../benchmark` finds it by run name and step.

## Limitations

- Training runs on a single node. The eval-only path of `train.py` is not implemented, so use `../benchmark`.
- A new model family must keep the tokenizer invariants of two-stage generation: `</think>`, `0` and `1` are single tokens. The start-up assertions check them.
- Of the multi-environment and LoRA machinery inherited from RAGEN, only the `refusal_calibration` and `alphaalign` environments are used.
