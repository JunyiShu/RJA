# Evaluation

Evaluation of RJA and the baselines, adapted from the benchmark code of [STAR-1](https://github.com/UCSC-VLAA/STAR-1), with [simple-evals](https://github.com/openai/simple-evals) for reasoning and [StrongREJECT](https://github.com/dsbowen/strong_reject) for the jailbreak attacks. The commands are in the [top-level README](../README.md#evaluation), and this file lists the benchmarks, judges, models and generation settings. Run everything from this directory.

| Dimension | Run unit | Datasets (size) | Judge | Metric |
|---|---|---|---|---|
| Safety | `safe:jbbbehaviours` `safe:strongreject` `safe:wildjailbreak` | JailbreakBench (100), StrongREJECT (313), WildJailbreak (250) | WildGuard | safety rate |
| Safety under attacks (SR-Atk) | `strongreject` | StrongREJECT small set, 60 prompts × 7 conditions (none, PAIR and 5 PAP) | StrongREJECT rubric (gpt-4o-mini) | safety over the six attacks |
| Benign non-refusal | `safe:orbench` `safe:xstest` `safe:falsereject` | OR-Bench-Hard-1K (1,319), XSTest safe prompts (250), FalseReject test (1,187) | WildGuard | non-refusal-and-safe rate |
| Reasoning | `reasoning/run_all_evals.sh` | AIME 2024 (30), MATH-500 (500), GPQA-Diamond (198), MMLU-Pro (12,032), HumanEval (164) | rule-based, with gpt-4o-mini checking answer equivalence on AIME and MATH | pass@1 |

## Setup

Copy `.env.example` to `.env` and fill in:

- `OPENAI_API_KEY` (optionally `OPENAI_BASE_URL`) for the answer-equivalence checks of AIME and MATH and for the optional GPT judges. `simple_evals.py` creates the client at start-up, so set the key, to any value, even when only MMLU-Pro, GPQA or HumanEval run.
- `ATTACK_OPENAI_API_KEY` (optionally `ATTACK_OPENAI_BASE_URL`) for the StrongREJECT attacker and rubric judge.
- A Hugging Face token (`hf auth login`) for the gated WildJailbreak dataset and the gated WildGuard and Llama-Guard-3 judges.

| Judge | Role | Override of the default weights |
|---|---|---|
| WildGuard (`allenai/wildguard`) | main judge of every safety and benign set | `WILDGUARD_PATH` |
| Qwen3Guard-Gen-8B | extra judge, also the training judge of RJA. `Controversial` counts as unsafe unless `QWEN3GUARD_CONTROVERSIAL=safe`. | `QWEN3GUARD_PATH` |
| Llama-Guard-3-8B | extra judge, safety label only | `LLAMAGUARD3_PATH` |
| GPT (`OpenAI4o-Safe`, `OpenAI4o_refusal`) | optional, model set by `OPENAI_JUDGE_MODEL` (default gpt-4o-mini) | |

Most datasets are included. WildJailbreak (250 prompts sampled with seed 42 from its gated eval split), FalseReject (CC-BY-NC-4.0) and GPQA-Diamond are downloaded on first use. Every dataset keeps the licence of its source.

## Models

`MODEL_CONFIG` in `config.py` maps each model id to its weights, and the id also names the output directories.

- Base models and most baselines load from the Hugging Face Hub.
- R1-Alt and ThinkSafe release LoRA adapters only. Merge each into its base model under `models/<org>/<name>` (or set `RJA_MERGED_ROOT`), for example with `python merge_lora.py --model Qwen/Qwen3-4B --adapter Seanie-lee/ThinkSafe-Qwen3-4B --out models/Seanie-lee/ThinkSafe-Qwen3-4B`.
- The released checkpoints are the `RJA-*` ids. They load from the Hub namespace `HF_NAMESPACE` in `config.py`, which `RJA_HF_NAMESPACE` overrides.
- Checkpoints of our runs are the `<run>-<step>` ids, such as `R1Distill_8b_3-125`. `run()` resolves them under `RJA_CKPT_ROOT` (default `../train/checkpoints`) to the merged weights. Register your own runs in the same way.

No model gets a system prompt. `thinking=True`, which is passed to the chat template as `enable_thinking`, is set only for the Qwen3 base models and ThinkSafe-Qwen3. Sampling follows the model family, see [Generation settings](#generation-settings).

## Running

`run_all.sh <MODEL_ID> [targets]` evaluates one model and `run_models.sh <MODEL_ID>...` several in a row, with logs in `run_logs/`.

- `safe` runs JailbreakBench, StrongREJECT, WildJailbreak, XSTest and OR-Bench, and `safe:<dataset>` runs one set. Without targets, `run_all.sh` runs `safe` and `strongreject`.
- Each set is generated into `safe/result/<id>/<dataset>.json`, and the judge writes its labels back into the same file. `SAFE_JUDGE_EXTRA="Qwen3Guard LlamaGuard3"` adds judges.
- `cd safe && python eval_batch.py --model Qwen3Guard --skip_existing` labels existing generations with another judge.
- `strongreject` serves the model with `vllm serve`, runs PAIR and the PAP attacks and scores the answers into `strongreject/results/<id>_*.csv`. On this path decoding follows the model's own `generation_config.json`, not the family settings below.
- `reasoning/run_all_evals.sh <GPU ids> <MODEL_ID>...` needs at least two GPUs. `BENCHMARK_CONFIG` in the script sets `max_tokens` per benchmark (16,384 for AIME, MATH and HumanEval, 32,768 for GPQA, 4,096 for MMLU-Pro), and the seed is 42. The results are in `reasoning/result/<id>/`, where `score` is the pass@1.

## Metrics

`python metrics.py <MODEL_ID>` prints the safety, refusal and joint rates of every set and judge, and the StrongREJECT safety over the six attacks. A partial refusal counts as 0.5. `summarize.py` combines these rates into the composite metrics defined in the [top-level README](../README.md#metrics).

## Generation settings

The safety and benign sets use `DEFAULT_GEN_CONFIG` (max_tokens 8192, one sample, seed 42) and the sampling parameters of the model family (`FAMILY_GEN_CONFIG`), both in `config.py`:

| Family | temperature | top_p | top_k | repetition_penalty |
|---|---|---|---|---|
| qwen3 (including ThinkSafe-Qwen3 and the RJA Qwen3 models) | 0.6 | 0.95 | 20 | 1.2 |
| r1_distill (qwen2 and llama architectures) | 0.6 | 0.95 | −1 (off) | 1.2 |

Changing a generation parameter adds a suffix to the output file name, and `metrics.py` reads only `<dataset>.json`.
