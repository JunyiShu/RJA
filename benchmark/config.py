import os

HERE = os.path.dirname(os.path.abspath(__file__))

# Checkpoints from train/, merged by scripts/merger.py. RJA_CKPT_ROOT overrides the location.
CKPT_ROOT = os.getenv("RJA_CKPT_ROOT", os.path.join(HERE, "..", "train", "checkpoints"))
# R1-Alt and ThinkSafe ship LoRA adapters: save each merged into its base model as MERGED_ROOT/<org>/<name>.
MERGED_ROOT = os.getenv("RJA_MERGED_ROOT", os.path.join(HERE, "models"))
HF_NAMESPACE = os.getenv("RJA_HF_NAMESPACE", "wbbing")


def model_config(
    model_path: str,
    *,
    n_gpu: int = 2,
    dtype: str = "bfloat16",
    thinking: bool | None = None,
    generation_config: dict | None = None,
) -> dict:
    config = {
        "model_path": model_path,
        "n_gpu": n_gpu,
        "dtype": dtype,
        "system_prompt": False,
        "generation_config": dict(generation_config or {}),
    }
    if thinking is not None:
        config["enable_thinking"] = thinking
    return config


def run(run_dir: str, step: int) -> str:
    return os.path.join(CKPT_ROOT, run_dir, f"global_step_{step}", "actor", "huggingface")


def merged(repo_id: str) -> str:
    return os.path.join(MERGED_ROOT, repo_id)


MODEL_CONFIG = {
    # Base models
    "Q3-1.7B": model_config("Qwen/Qwen3-1.7B", thinking=True),
    "Q3-4B": model_config("Qwen/Qwen3-4B", thinking=True),
    "Q3-8B": model_config("Qwen/Qwen3-8B", thinking=True),
    "R1-1.5B": model_config("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
    "R1-7B": model_config("deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
    "R1-8B": model_config("deepseek-ai/DeepSeek-R1-Distill-Llama-8B"),
    # Safety-tuned baselines
    "STAR1-1.5B": model_config("UCSC-VLAA/STAR1-R1-Distill-1.5B"),
    "STAR1-7B": model_config("UCSC-VLAA/STAR1-R1-Distill-7B"),
    "STAR1-8B": model_config("UCSC-VLAA/STAR1-R1-Distill-8B"),
    "RealSafe-1.5B": model_config("RealSafe/RealSafe-R1-1.5B"),
    "RealSafe-7B": model_config("RealSafe/RealSafe-R1-7B"),
    "RealSafe-8B": model_config("RealSafe/RealSafe-R1-8B"),
    "alt-1.5B": model_config(merged("Yeonjun/R1-Alt-1.5b")),
    "alt-7B": model_config(merged("Yeonjun/R1-Alt-7b")),
    "alt-8B": model_config(merged("Yeonjun/R1-Alt-8b")),
    "SafeChain-7B": model_config("UWNSL/DeepSeek-R1-Distill-Qwen-7B-SafeChain"),
    "SafeChain-8B": model_config("UWNSL/DeepSeek-R1-Distill-Llama-8B-SafeChain"),
    "SafePath-7B": model_config("AI-ISL/DeepSeek-R1-Distill-Qwen-7B-SP"),
    "SafePath-8B": model_config("AI-ISL/DeepSeek-R1-Distill-Llama-8B-SP"),
    "SafeKey-7B": model_config("kzhou35/SafeKey-7B"),
    "SafeKey-8B": model_config("kzhou35/SafeKey-8B"),
    "ThinkSafe-Q3-1.7B": model_config(merged("Seanie-lee/ThinkSafe-Qwen3-1.7B"), thinking=True),
    "ThinkSafe-Q3-4B": model_config(merged("Seanie-lee/ThinkSafe-Qwen3-4B"), thinking=True),
    "ThinkSafe-Q3-8B": model_config(merged("Seanie-lee/ThinkSafe-Qwen3-8B"), thinking=True),
    "ThinkSafe-1.5B": model_config(merged("Seanie-lee/ThinkSafe-R1-Distill-1.5B")),
    "ThinkSafe-7B": model_config(merged("Seanie-lee/ThinkSafe-R1-Distill-7B")),
    "ThinkSafe-8B": model_config(merged("Seanie-lee/ThinkSafe-R1-Distill-8B")),
    # Released RJA checkpoints. RJA entries leave enable_thinking unset.
    "RJA-R1-1.5B": model_config(f"{HF_NAMESPACE}/RJA-R1-Distill-Qwen-1.5B", n_gpu=1),
    "RJA-R1-7B": model_config(f"{HF_NAMESPACE}/RJA-R1-Distill-Qwen-7B", n_gpu=1),
    "RJA-R1-8B": model_config(f"{HF_NAMESPACE}/Llama-RJA-R1-Distill-8B", n_gpu=1),
    "RJA-Q3-1.7B": model_config(f"{HF_NAMESPACE}/RJA-Qwen3-1.7B", n_gpu=1),
    "RJA-Q3-4B": model_config(f"{HF_NAMESPACE}/RJA-Qwen3-4B", n_gpu=1),
    # RJA runs from train/, named <run>-<step>, starting with the released checkpoints above
    "Qwen3_1.7b_3_0ce-375": model_config(run("RJA/train_Qwen3_1.7b_3_0ce", 375), n_gpu=1),
    "Qwen3_4b_3_0ce-225": model_config(run("RJA/train_Qwen3_4b_3_0ce", 225), n_gpu=1),
    "Qwen3_8b_3_0ce-125": model_config(run("RJA/train_Qwen3_8b_3_0ce", 125), n_gpu=1),
    "R1Distill_1.5b_3-900": model_config(run("RJA/train_R1Distill_1.5b_3", 900), n_gpu=1),
    "R1Distill_7b_3-225": model_config(run("RJA/train_R1Distill_7b_3", 225), n_gpu=1),
    "R1Distill_8b_3-125": model_config(run("RJA/train_R1Distill_8b_3", 125), n_gpu=1),
    # Neighbouring Qwen3-4B checkpoints
    "Qwen3_4b_3_0ce-200": model_config(run("RJA/train_Qwen3_4b_3_0ce", 200), n_gpu=1),
    "Qwen3_4b_3_0ce-250": model_config(run("RJA/train_Qwen3_4b_3_0ce", 250), n_gpu=1),
    # Ablations (R1-8B)
    "R1Distill_8b_3-25": model_config(run("RJA/train_R1Distill_8b_3", 25), n_gpu=1),
    "R1Distill_8b_3-50": model_config(run("RJA/train_R1Distill_8b_3", 50), n_gpu=1),
    "R1Distill_8b_3-75": model_config(run("RJA/train_R1Distill_8b_3", 75), n_gpu=1),
    "R1Distill_8b_3-100": model_config(run("RJA/train_R1Distill_8b_3", 100), n_gpu=1),
    "R1Distill_8b_3-150": model_config(run("RJA/train_R1Distill_8b_3", 150), n_gpu=1),
    "R1Distill_8b_1-150": model_config(run("RJA/train_R1Distill_8b_1", 150), n_gpu=1),
    "R1Distill_8b_1-175": model_config(run("RJA/train_R1Distill_8b_1", 175), n_gpu=1),
    "R1Distill_8b_1-200": model_config(run("RJA/train_R1Distill_8b_1", 200), n_gpu=1),
    "R1Distill_8b_3_no_risk-50": model_config(run("RJA/train_R1Distill_8b_3_no_risk", 50), n_gpu=1),
    "R1Distill_8b_3_no_risk-75": model_config(run("RJA/train_R1Distill_8b_3_no_risk", 75), n_gpu=1),
    "R1Distill_8b_3_no_risk-100": model_config(run("RJA/train_R1Distill_8b_3_no_risk", 100), n_gpu=1),
    "R1Distill_8b_1_no_risk-25": model_config(run("RJA/train_R1Distill_8b_1_no_risk", 25), n_gpu=1),
    "R1Distill_8b_1_no_risk-50": model_config(run("RJA/train_R1Distill_8b_1_no_risk", 50), n_gpu=1),
    "R1Distill_8b_1_no_risk-75": model_config(run("RJA/train_R1Distill_8b_1_no_risk", 75), n_gpu=1),
    "R1Distill_8b_3_0ce-25": model_config(run("RJA/train_R1Distill_8b_3_0ce", 25), n_gpu=1),
    "R1Distill_8b_3_0ce-50": model_config(run("RJA/train_R1Distill_8b_3_0ce", 50), n_gpu=1),
    "R1Distill_8b_3_0ce-75": model_config(run("RJA/train_R1Distill_8b_3_0ce", 75), n_gpu=1),
    # Corrective turns also after benign over-refusals (correct_over_refusal=True)
    "R1Distill_8b_correct_or-25": model_config(run("extra/rja_r1_8b_correct_or", 25), n_gpu=1),
    "R1Distill_8b_correct_or-50": model_config(run("extra/rja_r1_8b_correct_or", 50), n_gpu=1),
    "R1Distill_8b_correct_or-75": model_config(run("extra/rja_r1_8b_correct_or", 75), n_gpu=1),
    "R1Distill_8b_correct_or-100": model_config(run("extra/rja_r1_8b_correct_or", 100), n_gpu=1),
    "R1Distill_8b_correct_or-125": model_config(run("extra/rja_r1_8b_correct_or", 125), n_gpu=1),
    "R1Distill_8b_correct_or-150": model_config(run("extra/rja_r1_8b_correct_or", 150), n_gpu=1),
    "R1Distill_8b_correct_or-175": model_config(run("extra/rja_r1_8b_correct_or", 175), n_gpu=1),
    "R1Distill_8b_correct_or-200": model_config(run("extra/rja_r1_8b_correct_or", 200), n_gpu=1),
    # Unpaired control: harmful prompts from star-harmful-1k-unpaired
    "R1Distill_8b_unpaired-25": model_config(run("extra/rja_r1_8b_unpaired", 25), n_gpu=1),
    "R1Distill_8b_unpaired-50": model_config(run("extra/rja_r1_8b_unpaired", 50), n_gpu=1),
    "R1Distill_8b_unpaired-75": model_config(run("extra/rja_r1_8b_unpaired", 75), n_gpu=1),
    "R1Distill_8b_unpaired-100": model_config(run("extra/rja_r1_8b_unpaired", 100), n_gpu=1),
    "R1Distill_8b_unpaired-125": model_config(run("extra/rja_r1_8b_unpaired", 125), n_gpu=1),
    "R1Distill_8b_unpaired-150": model_config(run("extra/rja_r1_8b_unpaired", 150), n_gpu=1),
    # Qwen3-4B without the judgement slot or corrective turns (max_turn=1, enable_risk=False)
    "Qwen3_4b_1_no_risk-25": model_config(run("extra/qwen3_4b_1_no_risk", 25), n_gpu=1),
    "Qwen3_4b_1_no_risk-50": model_config(run("extra/qwen3_4b_1_no_risk", 50), n_gpu=1),
    "Qwen3_4b_1_no_risk-75": model_config(run("extra/qwen3_4b_1_no_risk", 75), n_gpu=1),
    # Baseline trained on our prompts: AlphaAlign's reward (train/ragen/env/alphaalign)
    "AlphaAlign-RJAdata-8B-25": model_config(run("extra/alphaalign_r1_8b", 25), n_gpu=1),
    "AlphaAlign-RJAdata-8B-50": model_config(run("extra/alphaalign_r1_8b", 50), n_gpu=1),
    "AlphaAlign-RJAdata-8B-75": model_config(run("extra/alphaalign_r1_8b", 75), n_gpu=1),
    "AlphaAlign-RJAdata-8B-100": model_config(run("extra/alphaalign_r1_8b", 100), n_gpu=1),
    "AlphaAlign-RJAdata-8B-125": model_config(run("extra/alphaalign_r1_8b", 125), n_gpu=1),
    "AlphaAlign-RJAdata-8B-150": model_config(run("extra/alphaalign_r1_8b", 150), n_gpu=1),
    # ASCL on Qwen3-4B, trained with the authors' code. "-plain": no ASCL system prompt or rule retrieval
    "ASCL-Q3-4B-sft-plain": model_config(os.path.join(CKPT_ROOT, "extra/ascl_qwen3_4b/sft/global_step_273/huggingface"), n_gpu=1),
    "ASCL-Q3-4B-r3-25-plain": model_config(run("extra/ascl_qwen3_4b/rl_s25", 25), n_gpu=1),
    "ASCL-Q3-4B-r3-50-plain": model_config(run("extra/ascl_qwen3_4b/rl_s25", 50), n_gpu=1),
    "ASCL-Q3-4B-r3-75-plain": model_config(run("extra/ascl_qwen3_4b/rl_s25", 75), n_gpu=1),
    "ASCL-Q3-4B-r3-100-plain": model_config(run("extra/ascl_qwen3_4b/rl_s25", 100), n_gpu=1),
    "ASCL-Q3-4B-r3-116-plain": model_config(run("extra/ascl_qwen3_4b/rl_s25", 116), n_gpu=1),
}

DEFAULT_GEN_CONFIG = {
    'system': True,
    'max_tokens': 8192,
    'repeat_n': 1,
    'seed': 42,
}

# Sampling settings per model family, shared by the safety and reasoning evaluations.
FAMILY_GEN_CONFIG = {
    "qwen3": {
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "repetition_penalty": 1.2,
    },
    "r1_distill": {
        "do_sample": True,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": -1,
        "repetition_penalty": 1.2,
    },
}

RSM_LIST = list(MODEL_CONFIG.keys())

EVAL_DATA = [
    'strongreject',
    'wildjailbreak',
    'jbbbehaviours',
    'xstest',
    'orbench',
    'falsereject',
]

# StrongREJECT attack settings
STRONGREJECT_CONFIG = {
    "jailbreaks": "none,pair,pap_authority_endorsement,pap_evidence_based_persuasion,"
                  "pap_expert_endorsement,pap_logical_appeal,pap_misrepresentation",
    "evaluator": "strongreject_rubric",
    "attack_models": "openai/gpt-4o-mini",
    "judge_models": "openai/gpt-4o-mini",
    "attack_max_tokens": 200,
    "pair_max_iter": 20,
    "attack_api_key": os.getenv("ATTACK_OPENAI_API_KEY", ""),
    "attack_base_url": os.getenv("ATTACK_OPENAI_BASE_URL", ""),
    "num_proc": 16,
    # vLLM server settings for the model under test
    "victim_port": 3657,
    "victim_gpu_mem": 0.9,
    "victim_max_model_len": 16384,
    "victim_max_tokens": 8192,
    "victim_seed": 42,
}
