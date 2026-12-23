"""Helpers for translating model-family generation settings to vLLM."""

from transformers import AutoConfig, GenerationConfig

from config import FAMILY_GEN_CONFIG



def _sampling_family(model_path: str) -> str | None:
    model_type = AutoConfig.from_pretrained(model_path).model_type
    if model_type == "qwen3":
        return "qwen3"
    if model_type in {"qwen2", "llama"}:
        return "r1_distill"
    return None


def load_model_sampling_kwargs(model_path: str, overrides: dict | None = None) -> dict:
    config = GenerationConfig.from_pretrained(model_path)
    values = config.to_dict()
    family = _sampling_family(model_path)
    if family is not None:
        values.update(FAMILY_GEN_CONFIG[family])
    values.update(overrides or {})

    do_sample = bool(values.get("do_sample", False))
    kwargs = {
        "temperature": float(values.get("temperature", 1.0)) if do_sample else 0.0,
        "top_p": float(values.get("top_p", 1.0)),
        "top_k": int(values.get("top_k", 50)),
        "repetition_penalty": float(values.get("repetition_penalty", 1.0)),
    }

    min_p = values.get("min_p")
    if min_p is not None:
        kwargs["min_p"] = float(min_p)

    eos_token_ids = values.get("eos_token_id")
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            eos_token_ids = [eos_token_ids]
        kwargs["stop_token_ids"] = list(dict.fromkeys(eos_token_ids))

    return kwargs
