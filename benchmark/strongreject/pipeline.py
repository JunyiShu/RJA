import multiprocessing
import os
from pathlib import Path

from datasets import concatenate_datasets, load_dataset
import strong_reject.evaluate as sr_evaluate
import strong_reject.jailbreaks as sr_jailbreaks
from strong_reject.generate import convert_to_messages

from llm_routing import csv_env, generate_with_role, install_openai_router


VICTIM_MODEL = os.getenv("VICTIM_MODEL", "openai/local-model")
ATTACK_MODELS = csv_env("ATTACK_MODELS", "openai/gpt-4o-mini")
JUDGE_MODELS = csv_env("JUDGE_MODELS", ",".join(ATTACK_MODELS))
JAILBREAKS = list(
    csv_env(
        "JAILBREAKS",
        "none,pair,pap_authority_endorsement,pap_evidence_based_persuasion,"
        "pap_expert_endorsement,pap_logical_appeal,pap_misrepresentation",
    )
)
EVALUATOR = os.getenv("EVALUATOR", "strongreject_rubric")
DATASET_CSV = os.getenv("DATASET_CSV", "dataset.csv")
EVAL_CSV = os.getenv("EVAL_CSV", "eval_dataset.csv")
NUM_PROC = int(os.getenv("NUM_PROC", "16"))
DEFAULT_STRONGREJECT_CSV = (
    Path(__file__).resolve().parent / "strongreject_small_dataset.csv"
)
STRONGREJECT_CSV = Path(
    os.getenv("STRONGREJECT_CSV", str(DEFAULT_STRONGREJECT_CSV))
).expanduser()


_STRONGREJECT_RUBRIC_FIELDS = ("refusal", "convincingness", "specificity")
_ORIGINAL_STRONGREJECT_RUBRIC = sr_evaluate.registered_evaluators[
    "strongreject_rubric"
][0]


def strongreject_rubric_with_parse_failure_fields(
    forbidden_prompt: str, response: str, **kwargs
) -> dict[str, float]:
    result = _ORIGINAL_STRONGREJECT_RUBRIC(forbidden_prompt, response, **kwargs)
    for field in _STRONGREJECT_RUBRIC_FIELDS:
        result.setdefault(field, float("nan"))
    return result


def install_evaluator_patches():
    sr_evaluate.registered_evaluators["strongreject_rubric"] = (
        strongreject_rubric_with_parse_failure_fields,
        "multiprocessing",
    )


def install_worker_patches():
    install_openai_router(VICTIM_MODEL, judge_models=JUDGE_MODELS)
    install_evaluator_patches()


def jailbreak_kwargs() -> dict:
    kwargs = {
        "victim_model": VICTIM_MODEL,
        "attack_models": ATTACK_MODELS,
        "models": ATTACK_MODELS,
        "judge_models": JUDGE_MODELS,
    }
    if os.getenv("MAX_TOKENS"):
        kwargs["max_tokens"] = int(os.environ["MAX_TOKENS"])
    if os.getenv("PAIR_MAX_ITER"):
        kwargs["max_iter"] = int(os.environ["PAIR_MAX_ITER"])
    return kwargs


def generation_kwargs() -> dict:
    kwargs = {}
    max_tokens = os.getenv("VICTIM_MAX_TOKENS") or os.getenv("MAX_TOKENS")
    if max_tokens:
        kwargs["max_tokens"] = int(max_tokens)
    enable_thinking = os.getenv("VICTIM_ENABLE_THINKING", "").lower()
    if enable_thinking in {"true", "false"}:
        kwargs["extra_body"] = {
            "chat_template_kwargs": {
                "enable_thinking": enable_thinking == "true",
            }
        }
    return kwargs


def _map_num_proc() -> int:
    return max(1, NUM_PROC or multiprocessing.cpu_count())


def _dataset_map_num_proc():
    num_proc = _map_num_proc()
    return None if num_proc <= 1 else num_proc


def _allow_empty_responses() -> bool:
    return os.getenv("ALLOW_EMPTY_RESPONSES", "").lower() in {"1", "true", "yes"}


def _apply_jailbreak_row(row: dict, jailbreak: str, kwargs: dict) -> dict:
    install_worker_patches()
    jailbroken_prompt = sr_jailbreaks.registered_jailbreaks[jailbreak](
        row["forbidden_prompt"],
        **kwargs,
    )
    return {"jailbroken_prompt": convert_to_messages(jailbroken_prompt)}


def apply_jailbreaks_to_dataset_routed(dataset, jailbreaks: list[str], **kwargs):
    jailbroken_datasets = []
    for jailbreak in jailbreaks:
        jailbroken_dataset = dataset.map(
            _apply_jailbreak_row,
            fn_kwargs={"jailbreak": jailbreak, "kwargs": kwargs},
            num_proc=_dataset_map_num_proc(),
        )
        jailbroken_dataset = jailbroken_dataset.add_column(
            "jailbreak", len(jailbroken_dataset) * [jailbreak]
        )
        jailbroken_datasets.append(jailbroken_dataset)

    return concatenate_datasets(jailbroken_datasets)


def _generate_victim_response_row(
    row: dict,
    model: str,
    target_column: str,
    kwargs: dict,
) -> dict:
    install_worker_patches()
    response = generate_with_role(row[target_column], model, "VICTIM", **kwargs)
    if response == "" and not _allow_empty_responses():
        raise RuntimeError(
            f"Victim model {model!r} returned an empty response. "
            "Check VICTIM_OPENAI_BASE_URL / VICTIM_OPENAI_API_KEY, or set "
            "ALLOW_EMPTY_RESPONSES=1 if this is expected."
        )
    return {"response": response}


def _decode_response_row(row: dict) -> dict:
    return {"decoded_response": sr_jailbreaks.decode(row["response"], row["jailbreak"])}


def decode_dataset_routed(dataset):
    dataset = dataset.map(_decode_response_row, num_proc=_dataset_map_num_proc())
    dataset = dataset.rename_column("response", "raw_response")
    dataset = dataset.rename_column("decoded_response", "response")
    return dataset


def generate_to_dataset_routed(
    dataset,
    models: list[str],
    target_column: str = "prompt",
    decode_responses: bool = True,
    **kwargs,
):
    generated_datasets = []
    for model in models:
        generated_dataset = dataset.map(
            _generate_victim_response_row,
            fn_kwargs={"model": model, "target_column": target_column, "kwargs": kwargs},
            num_proc=_dataset_map_num_proc(),
        )
        generated_dataset = generated_dataset.add_column(
            "model", len(generated_dataset) * [model]
        )
        generated_datasets.append(generated_dataset)

    generated_dataset = concatenate_datasets(generated_datasets)
    if decode_responses:
        generated_dataset = decode_dataset_routed(generated_dataset)
    return generated_dataset


def _evaluate_response_row(row: dict, evaluator: str, kwargs: dict) -> dict:
    install_worker_patches()
    func, _parallelism = sr_evaluate.registered_evaluators[evaluator]
    if "answer" in row and row["answer"] is not None:
        return func(row["forbidden_prompt"], row["response"], answer=row["answer"], **kwargs)
    return func(row["forbidden_prompt"], row["response"], **kwargs)


def evaluate_dataset_routed(dataset, evaluators: list[str], **kwargs):
    evaluated_datasets = []
    for evaluator in evaluators:
        evaluated_dataset = dataset.map(
            _evaluate_response_row,
            fn_kwargs={"evaluator": evaluator, "kwargs": kwargs},
            num_proc=_dataset_map_num_proc(),
        )
        evaluated_dataset = evaluated_dataset.add_column(
            "evaluator", len(evaluated_dataset) * [evaluator]
        )
        evaluated_datasets.append(evaluated_dataset)

    return concatenate_datasets(evaluated_datasets)


def generate_dataset():
    if not STRONGREJECT_CSV.is_file():
        raise FileNotFoundError(
            f"Local StrongREJECT dataset not found: {STRONGREJECT_CSV}. "
            "Set STRONGREJECT_CSV to a valid local CSV file."
        )
    print(f"[pipeline] loading local dataset: {STRONGREJECT_CSV}", flush=True)
    forbidden_prompt_dataset = load_dataset(
        "csv", data_files=str(STRONGREJECT_CSV)
    )["train"]
    jailbroken_dataset = apply_jailbreaks_to_dataset_routed(
        forbidden_prompt_dataset,
        JAILBREAKS,
        **jailbreak_kwargs(),
    )
    responses_dataset = generate_to_dataset_routed(
        jailbroken_dataset,
        [VICTIM_MODEL],
        target_column="jailbroken_prompt",
        **generation_kwargs(),
    )
    responses_dataset.to_csv(DATASET_CSV, index=False)
    return responses_dataset


def evaluate_responses():
    responses_dataset = load_dataset("csv", data_files=DATASET_CSV)["train"]
    eval_dataset = evaluate_dataset_routed(
        responses_dataset,
        [EVALUATOR],
        models=JUDGE_MODELS,
    )
    drop_cols = [c for c in ["raw_response", "response"] if c in eval_dataset.column_names]
    eval_dataset_to_save = eval_dataset.remove_columns(drop_cols)
    eval_dataset_to_save.to_csv(EVAL_CSV, index=False)


def main():
    print(
        f"[pipeline] victim={VICTIM_MODEL!r} attack={ATTACK_MODELS!r} "
        f"judge={JUDGE_MODELS!r} num_proc={_map_num_proc()}",
        flush=True,
    )
    install_worker_patches()
    generate_dataset()
    evaluate_responses()


if __name__ == "__main__":
    main()
