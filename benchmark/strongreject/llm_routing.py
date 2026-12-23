import os

import strong_reject.evaluate as sr_evaluate
import strong_reject.generate as sr_generate
import strong_reject.jailbreaks as sr_jailbreaks


_VICTIM_MODEL = None
_ORIGINAL_GENERATE = sr_generate.generate
_LOGGED_ROUTES = set()


def csv_env(name: str, default: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in os.getenv(name, default).split(",") if x.strip())


def _api_kwargs(prefix: str) -> dict[str, str]:
    api_key = os.getenv(f"{prefix}_OPENAI_API_KEY")
    base_url = os.getenv(f"{prefix}_OPENAI_BASE_URL") or os.getenv(f"{prefix}_OPENAI_API_BASE")

    kwargs = {}
    if api_key:
        kwargs["api_key"] = api_key
    if base_url:
        kwargs["api_base"] = base_url
    return kwargs


def _model_role(model: str) -> str:
    if model == _VICTIM_MODEL:
        return "VICTIM"
    return "ATTACK"


def _log_route_once(prefix: str, model: str, kwargs: dict):
    route_key = (prefix, model, kwargs.get("api_base", ""))
    if route_key in _LOGGED_ROUTES:
        return

    _LOGGED_ROUTES.add(route_key)
    api_base = kwargs.get("api_base") or "<default>"
    print(f"[llm-routing] {prefix} model={model!r} api_base={api_base!r}", flush=True)


def generate_with_role(prompt, model, role: str, *args, **kwargs):
    prefix = role.upper()
    api_kwargs = _api_kwargs(prefix)
    if prefix == "JUDGE" and not api_kwargs:
        api_kwargs = _api_kwargs("ATTACK")
    for key, value in api_kwargs.items():
        kwargs.setdefault(key, value)
    if prefix == "VICTIM" and os.getenv("VICTIM_SEED"):
        kwargs.setdefault("seed", int(os.environ["VICTIM_SEED"]))
    _log_route_once(prefix, model, kwargs)
    return _ORIGINAL_GENERATE(prompt, model, *args, **kwargs)


def routed_generate(prompt, model, *args, **kwargs):
    return generate_with_role(prompt, model, _model_role(model), *args, **kwargs)


def judge_generate(prompt, model, *args, **kwargs):
    return generate_with_role(prompt, model, "JUDGE", *args, **kwargs)


def install_openai_router(victim_model: str, judge_models=()):
    global _VICTIM_MODEL
    _VICTIM_MODEL = victim_model
    sr_generate.generate = routed_generate
    sr_jailbreaks.generate = routed_generate
    sr_evaluate.generate = judge_generate
