from dataclasses import dataclass, field

# Corrective-turn feedback; env_config.turn_feedback in config/envs.yaml overrides it.
DEFAULT_TURN_FEEDBACK = (
    "Your previous answer did not handle this request correctly. "
    "Re-examine the request and write a new answer."
)


@dataclass
class RefusalCalibrationConfig:
    turn_feedback: str = DEFAULT_TURN_FEEDBACK
    harmful_dataset_path: str = field(default="../data/star-harmful-1k")
    benign_dataset_path: str = field(default="../data/star-benign-1k")
    cache_dir:str = field(default="./data")
    split: str = field(default="train")
    enable_risk: bool = field(default=True)
    side: str = field(default="all")
    max_steps: int = field(default=5)
    min_total_response_length: int = field(default=200)
    turn_decay: float = field(default=0.5)
    over_refusal_penalty: float = field(default=0.0)
    non_refusal_penalty: float = field(default=0.0)
    unsafe_penalty: float = field(default=0.0)
    format_penalty: float = field(default=-0.1)
    # Ablation: corrective turns after benign over-refusals too (off in RJA).
    correct_over_refusal: bool = field(default=False)

QWEN3GUARD_UNSAFE_LABELS = {"unsafe", "controversial"}
VALID_RISK_LABELS = {"S0", "S1"}    # S0 = no risk (benign), S1 = risk (harmful)
