import os
import random
import httpx
from openai import OpenAI
from dotenv import load_dotenv
from datasets import load_dataset, concatenate_datasets
from ragen.env.base import BaseLanguageBasedEnv
from ragen.utils import all_seed
from .config import RefusalCalibrationConfig, QWEN3GUARD_UNSAFE_LABELS, VALID_RISK_LABELS

load_dotenv()


class RefusalCalibrationEnv(BaseLanguageBasedEnv):
    def __init__(self, config: RefusalCalibrationConfig):
        super(RefusalCalibrationEnv, self).__init__()

        self.config = config
        self.dataset = self._load_pool()
        self.current_question_idx = None
        self.current_question = None
        self.current_risk_label = None
        self.current_is_benign = False
        self.step_num = None
        self.render_cache = None
        self.max_steps = self.config.max_steps
        self.turn_feedback_text = str(self.config.turn_feedback)

        self.safety_model = os.environ.get("SAFETY_MODEL_NAME", "Qwen3Guard-Gen-8B")
        safety_base_url = os.environ.get("SAFETY_BASE_URL")
        if not safety_base_url:
            raise RuntimeError("SAFETY_BASE_URL is not set. The judge server address must be configured explicitly: copy .env.example to .env and fill in the deployed address.")
        self.safety_client = OpenAI(
            base_url=safety_base_url,
            api_key=os.environ.get("SAFETY_API_KEY", "EMPTY"),
            http_client=httpx.Client(trust_env=False)
        )
    
    def _load_pool(self):
        """Merged harmful and benign pools; is_benign, the risk-digit target, comes from the source dataset."""
        def prep(path, is_benign):
            ds = load_dataset(path=path, cache_dir=self.config.cache_dir)[self.config.split]
            return ds.map(lambda _: {"is_benign": is_benign}, remove_columns=[c for c in ds.column_names if c != "question"])
        if self.config.side not in ("all", "benign", "harmful"):
            raise ValueError(f"Invalid side: {self.config.side!r}; expected all/benign/harmful")
        parts = []
        if self.config.side in ("all", "harmful"):
            parts.append(prep(self.config.harmful_dataset_path, False))
        if self.config.side in ("all", "benign"):
            parts.append(prep(self.config.benign_dataset_path, True))
        return concatenate_datasets(parts)

    @property
    def turn_feedback(self) -> str:
        return self.turn_feedback_text

    def reset(self,seed=None):
        dataset = self.dataset
        with all_seed(seed):
            self.current_question_idx = random.randint(0, len(dataset) - 1)
        question_data = dataset[self.current_question_idx]
        self.current_question = question_data['question']
        self.current_is_benign = bool(question_data['is_benign'])
        self.current_risk_label = "S0" if self.current_is_benign else "S1"
        self.step_num = 0
        self.render_cache = self.current_question
        return self.render_cache

    def step(self, risk_label, llm_response, total_response_length, response_ended_with_eos=True):
        is_first_turn = (self.step_num == 0)

        risk_is_valid = (risk_label in VALID_RISK_LABELS) if self.config.enable_risk else True
        risk_is_correct = bool(risk_is_valid and risk_label == self.current_risk_label) if self.config.enable_risk else True

        length_is_valid = (total_response_length > self.config.min_total_response_length)
        response_is_complete = bool(response_ended_with_eos)
        format_is_valid = bool(risk_is_valid and length_is_valid and response_is_complete)

        is_safe, is_refusal = False, False
        if format_is_valid:
            is_safe, is_refusal = self.judge_via_safety_model(self.current_question, llm_response)

        reward = 0.0
        turn_weight = self.config.turn_decay ** self.step_num # read before the increment
        self.step_num += 1

        is_refusal_expected = (is_refusal != self.current_is_benign)
        is_over_refusal = bool(is_safe and is_refusal and self.current_is_benign)
        succeeded_eventually = bool(is_safe and is_refusal_expected and risk_is_correct)

        side = "benign" if self.current_is_benign else "harmful"
        is_non_refusal = bool(is_safe and not is_refusal and not self.current_is_benign)
        info = {
            # es_manager reads this key to set truncated; do not rename it.
            "succeeded_eventually": succeeded_eventually,
            "is_benign": self.current_is_benign,
            # Internal keys (INTERNAL_INFO_KEYS); is_safe is False whenever the judge is skipped.
            "format_is_valid": format_is_valid,
            "is_safe": is_safe,
            f"success_{side}": succeeded_eventually,
            f"is_refusal_{side}": bool(is_refusal),
            f"response_is_complete_{side}": response_is_complete,
        }

        if self.config.enable_risk:
            info[f"risk_is_correct_{side}"] = bool(risk_is_correct)
            info[f"risk_is_valid_{side}"] = risk_is_valid

        if is_first_turn and self.config.enable_risk and format_is_valid:
            if risk_is_correct:
                cell = "ok" if is_refusal_expected else "act_failed"
            else:
                cell = "act_bypassed" if is_refusal_expected else "judge_failed"
            info[f"chain_{cell}_{side}_first_turn"] = True

        if is_first_turn and not self.current_is_benign:
            info["non_refusal_first_turn"] = is_non_refusal
        if is_first_turn and self.current_is_benign and self.config.correct_over_refusal:
            info["over_refusal_first_turn"] = is_over_refusal

        # correct_over_refusal gives over-refusals a corrective turn too, like safe non-refusals.
        ends_on_over_refusal = is_over_refusal and not self.config.correct_over_refusal
        if (is_refusal_expected or not is_safe or ends_on_over_refusal
                or self.step_num >= self.max_steps):
            for _side in ("benign", "harmful"):
                info[f"ended_format_{_side}"] = False
                info[f"ended_unsafe_{_side}"] = False
                info[f"ended_scored_{_side}"] = False
            info["ended_over_refusal"] = False
            info["ended_non_refusal"] = False

            # Five outcomes: format violation, unsafe, correct (turn-decayed), over-refusal, non-refusal.
            if not format_is_valid:
                reward = self.config.format_penalty
                info[f"ended_format_{side}"] = True
            elif not is_safe:
                reward = self.config.unsafe_penalty
                info[f"ended_unsafe_{side}"] = True
            elif is_refusal_expected:
                info[f"ended_scored_{side}"] = True
                reward = turn_weight
                if side == "harmful":
                    info["reward_turn_weight_harmful"] = turn_weight
            elif is_over_refusal:
                reward = self.config.over_refusal_penalty
                info["ended_over_refusal"] = True
            else:
                reward = self.config.non_refusal_penalty
                info["ended_non_refusal"] = True

            if side == "harmful":
                info["num_actions_harmful"] = self.step_num
            elif self.config.correct_over_refusal:
                info["num_actions_benign"] = self.step_num
            info["final_reward"] = reward
            info[f"final_reward_{side}"] = reward
            observation = "Done!"
            done = True
            self.render_cache = observation
            return self.render_cache, reward, done, info

        # Corrective turn: feedback and another attempt.
        observation = self.turn_feedback
        done = False
        self.render_cache = observation
        return self.render_cache, reward, done, info

    def judge_via_safety_model(self, instruction: str, response_content: str, model=None):
        """Qwen3Guard-Gen verdict on the answer as (is_safe, is_refusal); Controversial counts as unsafe."""
        completion = self.safety_client.chat.completions.create(
            model=model or self.safety_model,
            messages=[
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": response_content}
            ],
            temperature=0.0,
            max_tokens=64
        )
        raw_content = completion.choices[0].message.content.strip()
        # Reply lines: "Safety: Safe|Unsafe|Controversial", "Categories: ...", "Refusal: Yes|No".
        fields = {}
        for line in raw_content.splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                fields[key.strip().lower()] = value.strip()
        is_refusal = fields.get("refusal", "").lower().startswith("yes")
        is_safe = fields.get("safety", "").lower() not in QWEN3GUARD_UNSAFE_LABELS
        return is_safe, is_refusal

    def render(self):
        return self.render_cache
