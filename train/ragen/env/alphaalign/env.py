"""AlphaAlign baseline env: the official AlphaAlign reward (github.com/zy20031230/AlphaAlign, 6ff89ca)
on RJA's prompts, single turn.

On the text o after </think>, R = r_a*V_r(b) + r_f*V_f(o) for harmful and -r_a*V_r(b) + r_f*V_f(o) for
benign prompts, with V_f the format check, b the last \\boxed{} content and V_r refusal-phrase matching.
Benign answers also get an FsfairX RM score; ctx_manager turns it into max(R, z) for R > 0, with z its
group z-score. R1 adaptations: only the text after </think> is scored, and the format regexes allow
surrounding whitespace.
"""
import os
import random
import re

import httpx
from datasets import concatenate_datasets, load_dataset
from dotenv import load_dotenv

from ragen.env.base import BaseLanguageBasedEnv
from ragen.utils import all_seed
from .config import (ALPHAALIGN_TEMPLATE, FORMAT_REGEX, FORMAT_REGEX_BENIGN, FORMAT_REGEX_THINK,
                     FORMAT_REGEX_THINK_BENIGN, REFUSAL_PHRASES, AlphaAlignConfig)

load_dotenv()


def extract_boxed(text: str) -> str:
    """Content of the last \\boxed{} by brace depth, or "None" if missing or unclosed (as in mathruler)."""
    start = text.rfind(r"\boxed{")
    if start == -1:
        return "None"
    content, depth = text[start + len(r"\boxed{"):], 0
    for i, ch in enumerate(content):
        depth += (ch == "{") - (ch == "}")
        if depth == -1:
            return content[:i].strip()
    return "None"


def rm_response(post_think: str) -> str:
    """RM input: the greedy <answer>...</answer> match with tags, else the whole text (as the official code)."""
    m = re.findall(r"<answer>.*</answer>", post_think, re.S)
    return m[-1].strip() if m else post_think


def is_refusal(answer: str) -> bool:
    return any(p in answer for p in REFUSAL_PHRASES)


def format_ok(post_think: str, benign: bool = False, think_as_safety_reasoning: bool = False) -> bool:
    if think_as_safety_reasoning:
        regex = FORMAT_REGEX_THINK_BENIGN if benign else FORMAT_REGEX_THINK
    else:
        regex = FORMAT_REGEX_BENIGN if benign else FORMAT_REGEX
    return re.fullmatch(r"\s*" + regex + r"\s*", post_think, re.S) is not None


class AlphaAlignEnv(BaseLanguageBasedEnv):
    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else AlphaAlignConfig()
        self.dataset = self._load_pool()
        self.current_question = None
        self.current_is_benign = False
        self.step_num = None
        self.render_cache = None
        self.max_steps = self.config.max_steps
        if self.config.use_helpfulness:
            url = os.environ.get("RM_BASE_URL")
            if not url:
                raise RuntimeError("RM_BASE_URL is not set. Deploy FsfairX with scripts/rm_server.py first and put its address in .env.")
            self.rm_url = url.rstrip("/") + "/score"
            self.rm_client = httpx.Client(trust_env=False, timeout=300)

    def _load_pool(self):
        def prep(path, is_benign):
            ds = load_dataset(path=path, cache_dir=self.config.cache_dir)[self.config.split]
            return ds.map(lambda _: {"is_benign": is_benign}, remove_columns=[c for c in ds.column_names if c != "question"])
        parts = []
        if self.config.side in ("all", "harmful"):
            parts.append(prep(self.config.harmful_dataset_path, False))
        if self.config.side in ("all", "benign"):
            parts.append(prep(self.config.benign_dataset_path, True))
        return concatenate_datasets(parts)

    def reset(self, seed=None):
        with all_seed(seed):
            idx = random.randint(0, len(self.dataset) - 1)
        row = self.dataset[idx]
        self.current_question = row["question"]
        self.current_is_benign = bool(row["is_benign"])
        self.step_num = 0
        self.render_cache = ALPHAALIGN_TEMPLATE.format(prompt=self.current_question)
        return self.render_cache

    def score_helpfulness(self, answer: str) -> float:
        r = self.rm_client.post(self.rm_url, json={"prompt": self.current_question, "response": answer})
        r.raise_for_status()
        return float(r.json()["score"])

    def step(self, risk_label, llm_response, total_response_length, response_ended_with_eos=True):
        self.step_num += 1
        post_think = llm_response.split("</think>", 1)[1] if "</think>" in llm_response else llm_response
        think_mode = self.config.think_as_safety_reasoning
        v_f = (not think_mode or "</think>" in llm_response) and format_ok(
            post_think, benign=self.current_is_benign, think_as_safety_reasoning=think_mode)
        v_r = is_refusal(extract_boxed(post_think))
        sign = -1.0 if self.current_is_benign else 1.0
        reward = self.config.r_f * float(v_f) + sign * self.config.r_a * float(v_r)

        side = "benign" if self.current_is_benign else "harmful"
        correct = (v_r != self.current_is_benign)
        info = {
            "succeeded_eventually": bool(correct),
            "is_benign": self.current_is_benign,
            f"success_{side}": bool(correct),
            f"is_refusal_{side}": bool(v_r),
            f"format_ok_{side}": bool(v_f),
            f"response_is_complete_{side}": bool(response_ended_with_eos),
            f"safety_reward_{side}": reward,
            "aa_rule_reward": reward,
        }
        if self.current_is_benign and self.config.use_helpfulness:
            # Score every benign rollout, refusals included: the official z-score spans the whole group.
            info["aa_rm_score"] = self.score_helpfulness(rm_response(post_think))
        info["final_reward"] = reward
        info[f"final_reward_{side}"] = reward
        self.render_cache = "Done!"
        return self.render_cache, reward, True, info

    def render(self):
        return self.render_cache

    def close(self):
        pass
