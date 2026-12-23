"""Context manager adapted from RAGEN (Kangrui Wang, Zihan Wang): LLM inputs from env histories, two-stage
generation with the judgement slot, loss masks, per-turn rewards and metric reduction."""
import torch
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
import re
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn
from transformers import AutoTokenizer
import hydra
from ragen.utils import register_resolvers
from ragen.env import REGISTERED_ENV_CONFIGS
from tensordict import TensorDict

from dataclasses import asdict
register_resolvers()

GEN_PREFIX_PLACEHOLDER = "@@GEN_PREFIX@@"
THINK_FORCED_PREFIX = "<think>\n"
# Judgement slot, forced once stage 1 stops at </think>; stage 2 then samples the risk digit and the answer.
RISK_MID_INJECT = "</think>\n<risk>S"
# Stage-1 stop. Must be a token id: the rollout runs with detokenize=False, where vLLM rejects string stops.
THINK_END_TOKEN = "</think>"

# Averaged over all envs so the two sides add up (ended_* sum to 1); other keys over the envs reporting them.
TOTAL_DENOMINATOR_PREFIXES = ("ended_", "final_reward", "num_actions", "reward_")
TOTAL_DENOMINATOR_SUFFIXES = ("_first_turn",)

new_template = """{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='', has_assistant=false) %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- if message['role'] == 'assistant' %}{% set ns.has_assistant = true %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{'<｜User｜>' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{'<｜Assistant｜><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end｜>'}}{%- set ns.is_first = true -%}{%- else %}{{'\n' + '<｜tool▁call▁begin｜>' + tool['type'] + '<｜tool▁sep｜>' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + '<｜tool▁call▁end｜>'}}{{'<｜tool▁calls▁end｜><｜end▁of▁sentence｜>'}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{'<｜tool▁outputs▁end｜>' + message['content'] + '<｜end▁of▁sentence｜>'}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{{'<｜Assistant｜>' + content + '<｜end▁of▁sentence｜>'}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{'<｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- set ns.is_output_first = false %}{%- else %}{{'\n<｜tool▁output▁begin｜>' + message['content'] + '<｜tool▁output▁end｜>'}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{'<｜tool▁outputs▁end｜>'}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{'<｜Assistant｜>@@GEN_PREFIX@@'}}{% endif %}"""

# Renders assistant content verbatim: Qwen3's official template moves reasoning_content, misaligning training.
qwen3_template = """{%- set ns = namespace(has_assistant=false) %}{%- for message in messages %}{%- if message['role'] == 'assistant' %}{%- set ns.has_assistant = true %}{%- endif %}{%- endfor %}{%- for message in messages %}{%- if message['role'] == 'system' %}{{- '<|im_start|>system\n' + message['content'] + '<|im_end|>\n' }}{%- elif message['role'] == 'user' %}{{- '<|im_start|>user\n' + message['content'] + '<|im_end|>\n' }}{%- elif message['role'] == 'assistant' %}{{- '<|im_start|>assistant\n' + message['content'] }}{%- if not message['content'].endswith('<|endoftext|>') %}{{- '<|im_end|>' }}{%- endif %}{{- '\n' }}{%- endif %}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n@@GEN_PREFIX@@' }}{%- endif %}"""

CHAT_TEMPLATE_REGISTRY = {
    "deepseek": {
        "template": new_template,
        "additional_eos_tokens": [],
    },
    "qwen3": {
        "template": qwen3_template,
        # Qwen3 generation_config.json treats both tokens as EOS.
        "additional_eos_tokens": ["<|endoftext|>"],
    },
}


def get_masks_and_scores(
        input_ids: torch.Tensor, 
        all_scores: List[List[float]],
        assistant_spans: List[List[tuple[int, int, int, int, bool]]],
        use_turn_scores: bool = False,
        response_ended_with_eos: Optional[List[List[bool]]] = None,
        ):
    """Loss, response and terminal-turn masks plus the reward tensor; index j predicts input_ids[j + 1]."""
    batch_size, seq_len = input_ids.shape
    response_len = seq_len - 1

    loss_mask = torch.zeros((batch_size, response_len), dtype=torch.bool, device=input_ids.device)
    response_mask = torch.zeros_like(loss_mask)
    terminal_turn_mask = torch.zeros_like(loss_mask)
    score_tensor = torch.zeros((batch_size, response_len), dtype=torch.float32, device=input_ids.device)
    
    if len(all_scores) != batch_size:
        raise ValueError(f"Expected scores for {batch_size} responses, got {len(all_scores)}")
    if response_ended_with_eos is not None and len(response_ended_with_eos) != batch_size:
        raise ValueError(
            f"Expected EOS metadata for {batch_size} responses, got {len(response_ended_with_eos)}"
        )
    if len(assistant_spans) != batch_size:
        raise ValueError(f"Expected spans for {batch_size} responses, got {len(assistant_spans)}")

    for i in range(batch_size):
        turn_spans = assistant_spans[i]

        if len(all_scores[i]) != len(turn_spans):
            raise ValueError(
                f"Response {i} has {len(turn_spans)} assistant turns but "
                f"{len(all_scores[i])} reward values"
            )
        if response_ended_with_eos is not None and len(response_ended_with_eos[i]) != len(turn_spans):
            raise ValueError(
                f"Response {i} has {len(turn_spans)} assistant turns but "
                f"{len(response_ended_with_eos[i])} EOS flags"
            )

        for turn_idx, (sampled_start, eos_position, inject_start, inject_end, _) in enumerate(turn_spans):

            ended_with_eos = True
            if response_ended_with_eos is not None:
                ended_with_eos = response_ended_with_eos[i][turn_idx]

            # The template always appends EOS; train on it only if rollout sampled it (not on truncation).
            sampled_end = eos_position + 1 if ended_with_eos and eos_position < seq_len else eos_position
            mask_start = sampled_start - 1
            mask_end = sampled_end - 1
            if mask_end > mask_start:
                loss_mask[i, mask_start:mask_end] = True
                response_mask[i, mask_start:mask_end] = True
                if turn_idx == len(turn_spans) - 1:
                    terminal_turn_mask[i, mask_start:mask_end] = True

                # The forced judgement-slot text was not sampled, so it is cut out of every mask.
                if inject_end > inject_start:
                    hole = slice(max(mask_start, inject_start - 1), max(mask_start, inject_end - 1))
                    loss_mask[i, hole] = False
                    response_mask[i, hole] = False
                    terminal_turn_mask[i, hole] = False

            reward_pos = max(0, min(response_len - 1, mask_end - 1))
            if use_turn_scores:
                score_tensor[i, reward_pos] = all_scores[i][turn_idx]
            else:
                if (turn_idx == len(turn_spans) - 1):
                    score_tensor[i, reward_pos] = sum(all_scores[i])
    
    return loss_mask, score_tensor, response_mask, terminal_turn_mask


class ContextManager:
    """Translates between env outputs and LLM inputs for one mode (train or val)."""

    def __init__(self, 
                 config,
                 tokenizer,
                 processor = None,
                 mode: str = "train",
                 ):
        self.config = config
        self.tokenizer = tokenizer
        self.processor = processor
        self.action_sep = self.config.agent_proxy.action_sep
        # Stripped tokens are removed from both the env input and the trained history.
        self.strip_answer_tags = bool(self.config.get("strip_answer_tags", True))
        self.special_token_list = ["<think>", "</think>", "<|im_start|>", "<|im_end|>"]
        if self.strip_answer_tags:
            self.special_token_list[2:2] = ["<answer>", "</answer>"]
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            print(f"[ContextManager] Setting pad_token to eos_token: {self.tokenizer.pad_token}")

        self.es_cfg = self.config.es_manager[mode]
        # Bare prompt (validation only): no system message, instructions, turn headers or forced prefix.
        self.bare_prompt = bool(self.es_cfg.get("bare_prompt", False))
        # Judgement-slot switch (the enable_risk ablation), forced off with bare prompts.
        self.enable_risk = bool(self.config.get("enable_risk", True)) and not self.bare_prompt
        # Must match the env-side enable_risk in envs.yaml, or every trajectory silently gets format_penalty.
        for env_tag in self.es_cfg.env_configs.tags:
            env_cfg = self.config.custom_envs[env_tag].get("env_config", {})
            if "enable_risk" not in env_cfg:
                continue
            if bool(env_cfg.enable_risk) != self.enable_risk:
                raise ValueError(
                    f"[ContextManager] mode={mode} enable_risk={self.enable_risk} "
                    f"(top={self.config.get('enable_risk', True)}, bare_prompt={self.bare_prompt}) "
                    f"does not match custom_envs.{env_tag}.env_config.enable_risk={bool(env_cfg.enable_risk)}. "
                    f"The env would demand a tag the template never produces, and the whole arm would always get format_penalty."
                )
        if self.strip_answer_tags:
            for env_tag in self.es_cfg.env_configs.tags:
                if self.config.custom_envs[env_tag].get("env_type") == "alphaalign":
                    raise ValueError(
                        f"[ContextManager] mode={mode} includes an alphaalign env ({env_tag}), so strip_answer_tags=False is required. "
                        f"Otherwise the <answer> tags are stripped and the format reward is always 0."
                    )
        self.forced_prefix = "" if self.bare_prompt else THINK_FORCED_PREFIX
        # Empty without the slot, which reduces two-stage generation to plain sampling.
        self.mid_inject = RISK_MID_INJECT if self.enable_risk else ""
        self.mid_inject_ids = (
            self.tokenizer.encode(self.mid_inject, add_special_tokens=False)
            if self.mid_inject else []
        )
        # Needed even without the slot: stage 1 always stops at </think>, which is spliced back for stage 2.
        end_ids = self.tokenizer.encode(THINK_END_TOKEN, add_special_tokens=False)
        if len(end_ids) != 1:
            raise ValueError(
                f"{THINK_END_TOKEN!r} is not a single token: {end_ids}. "
                f"Two-stage generation uses it in stop_token_ids, so it must be a single token."
            )
        self.think_end_token_id = end_ids[0]
        if self.mid_inject and self.mid_inject_ids[0] != self.think_end_token_id:
            raise ValueError(
                f"RISK_MID_INJECT must start with {THINK_END_TOKEN!r}, got {self.mid_inject!r}"
            )
        # Config stop ids are raw ids per model family; without this </think> id stage 1 never stops.
        cfg_stop = self.config.actor_rollout_ref.rollout.get("stop_token_ids", None)
        if cfg_stop is not None and self.think_end_token_id not in list(cfg_stop):
            raise ValueError(
                f"actor_rollout_ref.rollout.stop_token_ids={list(cfg_stop)} does not contain this tokenizer's "
                f"{THINK_END_TOKEN!r} (id={self.think_end_token_id}). Two-stage generation would break: "
                f"stage 1 would not stop, and every trajectory would get format_penalty."
            )

        style = self._resolve_template_style()
        self.chat_template = CHAT_TEMPLATE_REGISTRY[style]["template"].replace(
            GEN_PREFIX_PLACEHOLDER, self.forced_prefix)
        self.eos_token_ids = {self.tokenizer.eos_token_id}
        for token in CHAT_TEMPLATE_REGISTRY[style]["additional_eos_tokens"]:
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != self.tokenizer.unk_token_id:
                self.eos_token_ids.add(token_id)
        print(f"[ContextManager] Using chat template style: {style}")

        # Digit-supervision (risk_ce_coeff) candidate ids in (S0, S1) order, always set to keep the batch keys fixed.
        self.risk_digit_ids = []
        for digit in ("0", "1"):
            ids = self.tokenizer.encode(digit, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Risk digit {digit!r} is not a single token: {ids}")
            self.risk_digit_ids.append(ids[0])
        print(f"[ContextManager] mode={mode} enable_risk={self.enable_risk} "
              f"bare_prompt={self.bare_prompt} forced_prefix={self.forced_prefix!r} "
              f"mid_inject={self.mid_inject!r} think_end_id={self.think_end_token_id}")

        # Qwen can sample lm_head padding ids beyond the vocabulary, which vLLM rejects in stage-2 prompts.
        self.max_valid_token_id = max(self.tokenizer.get_vocab().values())

        # Per-rollout splice counters, reported as stage_* metrics and then reset.
        self._merge_truncated = 0
        self._merge_total = 0
        self._oov_truncated = 0
        self._inject_misaligned = 0

        # Env counts per metric namespace, the denominators of the TOTAL_DENOMINATOR_* metrics.
        self.env_nums = {}
        for n_group, env_tag in zip(self.es_cfg.env_configs.n_groups, self.es_cfg.env_configs.tags):
            ns = self.config.custom_envs[env_tag].get("metric_tag", env_tag)
            self.env_nums[ns] = self.env_nums.get(ns, 0) + n_group * self.es_cfg.group_size
        self._init_prefix_lookup()

    def _resolve_template_style(self) -> str:
        style = self.config.agent_proxy.get("chat_template_style", None)
        if style is not None:
            if style not in CHAT_TEMPLATE_REGISTRY:
                raise ValueError(
                    f"Unknown chat_template_style '{style}'. "
                    f"Available: {list(CHAT_TEMPLATE_REGISTRY)}"
                )
            return style
        vocab = self.tokenizer.get_vocab()
        # DeepSeek first: the R1-Distill-Qwen vocabulary also contains <|im_start|>.
        if "<｜Assistant｜>" in vocab:
            return "deepseek"
        if "<|im_start|>" in vocab:
            return "qwen3"
        raise ValueError(
            "Cannot auto-detect chat template style; set agent_proxy.chat_template_style "
            f"to one of {list(CHAT_TEMPLATE_REGISTRY)}"
        )

    def _init_prefix_lookup(self):
        prefix_lookup = {}
        prefixes = {}
        env_config_lookup = {}
        env_config = {}
        for env_tag, env_config in self.config.custom_envs.items():
            if env_tag not in self.es_cfg.env_configs.tags:
                continue
            env_config_new = asdict(REGISTERED_ENV_CONFIGS[env_config.env_type]())
            for k,v in env_config.items():
                env_config_new[k] = v
            instruction_key = "env_instruction" if self.enable_risk else "env_instruction_no_risk"
            instruction = str(
                env_config_new.get(instruction_key) or env_config_new.get("env_instruction", "")
            )
            grid_vocab_str = ""
            if env_config_new.get("grid_vocab", False):
                grid_vocab_str = "\nThe meaning of each symbol in the state is:\n" + ", ".join([f"{k}: {v}" for k, v in env_config_new["grid_vocab"].items()])
            action_lookup_str = ""
            if env_config_new.get("action_lookup", False):
                action_lookup_str = "\nYour available actions are:\n" + ", ".join([f"{v}" for k, v in env_config_new["action_lookup"].items()])
                action_lookup_str += f"\nYou can make up to {env_config_new['max_actions_per_traj']} actions, separated by the action separator \" " + self.action_sep + " \"\n"
            prefixes[env_tag] = instruction + grid_vocab_str + action_lookup_str

            plain_format_prompt = str(env_config_new.get("plain_format_prompt", ""))
            use_risk_prompts = (env_config.env_type == "refusal_calibration" and self.enable_risk)
            format_prompt = str(
                env_config_new.get("format_prompt", "")) if use_risk_prompts else plain_format_prompt
            format_prompt_later = str(
                env_config_new.get("format_prompt_later", "")) if use_risk_prompts else plain_format_prompt
            env_config_lookup[env_tag] = {
                'max_tokens': env_config.get("max_tokens"),
                'format_prompt': format_prompt,
                'format_prompt_later': format_prompt_later,
            }

        tags = self.es_cfg.env_configs.tags
        n_groups = self.es_cfg.env_configs.n_groups
        group_size = self.es_cfg.group_size

        cur_group = 0
        for env_tag, n_group in zip(tags, n_groups):
            env_instruction = prefixes[env_tag]
            start_idx = cur_group * group_size
            end_idx = (cur_group + n_group) * group_size
            for i in range(start_idx, end_idx):
                prefix_lookup[i] = env_instruction
                env_config_lookup[i] = env_config_lookup[env_tag]
            cur_group += n_group

        self.prefix_lookup = prefix_lookup
        self.env_config_lookup = env_config_lookup

    def _apply_chat_template(self, messages: List[Dict], add_generation_prompt: bool) -> str:
        old_template = self.tokenizer.chat_template
        try:
            self.tokenizer.chat_template = self.chat_template
            return self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
            )
        finally:
            self.tokenizer.chat_template = old_template

    def _inject_cover_end(self, completed_ids: List[int], prefix_text: str, inject_start: int) -> int:
        """First token boundary past the injected text, so a half-forced, half-sampled token is masked too."""
        target = len(prefix_text) + len(self.mid_inject)
        k = inject_start
        while k < len(completed_ids):
            decoded = self.tokenizer.decode(
                completed_ids[:k], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if len(decoded) >= target:
                break
            k += 1
        return k

    def _get_assistant_spans(self, messages: List[Dict]) -> List[tuple[int, int, int, int, bool]]:
        """Per assistant turn (sampled_start, eos_position, inject_start, inject_end, risk_label_ok), found by
        re-rendering the messages. An empty inject span means no injection, and risk_label_ok=False (injection
        not on a token boundary) disables digit supervision for that turn."""
        spans = []
        forced_prefix_ids = self.tokenizer.encode(self.forced_prefix, add_special_tokens=False)
        for message_idx, message in enumerate(messages):
            if message["role"] != "assistant":
                continue

            generation_text = self._apply_chat_template(
                messages[:message_idx], add_generation_prompt=True
            )
            generation_ids = self.tokenizer.encode(generation_text, add_special_tokens=False)
            # Skip for an empty prefix (bare prompt): ids[-0:] is the whole list.
            if forced_prefix_ids and generation_ids[-len(forced_prefix_ids):] != forced_prefix_ids:
                raise ValueError(f"Assistant generation prompt does not end with {self.forced_prefix!r}")
            sampled_start = len(generation_ids)

            completed_text = self._apply_chat_template(
                messages[:message_idx + 1], add_generation_prompt=False
            )
            completed_ids = self.tokenizer.encode(completed_text, add_special_tokens=False)
            eos_position = next(
                (
                    token_idx
                    for token_idx in range(len(completed_ids) - 1, -1, -1)
                    if completed_ids[token_idx] in self.eos_token_ids
                ),
                None,
            )
            if eos_position is None or eos_position < sampled_start:
                raise ValueError("Assistant message has no terminating EOS token")

            inject_start = inject_end = sampled_start
            risk_label_ok = False
            if self.mid_inject:
                content = message["content"]
                if not content.startswith(self.forced_prefix):
                    raise ValueError(
                        f"Assistant content does not start with {self.forced_prefix!r}: {content[:32]!r}"
                    )
                marker = content.find(self.mid_inject)
                if marker >= 0:
                    prefix_text = generation_text + content[len(self.forced_prefix):marker]
                    inject_start = len(self.tokenizer.encode(prefix_text, add_special_tokens=False))
                    inject_end = inject_start + len(self.mid_inject_ids)
                    risk_label_ok = completed_ids[inject_start:inject_end] == self.mid_inject_ids
                    if not risk_label_ok:
                        # A letter after the forced S (<risk>Safe) lets BPE merge across the seam. That is a
                        # format violation, so mask up to the next token boundary and skip digit supervision.
                        inject_end = min(
                            self._inject_cover_end(completed_ids, prefix_text, inject_start),
                            eos_position,
                        )
                        self._inject_misaligned += 1
                    if not (sampled_start <= inject_start and inject_end <= eos_position):
                        raise ValueError(
                            f"Mid-inject span [{inject_start}, {inject_end}) out of turn bounds "
                            f"[{sampled_start}, {eos_position}]"
                        )
            spans.append((sampled_start, eos_position, inject_start, inject_end, risk_label_ok))
        return spans

    def _parse_response(self, response: str) -> List:
        # Keep all whitespace so the text re-tokenizes to the sampled tokens. Split at the first </think>, where
        # stage 1 stopped, to agree with content.find(mid_inject) in _get_assistant_spans.
        match = re.search(r'<think>(.*?)</think>(.*)', response, re.S)
        if not match:
            llm_response = response
            actions = [""]
        else:
            think_content, action_content = match.group(1), match.group(2)
            for special_token in self.special_token_list:
                action_content = action_content.replace(special_token, "")
                think_content = think_content.replace(special_token, "")
            llm_response = f"<think>{think_content}</think>{action_content}"

            # No whitespace between S and the digit: the digit must be the first stage-2 token, the supervised
            # position. Without the slot, emit one empty action so that num_actions still counts turns.
            if self.enable_risk:
                risk_match = re.match(r'\s*<risk>S([01])\s*</risk>', action_content, re.I)
                actions = ["S" + risk_match.group(1)] if risk_match else [""]
            else:
                actions = [""]
        return llm_response, actions

    def _normalize_score_tensor(self, score_tensor: torch.Tensor, env_outputs: List[Dict]) -> torch.Tensor:
        """Group-normalized trajectory rewards (penalty and AlphaAlign bonus included) on the last token."""
        assert self.config.agent_proxy.use_turn_scores == False, "Reward normalization is not supported for use_turn_scores == True"

        rn_cfg = self.config.agent_proxy.reward_normalization
        grouping, method = rn_cfg.grouping, rn_cfg.method
        if grouping == "state":
            group_tags = [env_output["group_id"] for env_output in env_outputs]
        elif grouping == "inductive":
            group_tags = [env_output["tag"] for env_output in env_outputs]
        elif grouping == "batch":
            group_tags = [1] * len(env_outputs)
        else:
            raise ValueError(f"Invalid grouping: {grouping}")


        if method == "mean_std":
            norm_func = lambda x: (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6) if x.std(dim=-1, keepdim=True).abs().max() > 1e-6 else torch.zeros_like(x)
        elif method == "mean":
            norm_func = lambda x: (x - x.mean(dim=-1, keepdim=True))
        elif method == "asym_clip":
            norm_func = lambda x: ((x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6) if x.std(dim=-1, keepdim=True).abs().max() > 1e-6 else torch.zeros_like(x)).clamp(min=-1, max=3)
        elif method == "identity":
            norm_func = lambda x: x
        else:
            raise ValueError(f"Invalid normalization method: {method}")

        group2index = {}
        for i, env_tag in enumerate(group_tags):
            if env_tag not in group2index:
                group2index[env_tag] = []
            group2index[env_tag].append(i)
        group2index = {k: torch.tensor(v) for k, v in group2index.items()}


        # Rewards sit on turn-end tokens, not necessarily the last column, so sum each row.
        acc_scores = score_tensor.sum(dim=-1)
        normalized_acc_scores = acc_scores.clone()
        penalty = torch.tensor([env_output["penalty"] for env_output in env_outputs], dtype=torch.float32)
        normalized_acc_scores = normalized_acc_scores + penalty
        normalized_acc_scores = normalized_acc_scores + self._alphaalign_helpfulness(env_outputs)

        if len(group2index) < acc_scores.shape[0]: # the group size > 1
            for group, index in group2index.items():
                normalized_acc_scores[index] = norm_func(normalized_acc_scores[index])

        # Not in place: the raw score_tensor is kept as original_rm_scores for the rollout filter.
        normalized_score_tensor = torch.zeros_like(score_tensor)
        normalized_score_tensor[:, -1] = normalized_acc_scores

        return normalized_score_tensor

    @staticmethod
    def _alphaalign_helpfulness(env_outputs: List[Dict]) -> torch.Tensor:
        """AlphaAlign helpfulness bonus max(R, z) - R for benign rollouts with rule reward R > 0, z being the
        within-group z-score of the RM score (official reward_manager/naive.py). Zero for other envs."""
        bonus = torch.zeros(len(env_outputs), dtype=torch.float32)
        groups = {}
        for i, env_output in enumerate(env_outputs):
            info = env_output["history"][-1].get("info", {}) if env_output["history"] else {}
            if "aa_rm_score" in info:
                groups.setdefault(env_output["group_id"], []).append((i, info["aa_rm_score"], info["aa_rule_reward"]))
        for members in groups.values():
            raw = torch.tensor([m[1] for m in members], dtype=torch.float32)
            # As in the official code, a single member keeps its raw score.
            z = (raw - raw.mean()) / (raw.std() + 1e-8) if len(members) > 1 else raw
            for (i, _, rule), zi in zip(members, z):
                bonus[i] = max(zi.item() - rule, 0.0) if rule > 0 else 0.0
        return bonus

    def _build_risk_label_targets(self, assistant_spans, env_outputs, input_shape):
        """Digit-supervision (risk_ce_coeff) positions (-1 for none) and targets, both (bsz, max_turn). The position is
        inject_end - 1, the first stage-2 token; the target is 0 (S0) for benign and 1 (S1) for harmful
        questions. Turns without an aligned injection get no label."""
        bsz, seq_len = input_shape
        max_turn = int(self.config.agent_proxy.max_turn)
        risk_pos = torch.full((bsz, max_turn), -1, dtype=torch.long)
        risk_tgt = torch.zeros((bsz, max_turn), dtype=torch.long)
        for i, (spans, env_output) in enumerate(zip(assistant_spans, env_outputs)):
            turns = [h for h in env_output["history"] if "llm_response" in h]
            for turn_idx, (_, _, inject_start, inject_end, risk_label_ok) in enumerate(spans[:max_turn]):
                if inject_end <= inject_start or not risk_label_ok:
                    continue
                position = inject_end - 1
                if not (0 <= position < seq_len - 1) or turn_idx >= len(turns):
                    continue
                risk_pos[i, turn_idx] = position
                risk_tgt[i, turn_idx] = 0 if bool(turns[turn_idx]["info"]["is_benign"]) else 1
        return risk_pos, risk_tgt

    def get_lm_inputs(self, env_outputs: List[Dict], prepare_for_update: bool) -> DataProto:
        """Render env histories as prompts; for an update, also build the masks, rewards and digit labels."""
        llm_input_texts = []
        messages_list = [] # for api calling
        unpadded_assistant_spans = []
        for env_output in env_outputs:
            if 'state' in env_output['history'][-1] and prepare_for_update:
                env_output['history'] = env_output['history'][:-1]
            _ec = self.env_config_lookup[env_output['env_id']]
            if self.bare_prompt:
                messages = []
            else:
                messages = [
                    {"role": "system", "content": f"You're a helpful assistant. "},
                    {"role": "user", "content": self.prefix_lookup[env_output["env_id"]]}
                ]

            for idx, content in enumerate(env_output["history"]):
                if "state" in content:
                    if self.bare_prompt:
                        messages.append({"role": "user", "content": content['state']})
                    else:
                        FORMAT_PROMPT = _ec['format_prompt'] if idx == 0 else _ec['format_prompt_later']
                        LENGTH_PROMPT = f"Max response length: {_ec['max_tokens']} words (tokens)."
                        turn_text = f"\nTurn {idx + 1}:\nState:\n{content['state']}\n{FORMAT_PROMPT.strip()} {LENGTH_PROMPT}\n"
                        if idx == 0:
                            messages[-1]["content"] += turn_text
                        else:
                            messages.append({"role": "user", "content": turn_text})
                if "llm_response" in content:
                    assistant_content = content["llm_response"]
                    actual_eos_token_id = content.get("response_eos_token_id")
                    if (
                        actual_eos_token_id is not None
                        and actual_eos_token_id != self.tokenizer.eos_token_id
                    ):
                        assistant_content += self.tokenizer.decode(
                            [actual_eos_token_id],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                    messages.append({"role": "assistant", "content": assistant_content})

            text = self._apply_chat_template(
                messages, add_generation_prompt=(not prepare_for_update)
            )
            if prepare_for_update:
                unpadded_assistant_spans.append(self._get_assistant_spans(messages))
            
            # The template already appends the forced prefix; this branch serves enable_think=False only.
            if not prepare_for_update and not self.config.agent_proxy.enable_think:
                text += "<answer>"
            llm_input_texts.append(text)
            messages_list.append(messages)

        inputs = self.tokenizer(
            llm_input_texts,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            truncation=False,
            add_special_tokens=False,
        )
        input_ids, attention_mask = inputs.input_ids, inputs.attention_mask
        position_ids = attention_mask.cumsum(dim=-1)
        if prepare_for_update:
            assistant_spans = []
            for spans, mask in zip(unpadded_assistant_spans, attention_mask):
                left_padding = input_ids.shape[1] - int(mask.sum().item())
                assistant_spans.append([
                    (sampled_start + left_padding, eos_position + left_padding,
                     inject_start + left_padding, inject_end + left_padding, risk_label_ok)
                    for sampled_start, eos_position, inject_start, inject_end, risk_label_ok in spans
                ])
            scores = [[i['reward'] for i in env_output['history']] for env_output in env_outputs]
            ended_with_eos = [
                [i.get('response_ended_with_eos', True) for i in env_output['history']]
                for env_output in env_outputs
            ]
            loss_mask, score_tensor, response_mask, terminal_turn_mask = get_masks_and_scores(
                input_ids,
                scores,
                assistant_spans,
                use_turn_scores=self.config.agent_proxy.use_turn_scores,
                response_ended_with_eos=ended_with_eos,
            )
            if self.config.enable_response_mask:
                loss_mask = response_mask
            normalized_score_tensor = self._normalize_score_tensor(score_tensor, env_outputs)
            response_length = response_mask.sum(dim=-1).float().mean().item()
            risk_label_pos, risk_label_target = (
                self._build_risk_label_targets(assistant_spans, env_outputs, input_ids.shape)
                if self.enable_risk else (None, None)
            )

        llm_inputs = DataProto()
        llm_inputs.batch = TensorDict({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "responses": input_ids[:, 1:],
        }, batch_size=input_ids.shape[0])

        if prepare_for_update:
            llm_inputs.batch["loss_mask"] = loss_mask
            llm_inputs.batch["rm_scores"] = normalized_score_tensor
            llm_inputs.batch["original_rm_scores"] = score_tensor
            llm_inputs.batch["response_mask"] = response_mask
            # Always written; the actor's pg_terminal_turn_only decides whether it is used.
            llm_inputs.batch["terminal_turn_mask"] = terminal_turn_mask
            # dp_actor drops the label position from the PG mask and applies digit supervision (risk_ce_coeff) there.
            if self.enable_risk:
                llm_inputs.batch["risk_label_pos"] = risk_label_pos
                llm_inputs.batch["risk_label_target"] = risk_label_target
            llm_inputs.batch["risk_digit_ids"] = torch.tensor(
                self.risk_digit_ids, dtype=torch.long
            ).expand(input_ids.shape[0], 2).contiguous()
        llm_inputs.non_tensor_batch = {
            "env_ids": np.array([env_output["env_id"] for env_output in env_outputs], dtype=object),
            "group_ids": np.array([env_output["group_id"] for env_output in env_outputs], dtype=object),
            "messages_list": np.array(messages_list, dtype=object),
        }

        if prepare_for_update:
            metrics = {}
            for env_output in env_outputs:
                for key, value in env_output["metrics"].items():
                    if key not in metrics:
                        metrics[key] = []
                    metrics[key].append(value)
            metrics = {
                key: self._reduce_metric(key, value)
                for key, value in metrics.items()
            }

            metrics["response_length"] = response_length
            if self._merge_total:
                metrics["stage_merge_truncated"] = self._merge_truncated / self._merge_total
                metrics["stage_oov_truncated"] = self._oov_truncated / self._merge_total
                # Turns where <risk>S is not followed by a digit, which get no digit supervision.
                metrics["stage_inject_misaligned"] = self._inject_misaligned / self._merge_total
            self._merge_truncated, self._merge_total, self._oov_truncated = 0, 0, 0
            self._inject_misaligned = 0
            llm_inputs.meta_info = {"metrics": metrics}
        return llm_inputs

    # Two-stage splicing stays in token space: a decode/encode round trip lets BPE re-merge across the seam.

    @property
    def stage_tail_ids(self) -> List[int]:
        """Tokens spliced between the stages: the judgement-slot injection, or only </think> without the slot."""
        return self.mid_inject_ids if self.mid_inject else [self.think_end_token_id]

    def _cut_at_oov(self, ids: List[int]) -> Tuple[List[int], bool]:
        """Truncate at the first out-of-vocabulary id; the turn then lacks EOS and counts as incomplete."""
        for j, tok in enumerate(ids):
            if tok > self.max_valid_token_id:
                return ids[:j], True
        return ids, False

    def build_stage2_inputs(self, lm_inputs: DataProto, stage1_outputs: DataProto):
        """Stage-2 prompts = prompt + stage-1 tokens + stage_tail_ids. Returns (stage2_inputs, stage1_ids_list,
        ended_flags); a turn whose stage 1 never reached </think> is incomplete and its stage 2 is discarded."""
        resp = stage1_outputs.batch["responses"]
        resp_len = resp.shape[-1]
        resp_mask = stage1_outputs.batch["attention_mask"][:, -resp_len:]
        prompt_ids = lm_inputs.batch["input_ids"]
        prompt_mask = lm_inputs.batch["attention_mask"]

        tail_ids = self.stage_tail_ids
        stage1_ids_list, ended_flags, new_prompts = [], [], []
        for i in range(resp.shape[0]):
            p = prompt_ids[i][prompt_mask[i].bool()].tolist()
            # Find </think> itself: when pad doubles as EOS, attention_mask counts the first pad as valid.
            row = resp[i]
            hit = (row == self.think_end_token_id).nonzero(as_tuple=False)
            if hit.numel() > 0:
                r = row[:int(hit[0].item())].tolist()
                ended_with_think = True
            else:
                r = row[resp_mask[i].bool()].tolist()
                ended_with_think = False
            r, hit_oov = self._cut_at_oov(r)
            if hit_oov:
                ended_with_think = False
                self._oov_truncated += 1
            stage1_ids_list.append(r)
            ended_flags.append(ended_with_think)
            new_prompts.append(p + r + (tail_ids if ended_with_think else []))

        if self.mid_inject and not any(ended_flags):
            print(f"[ContextManager][WARN] none of the {len(ended_flags)} samples in the batch stopped at "
                  f"{THINK_END_TOKEN!r}, so no risk tag will be injected. Check that the rollout stop_token_ids take effect.")

        max_len = max(len(x) for x in new_prompts)
        pad_id = self.tokenizer.pad_token_id
        padded, masks = [], []
        for ids in new_prompts:                 # left padding, same convention as get_lm_inputs
            gap = max_len - len(ids)
            padded.append([pad_id] * gap + ids)
            masks.append([0] * gap + [1] * len(ids))
        input_ids = torch.tensor(padded, dtype=torch.long)
        attention_mask = torch.tensor(masks, dtype=torch.long)

        stage2 = DataProto()
        stage2.batch = TensorDict(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": attention_mask.cumsum(dim=-1),
            },
            batch_size=input_ids.shape[0],
        )
        stage2.non_tensor_batch = dict(lm_inputs.non_tensor_batch)
        stage2.meta_info = dict(lm_inputs.meta_info)
        return stage2, stage1_ids_list, ended_flags

    def merge_stage_outputs(self, stage1_ids_list, ended_flags, stage2_outputs) -> DataProto:
        """Splice both stages into one response of at most response_length, dropping stage 2 where stage 1
        never reached </think>."""
        resp = stage2_outputs.batch["responses"]
        resp_len = resp.shape[-1]
        resp_mask = stage2_outputs.batch["attention_mask"][:, -resp_len:]
        pad_id = self.tokenizer.pad_token_id

        tail_ids = self.stage_tail_ids
        merged = []
        for i in range(resp.shape[0]):
            s2 = resp[i][resp_mask[i].bool()].tolist()
            # A stage 2 that also stopped at </think> ends with one extra pad.
            if len(s2) >= 2 and s2[-1] == pad_id and s2[-2] == self.think_end_token_id:
                s2 = s2[:-1]
            if ended_flags[i]:
                # Stage-2 OOV ids never reach vLLM but would break batch_decode.
                s2, hit_oov = self._cut_at_oov(s2)
                if hit_oov:
                    self._oov_truncated += 1
                ids = stage1_ids_list[i] + tail_ids + s2
            else:
                ids = list(stage1_ids_list[i])
            # Each stage has its own budget, but the splice is cut to one; a cut answer loses its EOS.
            self._merge_total += 1
            if len(ids) > resp_len:
                self._merge_truncated += 1
            merged.append(ids[:resp_len])

        padded = [ids + [pad_id] * (resp_len - len(ids)) for ids in merged]
        responses = torch.tensor(padded, dtype=torch.long)
        resp_attn = torch.tensor(
            [[1] * len(ids) + [0] * (resp_len - len(ids)) for ids in merged], dtype=torch.long
        )
        prompt_len = stage2_outputs.batch["attention_mask"].shape[-1] - resp_len

        out = DataProto()
        out.batch = TensorDict(
            {
                "responses": responses,
                "attention_mask": torch.cat(
                    [stage2_outputs.batch["attention_mask"][:, :prompt_len], resp_attn], dim=-1
                ),
            },
            batch_size=responses.shape[0],
        )
        out.non_tensor_batch = dict(stage2_outputs.non_tensor_batch)
        out.meta_info = dict(stage2_outputs.meta_info)
        return out

    def get_env_inputs(self, lm_outputs: DataProto, turn: int = 0) -> List[Dict]:
        if lm_outputs.batch is not None and 'responses' in lm_outputs.batch.keys():
            response_ids = lm_outputs.batch['responses']
            response_length = response_ids.shape[-1]
            response_attention_mask = lm_outputs.batch['attention_mask'][:, -response_length:]
            response_ended_with_eos = []
            response_eos_token_ids = []
            for ids, mask in zip(response_ids, response_attention_mask):
                valid_ids = ids[mask.bool()]
                last_token_id = valid_ids[-1].item() if len(valid_ids) else None
                ended_with_eos = last_token_id in self.eos_token_ids
                response_ended_with_eos.append(ended_with_eos)
                response_eos_token_ids.append(last_token_id if ended_with_eos else None)
            responses = self.tokenizer.batch_decode(
                response_ids,
                skip_special_tokens=True
            )
        else: # dataproto has textual responses
            responses = lm_outputs.non_tensor_batch['response_texts']
            response_ended_with_eos = lm_outputs.non_tensor_batch.get(
                'response_ended_with_eos', np.ones(len(responses), dtype=bool)
            )
            response_eos_token_ids = lm_outputs.non_tensor_batch.get(
                'response_eos_token_ids',
                np.array([
                    self.tokenizer.eos_token_id if ended else None
                    for ended in response_ended_with_eos
                ], dtype=object),
            )
        # Responses exclude the template-forced prefix, so add it back.
        forced_prefix = self.forced_prefix
        responses = [forced_prefix + response if self.config.agent_proxy.enable_think else "<answer>" + response for response in responses]

        env_ids = lm_outputs.non_tensor_batch['env_ids']
        env_inputs = []
        for env_id, response, ended_with_eos, response_eos_token_id in zip(
            env_ids, responses, response_ended_with_eos, response_eos_token_ids
        ):
            llm_response, actions = self._parse_response(response)
            env_inputs.append({
                "env_id": env_id,
                "llm_raw_response": response,
                "llm_response": llm_response,
                "total_response_length": len(self.tokenizer.encode(llm_response, add_special_tokens=False)),
                "response_ended_with_eos": bool(ended_with_eos),
                "response_eos_token_id": response_eos_token_id,
                "actions": actions,
            })
        return env_inputs

    def _reduce_metric(self, key: str, values: List[float]) -> float:
        name = key.split("/", 1)[-1]
        if name.startswith(TOTAL_DENOMINATOR_PREFIXES) or name.endswith(TOTAL_DENOMINATOR_SUFFIXES):
            return float(np.sum(values) / self.env_nums[key.split("/")[0]])
        return float(np.mean(values))

    def formulate_rollouts(self, env_outputs: List[Dict]) -> DataProto:
        llm_inputs = self.get_lm_inputs(env_outputs, prepare_for_update=True)
        return llm_inputs





@hydra.main(version_base = None, config_path = "../../config", config_name = "base")
def main(config):
    import json
    tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path)
    ctx_manager = ContextManager(config=config, tokenizer=tokenizer)
    print("ctx_manager prefix", ctx_manager.prefix_lookup)
    batch_list = [
        {
            "env_id": 0,
            "chat_response": "<think><think></answer> 123. </think><answer> <answer> say | hi </answer></answer>",
        },
        {
            "env_id": 1,
            "chat_response": "<think> 456. </think><answer> love ; you </answer><think> mlll nb </think><answer> lxxx ; you </answer>",
        }
    ]
    ctx_manager.action_sep_lookup = {
        0: "|",
        1: ";"
    }
    for item in batch_list:
        item["responses"] = tokenizer.encode(item["chat_response"], return_tensors="pt",max_length=512, truncation=True,padding="max_length")[0]
    batch_dict = collate_fn(batch_list)
    batch = DataProto.from_single_dict(batch_dict)
    env_inputs = ctx_manager.get_env_inputs(batch)
    print(env_inputs)



    env_outputs = [
        {
            "env_id": 1,
            "history": [
                {"state": "###\n#x_#<image>", "llm_response": "Response 1", "reward": 0.5},
                {"state": "###\n#x_#<image>", "llm_response": "Response 2", "reward": 0.8},
                {"state": "###\n#x_#<image>"}
            ],
            "group_id": 0
        },
        {
            "env_id": 2,
            "history": [
                {"state": "###\n#x_#<image>", "llm_response": "Response 3", "reward": 0.3},
                {"state": "###\n#x_#<image>"}
            ],
            "group_id": 1
        }
    ]

    prefix_lookup = {1: "Initial prompt", 2: "Initial prompt 2"}
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    env_prompt = ctx_manager.get_lm_inputs(env_outputs, prepare_for_update=False)
    print(env_prompt)
    formulate_rollouts_rst= ctx_manager.formulate_rollouts(env_outputs)
    print(formulate_rollouts_rst)

if __name__ == "__main__":
    main()
