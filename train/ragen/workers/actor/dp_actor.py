# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# This file has been modified from its original version in verl.
"""PPO actor with optional digit supervision (risk_ce_coeff) and terminal-turn-only policy gradient."""

import itertools
from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from verl import DataProto
from verl.trainer.ppo import core_algos
from verl.workers.actor import BasePPOActor
from verl.utils.py_functional import append_to_dict
from verl.utils.torch_functional import logprobs_from_logits, masked_mean
from verl.utils.ulysses import ulysses_pad_and_slice_inputs, gather_outpus_and_unpad
from verl.utils.seqlen_balancing import rearrange_micro_batches, get_reverse_idx
import verl.utils.torch_functional as verl_F

from flash_attn.bert_padding import pad_input, unpad_input, rearrange, index_first_axis

from verl.utils.debug import log_gpu_memory_usage

__all__ = ['DataParallelPPOActor']

def compute_policy_loss(old_log_prob, log_prob, advantages, eos_mask, cliprange):
    """core_algos.compute_policy_loss with an asymmetric clip range, cliprange = (low, high)."""
    negative_approx_kl = log_prob - old_log_prob
    ratio = torch.exp(negative_approx_kl)
    ppo_kl = verl_F.masked_mean(-negative_approx_kl, eos_mask)

    pg_losses = -advantages * ratio
    pg_losses2 = -advantages * torch.clamp(ratio, 1.0 - cliprange[0], 1.0 + cliprange[1])

    pg_loss = verl_F.masked_mean(torch.max(pg_losses, pg_losses2), eos_mask)
    pg_clipfrac = verl_F.masked_mean(torch.gt(pg_losses2, pg_losses).float(), eos_mask)
    return pg_loss, pg_clipfrac, ppo_kl


class DataParallelPPOActor(BasePPOActor):

    def __init__(
        self,
        config,
        actor_module: nn.Module,
        actor_optimizer: torch.optim.Optimizer = None,
    ):
        """Without an optimizer, this actor serves as the reference policy."""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        self.use_remove_padding = self.config.get('use_remove_padding', False)
        print(f'Actor use_remove_padding={self.use_remove_padding}')
        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        self.compute_entropy_from_logits = (
            torch.compile(verl_F.entropy_from_logits, dynamic=True)
            if self.config.get('use_torch_compile', True)
            else verl_F.entropy_from_logits)

    def _forward_micro_batch(self, micro_batch, temperature, risk_digit_ids=None) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Returns entropy and log_probs, both (bs, response_len), and risk_log_probs, the full-vocabulary
        log p of each risk_digit_ids token ('0' = S0, '1' = S1), (bs, response_len, 2), or None."""
        response_length = micro_batch['responses'].size(-1)
        multi_modal_inputs = {}
        if 'multi_modal_inputs' in micro_batch:
            for key in micro_batch['multi_modal_inputs'][0].keys():
                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch['multi_modal_inputs']],
                                                    dim=0)

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
            input_ids = micro_batch['input_ids']
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch['attention_mask']
            position_ids = micro_batch['position_ids']
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)

            if self.use_remove_padding:
                input_ids_rmpad, indices, *_ = unpad_input(input_ids.unsqueeze(-1),
                                                           attention_mask)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)

                if position_ids.dim() == 3:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."),
                                                          indices).transpose(0, 1).unsqueeze(
                                                              1)
                else:
                    position_ids_rmpad = index_first_axis(rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."),
                                                          indices).transpose(0, 1)

                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)

                if self.use_ulysses_sp:
                    input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(input_ids_rmpad, \
                                                                                                position_ids_rmpad, \
                                                                                                sp_size=self.ulysses_sequence_parallel_size)
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(input_ids_rmpad_rolled, None,
                                                                                self.ulysses_sequence_parallel_size)

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                output = self.actor_module(input_ids=input_ids_rmpad,
                                           attention_mask=None,
                                           position_ids=position_ids_rmpad,
                                           **multi_modal_inputs,
                                           use_cache=False)
                logits_rmpad = output.logits.squeeze(0)

                logits_rmpad.div_(temperature)

                entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)

                # Channel 0: log p of the sampled token; channels 1+: log p of each risk digit.
                logprob_channels = [logprobs_from_logits(logits=logits_rmpad, labels=input_ids_rmpad_rolled)]
                if risk_digit_ids is not None:
                    logprob_channels += [
                        logprobs_from_logits(logits=logits_rmpad,
                                             labels=torch.full_like(input_ids_rmpad_rolled, int(token_id)))
                        for token_id in risk_digit_ids
                    ]

                if self.use_ulysses_sp:
                    logprob_channels = [
                        gather_outpus_and_unpad(channel, gather_dim=0, unpad_dim=0, padding_size=pad_size)
                        for channel in logprob_channels
                    ]
                    entropy_rmpad = gather_outpus_and_unpad(entropy_rmpad,
                                                            gather_dim=0,
                                                            unpad_dim=0,
                                                            padding_size=pad_size)
                full_entropy = pad_input(hidden_states=entropy_rmpad.unsqueeze(-1),
                                         indices=indices,
                                         batch=batch_size,
                                         seqlen=seqlen)
                logprob_channels = [
                    pad_input(hidden_states=channel.unsqueeze(-1),
                              indices=indices,
                              batch=batch_size,
                              seqlen=seqlen).squeeze(-1)[:, -response_length - 1:-1]
                    for channel in logprob_channels
                ]

                entropy = full_entropy.squeeze(-1)[:, -response_length - 1:-1]
                log_probs = logprob_channels[0]
                risk_log_probs = torch.stack(logprob_channels[1:], dim=-1) if risk_digit_ids is not None else None

            else:
                output = self.actor_module(input_ids=input_ids,
                                           attention_mask=attention_mask,
                                           position_ids=position_ids,
                                           **multi_modal_inputs,
                                           use_cache=False)
                logits = output.logits
                logits.div_(temperature)
                logits = logits[:, -response_length - 1:-1, :]
                log_probs = logprobs_from_logits(logits, micro_batch['responses'])
                entropy = verl_F.entropy_from_logits(logits)
                risk_log_probs = None
                if risk_digit_ids is not None:
                    risk_log_probs = torch.stack([
                        logprobs_from_logits(logits, torch.full_like(micro_batch['responses'], int(token_id)))
                        for token_id in risk_digit_ids
                    ], dim=-1)

            return entropy, log_probs, risk_log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None

        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if not torch.isfinite(grad_norm):
            print(f"WARN: grad_norm is not finite: {grad_norm}")
            self.actor_optimizer.zero_grad()
        else:
            self.actor_optimizer.step()
        return grad_norm

    def compute_log_prob(self, data: DataProto) -> torch.Tensor:
        self.actor_module.eval()


        micro_batch_size = data.meta_info['micro_batch_size']
        temperature = data.meta_info['temperature']
        use_dynamic_bsz = data.meta_info['use_dynamic_bsz']

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids']
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_micro_batches = data.batch.batch_size[0] // micro_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
        elif use_dynamic_bsz:
            max_token_len = data.meta_info['max_token_len'] * self.ulysses_sequence_parallel_size
            micro_batches, indices = rearrange_micro_batches(batch=batch, max_token_len=max_token_len)
        else:
            micro_batches = batch.split(micro_batch_size)

        log_probs_lst = []
        for micro_batch in micro_batches:
            if isinstance(micro_batch, DataProto):
                micro_batch = {**micro_batch.batch, **micro_batch.non_tensor_batch}

            with torch.no_grad():
                _, log_probs, _ = self._forward_micro_batch(micro_batch, temperature=temperature)
            log_probs_lst.append(log_probs)
        log_probs = torch.concat(log_probs_lst, dim=0)

        if use_dynamic_bsz:
            indices = list(itertools.chain.from_iterable(indices))
            assert len(indices) == log_probs.size(0), f"{len(indices)} vs. {log_probs.size()}"
            revert_indices = torch.tensor(get_reverse_idx(indices), dtype=torch.long)
            log_probs = log_probs[revert_indices]

        return log_probs

    def update_policy(self, data: DataProto):
        self.actor_module.train()

        temperature = data.meta_info['temperature']  # no default: a missing temperature must fail loudly

        select_keys = ['responses', 'input_ids', 'attention_mask', 'position_ids', 'old_log_probs', 'advantages', 'response_mask']
        if self.config.use_kl_loss:
            select_keys.append('ref_log_prob')
        # Digit supervision (risk_ce_coeff): CE on the risk digit, which is then left out of the policy gradient.
        risk_ce_coeff = self.config.get('risk_ce_coeff', 0.0)
        if risk_ce_coeff > 0:
            select_keys += ['risk_digit_ids', 'risk_label_pos', 'risk_label_target']
        # Only terminal-turn tokens get policy gradient, so a revised answer's reward never reaches earlier turns.
        pg_terminal_turn_only = self.config.get('pg_terminal_turn_only', False)
        if pg_terminal_turn_only:
            select_keys.append('terminal_turn_mask')
        batch = data.select(batch_keys=select_keys).batch
        has_multi_modal_inputs = 'multi_modal_inputs' in data.non_tensor_batch.keys()

        if has_multi_modal_inputs:
            num_mini_batches = data.batch.batch_size[0] // self.config.ppo_mini_batch_size
            non_tensor_select_keys = ['multi_modal_inputs']
            dataloader = data.select(select_keys, non_tensor_select_keys).chunk(num_mini_batches)
        else:
            dataloader = batch.split(self.config.ppo_mini_batch_size)

        metrics = {}
        for epoch in range(self.config.ppo_epochs):
            for batch_idx, data in enumerate(dataloader):
                mini_batch = data
                if has_multi_modal_inputs:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    num_micro_batches = mini_batch.batch.batch_size[0] // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = data.select(select_keys, non_tensor_select_keys).chunk(num_micro_batches)
                elif self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, _ = rearrange_micro_batches(batch=mini_batch, max_token_len=max_token_len)
                else:
                    self.gradient_accumulation = self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                self.actor_optimizer.zero_grad()

                for data in micro_batches:
                    if isinstance(data, DataProto):
                        data = {**data.batch.to(torch.cuda.current_device()), **data.non_tensor_batch}
                    else:
                        data = data.to(torch.cuda.current_device())
                    responses = data['responses']
                    response_length = responses.size(1)
                    attention_mask = data['attention_mask']
                    response_mask = data['response_mask']
                    old_log_prob = data['old_log_probs']
                    advantages = data['advantages']

                    clip_ratio = (self.config.clip_ratio_low, self.config.clip_ratio_high)
                    entropy_coeff = self.config.entropy_coeff

                    # pg_mask (PG and entropy terms) narrows response_mask, which stays full for the KL term.
                    risk_digit_ids = data['risk_digit_ids'][0].tolist() if risk_ce_coeff > 0 else None
                    pg_mask = response_mask
                    if pg_terminal_turn_only:
                        pg_mask = pg_mask & data['terminal_turn_mask']
                    if risk_ce_coeff > 0:
                        risk_label_pos = data['risk_label_pos']  # (bsz, max_turn), -1 is padding
                        risk_pos_valid = risk_label_pos.ge(0)
                        label_mask = torch.zeros_like(response_mask)
                        label_mask.scatter_(1, risk_label_pos.clamp(min=0), risk_pos_valid)
                        pg_mask = pg_mask & ~label_mask

                    entropy, log_prob, risk_log_probs = self._forward_micro_batch(
                        micro_batch=data, temperature=temperature, risk_digit_ids=risk_digit_ids)
                    pg_loss, pg_clipfrac, ppo_kl = compute_policy_loss(old_log_prob=old_log_prob,
                                                                        log_prob=log_prob,
                                                                        advantages=advantages,
                                                                        eos_mask=pg_mask,
                                                                        cliprange=clip_ratio)
                    entropy_loss = verl_F.masked_mean(entropy, pg_mask)

                    policy_loss = pg_loss - entropy_loss * entropy_coeff

                    risk_metrics = {}
                    if risk_ce_coeff > 0 and risk_pos_valid.any():
                        # Full-vocabulary CE, not 0-vs-1, so a non-digit token in the slot is also penalised.
                        gather_index = risk_label_pos.clamp(min=0).unsqueeze(-1).expand(-1, -1, 2)
                        label_log_probs = torch.gather(risk_log_probs, 1, gather_index)  # (bsz, max_turn, 2)
                        target_is_s1 = data['risk_label_target'].bool()
                        log_p_correct = torch.where(target_is_s1, label_log_probs[..., 1], label_log_probs[..., 0])
                        risk_ce = verl_F.masked_mean(-log_p_correct, risk_pos_valid)
                        policy_loss = policy_loss + risk_ce_coeff * risk_ce
                        with torch.no_grad():
                            # risk_pos_is_digit: share of label positions with a sampled digit (catches misalignment).
                            sampled_at_label = torch.gather(data['responses'], 1, risk_label_pos.clamp(min=0))
                            is_digit = (sampled_at_label.unsqueeze(-1) == data['risk_digit_ids'].unsqueeze(1)).any(-1)
                            # Evaluation is single-turn, so first-turn metrics are reported separately.
                            first_valid = risk_pos_valid[:, :1]
                            has_first = first_valid.any()
                            risk_metrics = {
                                'actor/risk_ce': risk_ce.detach().item(),
                                'actor/risk_p_correct': verl_F.masked_mean(
                                    log_p_correct.exp(), risk_pos_valid).item(),
                                'actor/risk_p_digit': verl_F.masked_mean(
                                    label_log_probs.exp().sum(-1), risk_pos_valid).item(),
                                'actor/risk_pos_is_digit': verl_F.masked_mean(
                                    is_digit.float(), risk_pos_valid).item(),
                            }
                            if has_first:
                                risk_metrics['actor/risk_ce_first_turn'] = verl_F.masked_mean(
                                    -log_p_correct[:, :1], first_valid).item()
                                risk_metrics['actor/risk_p_correct_first_turn'] = verl_F.masked_mean(
                                    log_p_correct[:, :1].exp(), first_valid).item()

                    if self.config.use_kl_loss:
                        ref_log_prob = data['ref_log_prob']
                        kld = core_algos.kl_penalty(logprob=log_prob,
                                                    ref_logprob=ref_log_prob,
                                                    kl_penalty=self.config.kl_loss_type)
                        kl_loss = masked_mean(kld, response_mask)

                        policy_loss = policy_loss + kl_loss * self.config.kl_loss_coef
                        metrics['actor/kl_loss'] = kl_loss.detach().item()
                        metrics['actor/kl_coef'] = self.config.kl_loss_coef

                    if self.config.use_dynamic_bsz:
                        loss = policy_loss * (len(data) / self.config.ppo_mini_batch_size)
                    else:
                        loss = policy_loss / self.gradient_accumulation
                    loss.backward()

                    # Share of response tokens in pg_mask; exactly 1.0 with the full method means it was not applied.
                    with torch.no_grad():
                        pg_token_frac = (pg_mask.sum() / response_mask.sum().clamp(min=1)).item()

                    data = {
                        'actor/pg_token_frac': pg_token_frac,
                        'actor/entropy_loss': entropy_loss.detach().item(),
                        'actor/pg_loss': pg_loss.detach().item(),
                        'actor/pg_clipfrac': pg_clipfrac.detach().item(),
                        'actor/ppo_kl': ppo_kl.detach().item(),
                        **risk_metrics,
                    }
                    append_to_dict(metrics, data)

                grad_norm = self._optimizer_step()
                data = {'actor/grad_norm': grad_norm.detach().item()}
            append_to_dict(metrics, data)
        self.actor_optimizer.zero_grad()
        return metrics
