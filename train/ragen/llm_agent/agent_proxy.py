
from .ctx_manager import ContextManager
from .es_manager import EnvStateManager
from vllm import LLM, SamplingParams
from verl.single_controller.ray.base import RayWorkerGroup
from transformers import AutoTokenizer, AutoModelForCausalLM
from verl import DataProto
import hydra
import os
from typing import List, Dict
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from .base_llm import ConcurrentLLM
import time
import torch
from tensordict import TensorDict
from omegaconf import ListConfig, DictConfig, OmegaConf

class VllmWrapperWg: # standalone vLLM worker for rollouts outside training
	def __init__(self, config, tokenizer):
		self.config = config
		self.tokenizer = tokenizer
		model_name = config.actor_rollout_ref.model.path
		ro_config = config.actor_rollout_ref.rollout
		self.llm = LLM(
			model_name,
            enable_sleep_mode=True,
            tensor_parallel_size=ro_config.tensor_model_parallel_size,
            dtype=ro_config.dtype,
            enforce_eager=ro_config.enforce_eager,
            gpu_memory_utilization=ro_config.gpu_memory_utilization,
            disable_custom_all_reduce=True,
            disable_mm_preprocessor_cache=True,
            skip_tokenizer_init=False,
            max_model_len=ro_config.max_model_len,
            disable_log_stats=ro_config.disable_log_stats,
            max_num_batched_tokens=ro_config.max_num_batched_tokens,
            enable_chunked_prefill=ro_config.enable_chunked_prefill,
            enable_prefix_caching=True,
		)
		print("LLM initialized")
		# Own SamplingParams, so the stage-1 stop ids (</think>) must be passed here as well.
		stop_token_ids = ro_config.get("stop_token_ids", None)
		if isinstance(stop_token_ids, (ListConfig, DictConfig)):
			stop_token_ids = OmegaConf.to_container(stop_token_ids, resolve=True)
		self.sampling_params = SamplingParams(
			max_tokens=ro_config.response_length,
			temperature=ro_config.val_kwargs.temperature,
			top_p=ro_config.val_kwargs.top_p,
			top_k=ro_config.val_kwargs.top_k,
			stop_token_ids=stop_token_ids,
		)

	def generate_sequences(self, lm_inputs: DataProto):
		"""Same interface as the verl worker group's generate_sequences."""

		input_ids = lm_inputs.batch['input_ids']
		# Drop left padding before decoding, or pad tokens leak into the prompt.
		attention_mask = lm_inputs.batch['attention_mask']
		input_texts = [
			self.tokenizer.decode(ids[mask.bool()], skip_special_tokens=False)
			for ids, mask in zip(input_ids, attention_mask)
		]

		outputs = self.llm.generate(input_texts, sampling_params=self.sampling_params)
		texts = [output.outputs[0].text for output in outputs]
		lm_outputs = DataProto()
		lm_outputs.non_tensor_batch = {
			'response_texts': texts,          # unused: get_env_inputs reads the token ids below
			'env_ids': lm_inputs.non_tensor_batch['env_ids'],
			'group_ids': lm_inputs.non_tensor_batch['group_ids']
		} # assigned after construction to bypass DataProto's __init__ check
		lm_outputs.meta_info = lm_inputs.meta_info

		# Two-stage splicing needs token ids, as returned by the verl worker.
		resp_len = int(self.config.actor_rollout_ref.rollout.response_length)
		pad_id = self.tokenizer.pad_token_id
		trimmed = [list(o.outputs[0].token_ids)[:resp_len] for o in outputs]
		lm_outputs.batch = TensorDict(
			{
				'responses': torch.tensor(
					[t + [pad_id] * (resp_len - len(t)) for t in trimmed], dtype=torch.long
				),
				'attention_mask': torch.cat(
					[
						lm_inputs.batch['attention_mask'],
						torch.tensor(
							[[1] * len(t) + [0] * (resp_len - len(t)) for t in trimmed],
							dtype=lm_inputs.batch['attention_mask'].dtype,
						),
					],
					dim=-1,
				),
			},
			batch_size=len(trimmed),
		)
		return lm_outputs
	
class ApiCallingWrapperWg:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        model_info = config.model_info[config.model_config.model_name]
        self.llm_kwargs = model_info.generation_kwargs
        
        
        self.llm = ConcurrentLLM(
			provider=model_info.provider_name,
            model_name=model_info.model_name,
            max_concurrency=config.model_config.max_concurrency
        )
        
        print(f'API-based LLM ({model_info.provider_name} - {model_info.model_name}) initialized')


    def generate_sequences(self, lm_inputs: DataProto) -> DataProto:
        messages_list = lm_inputs.non_tensor_batch['messages_list'].tolist()
        results, failed_messages = self.llm.run_batch(
            messages_list=messages_list,
            **self.llm_kwargs
        )
        assert not failed_messages, f"Failed to generate responses for the following messages: {failed_messages}"

        texts = [result["response"] for result in results]
        print(f'[DEBUG] texts: {texts}')
        lm_outputs = DataProto()
        lm_outputs.non_tensor_batch = {
			'response_texts': texts,
			'env_ids': lm_inputs.non_tensor_batch['env_ids'],
			'group_ids': lm_inputs.non_tensor_batch['group_ids']
		}
        lm_outputs.meta_info = lm_inputs.meta_info
        
        return lm_outputs

class LLMAgentProxy:
	"""Multi-turn rollouts of the current policy, with separate train and val managers."""
	def __init__(self, config, actor_rollout_wg, tokenizer):
		self.config = config
		self.train_ctx_manager = ContextManager(config, tokenizer, mode="train")
		self.train_es_manager = EnvStateManager(config, mode="train")
		self.val_ctx_manager = ContextManager(config, tokenizer, mode="val")
		self.val_es_manager = EnvStateManager(config, mode="val")
		self.actor_wg = actor_rollout_wg
		self.tokenizer = tokenizer

	def generate_sequences(self, lm_inputs: DataProto):
		if isinstance(self.actor_wg, RayWorkerGroup):
			padded_lm_inputs, pad_size = pad_dataproto_to_divisor(lm_inputs, self.actor_wg.world_size)
			padded_lm_outputs = self.actor_wg.generate_sequences(padded_lm_inputs)
			lm_outputs = unpad_dataproto(padded_lm_outputs, pad_size=pad_size)
			lm_outputs.meta_info = lm_inputs.meta_info
			lm_outputs.non_tensor_batch = lm_inputs.non_tensor_batch
		elif isinstance(self.actor_wg, VllmWrapperWg) or isinstance(self.actor_wg, ApiCallingWrapperWg):
			lm_outputs = self.actor_wg.generate_sequences(lm_inputs)
		else:
			raise ValueError(f"Unsupported actor worker type: {type(self.actor_wg)}")

		return lm_outputs

	def generate_turn(self, ctx_manager, lm_inputs: DataProto) -> DataProto:
		"""One assistant turn in two stages: reasoning up to </think>, then the judgement slot and the answer."""
		stage1_outputs = self.generate_sequences(lm_inputs)
		stage2_inputs, stage1_ids, ended_flags = ctx_manager.build_stage2_inputs(
			lm_inputs, stage1_outputs
		)
		stage2_outputs = self.generate_sequences(stage2_inputs)
		return ctx_manager.merge_stage_outputs(stage1_ids, ended_flags, stage2_outputs)

	def rollout(self, dataproto: DataProto, val=False):
		es_manager = self.val_es_manager if val else self.train_es_manager
		ctx_manager = self.val_ctx_manager if val else self.train_ctx_manager
		env_outputs = es_manager.reset()
		max_turns = self.config.val_agent_proxy.max_turn if val else self.config.agent_proxy.max_turn

		for i in range(max_turns):
			lm_inputs: DataProto = ctx_manager.get_lm_inputs(env_outputs, prepare_for_update=False)
			lm_inputs.meta_info = dataproto.meta_info
			lm_outputs: DataProto = self.generate_turn(ctx_manager, lm_inputs)
			env_inputs: List[Dict] = ctx_manager.get_env_inputs(lm_outputs, turn=i)
			env_outputs: List[Dict] = es_manager.step(env_inputs)
			if len(env_outputs) == 0:
				break
		rollout_states = es_manager.get_rollout_states() 
		rollouts = ctx_manager.formulate_rollouts(rollout_states)
		return rollouts

@hydra.main(version_base=None, config_path="../../config", config_name="base")
def main(config):
	# Usage: python -m ragen.llm_agent.agent_proxy --config-name <config> [key=value ...]
	os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
	os.environ["CUDA_VISIBLE_DEVICES"] = str(config.system.CUDA_VISIBLE_DEVICES)
	tokenizer = AutoTokenizer.from_pretrained(config.actor_rollout_ref.model.path)
	actor_wg = VllmWrapperWg(config, tokenizer)
	proxy = LLMAgentProxy(config, actor_wg, tokenizer)
	import time
	start_time = time.time()
	rollouts = proxy.rollout(DataProto(batch=None, non_tensor_batch=None, meta_info={'eos_token_id': tokenizer.eos_token_id, 'pad_token_id': tokenizer.pad_token_id, 'recompute_log_prob': False, 'do_sample':config.actor_rollout_ref.rollout.do_sample, 'validate': True}), val=True)
	end_time = time.time()
	print(f'rollout time: {end_time - start_time} seconds')
	rm_scores = rollouts.batch["rm_scores"]
	metrics = rollouts.meta_info["metrics"]
	avg_reward = rm_scores.sum(-1).mean().item()
	print(f'rollout rewards: {avg_reward}')
	print(f'metrics:')
	for k, v in metrics.items():
		print(f'{k}: {v}')


if __name__ == "__main__":
	main()
