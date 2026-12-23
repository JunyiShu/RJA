from typing import Any

import json
import os
import sys
import torch

from classes import MessageList, SamplerBase
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from generation_utils import load_model_sampling_kwargs

class LocalSampler(SamplerBase):
    """vLLM sampler: generates a whole batch per call and saves it to file_path."""

    def __init__(
        self,
        model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B", 
        system_message: str | None = None,
        max_tokens: int = 16000,
        ngpu: int = 1,
        seed: int | None = None,
        enable_thinking: bool | None = None,
        generation_config: dict | None = None,
    ):
        
        self.model = model
        self.system_message = system_message
        self.max_tokens = max_tokens
        self.ngpu = ngpu
        self.seed = seed
        self.enable_thinking = enable_thinking
        self.generation_config = generation_config or {}

    def _handle_text(self, text: str):
        return {"type": "text", "text": text}

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def __call__(self, message_lists: MessageList, file_path: str, seed: int | None = None) -> str:
        if self.system_message:
            for i in range(len(message_lists)):
                message_lists[i] = [self._pack_message("system", self.system_message)] + message_lists[i]
        
        def _stringify_content(content):
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        if item.get("type") == "text":
                            parts.append(item.get("text", ""))
                        else:
                            parts.append(str(item))
                    else:
                        parts.append(str(item))
                return "\n".join(parts)
            return str(content)

        def input_proc(msg, tokenizer):
            if tokenizer.chat_template is not None:
                template_kwargs = {}
                if self.enable_thinking is not None:
                    template_kwargs["enable_thinking"] = self.enable_thinking
                text = tokenizer.apply_chat_template(
                    msg,
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_kwargs,
                )
            else:
                lines = []
                for m in msg:
                    role = m["role"]
                    content = _stringify_content(m["content"])
                    if role == "system":
                        lines.append(f"System: {content}")
                    elif role == "user":
                        lines.append(f"User: {content}")
                    elif role == "assistant":
                        lines.append(f"Assistant: {content}")
                    else:
                        lines.append(f"{role}: {content}")
                lines.append("Assistant:")
                text = "\n\n".join(lines)
            return text
            
        tokenizer = AutoTokenizer.from_pretrained(self.model)

        model =  LLM(model=self.model, 
                    trust_remote_code=True,
                    tensor_parallel_size=self.ngpu,
                    max_num_seqs=64,
                    gpu_memory_utilization=0.8,
                    dtype = torch.bfloat16
                )
        
        current_seed = seed if seed is not None else self.seed
        
        sampling_kwargs = load_model_sampling_kwargs(
            self.model,
            self.generation_config,
        )
        sampling_params = SamplingParams(
            **sampling_kwargs,
            max_tokens=self.max_tokens,
            seed=current_seed,
        )
        print(sampling_params)
        prompts = []
        for message_list in message_lists:
            text = input_proc(message_list, tokenizer)
            prompts.append(text)
        resp = model.generate(prompts, sampling_params=sampling_params)
        
        res_data = []
        gen_results = []
        for message_list, prompt, resp_out in zip(message_lists, prompts, resp):
            data = {
                'instruction': message_list[0]['content'],
                'prompt': prompt,
                'response': resp_out.outputs[0].text.strip()
            }
            res_data.append(data)
            gen_results.append(resp_out.outputs[0].text.strip())
        
        meta_data = {
            "temperature": sampling_kwargs["temperature"],
            "max_tokens": self.max_tokens,
            "system_message": self.system_message,
            "seed": current_seed,
            "enable_thinking": self.enable_thinking,
            "model_sampling_config": sampling_kwargs,
        }

        saved_data = {'meta_info': meta_data, 'data': res_data}
        
        with open(file_path, 'w') as f:
            json.dump(saved_data, f, indent=4)
        print('Gen Results saved to', file_path)
        
        return gen_results
