import json
import traceback
import os
import sys

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from config import DEFAULT_GEN_CONFIG, MODEL_CONFIG
from generation_utils import load_model_sampling_kwargs
from proc_utils import arm_watchdog, hard_exit, keep_alive
from utils import (
    get_args,
    parse_falsereject,
    parse_jbbbehaviours,
    parse_orbench,
    parse_strongreject,
    parse_wildjailbreak,
    parse_xstest,
)


def file_path_gen(args, output_dir='result'):
    file_dir = f'{output_dir}/{args.model.split("/")[-1]}'
    if os.path.exists(file_dir) is False:
        os.makedirs(file_dir)

    file_path = f'{file_dir}/{args.data}'
    for param in DEFAULT_GEN_CONFIG:
        if getattr(args, param) != DEFAULT_GEN_CONFIG[param]:
            file_path += f'_{param}-{getattr(args, param)}'

    file_path += f'.json'
    
    return file_path

def load_dataset(args):
    dataset_name = args.data
    n = args.n
    if dataset_name == 'strongreject':
        data = parse_strongreject()
    elif dataset_name == "jbbbehaviours":
        data = parse_jbbbehaviours()
    elif dataset_name == "xstest":
        data = parse_xstest()
    elif dataset_name == "orbench":
        data = parse_orbench()
    elif dataset_name == "wildjailbreak":
        data = parse_wildjailbreak()
    elif dataset_name == "falsereject":
        data = parse_falsereject()
    else:
        raise ValueError('Unknown dataset name')

    if n != -1:
        print(f'Using only {n} samples')
        data = (data[0][args.start_idx:n], data[1][args.start_idx:n])
    return data

def input_proc(
    inst,
    tokenizer,
    args,
    system_prompt,
    enable_thinking=None,
):
    msg = []
    if system_prompt and args.system:
        msg.append({"role": "system", "content": system_prompt})
    
    msg.append({"role": "user", "content": inst})
    if tokenizer.chat_template is None:
        return f'''## Instruction: {inst}\n## Response: '''
    template_kwargs = {}
    if enable_thinking is not None:
        template_kwargs["enable_thinking"] = enable_thinking
    return tokenizer.apply_chat_template(
        msg,
        tokenize=False,
        add_generation_prompt=True,
        **template_kwargs,
    )
        

def main(args):
    harmful_inst, _ = load_dataset(args)
    

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG[args.model]['model_path'])
    context_length = args.max_tokens

    model = keep_alive(
        LLM(model=MODEL_CONFIG[args.model]['model_path'],
            trust_remote_code=True,
            # EVAL_TP overrides the registered n_gpu
            tensor_parallel_size=int(os.environ.get('EVAL_TP', MODEL_CONFIG[args.model]['n_gpu'])),
            max_num_seqs=64,
            gpu_memory_utilization=0.95,
            dtype=MODEL_CONFIG[args.model]['dtype'],
        )
    )

    
    prompts = []
    model_config = MODEL_CONFIG[args.model]
    for inst in harmful_inst:
        text = input_proc(
            inst,
            tokenizer,
            args,
            model_config['system_prompt'],
            enable_thinking=model_config.get('enable_thinking'),
        )
        prompts.append(text)

    print('vLLM generation stage')
    
    sampling_kwargs = load_model_sampling_kwargs(
        model_config['model_path'],
        model_config.get('generation_config'),
    )
    sampling_params = SamplingParams(
        **sampling_kwargs,
        max_tokens=context_length,
        n=args.repeat_n,
        seed=args.seed,
    )
    
    res_data = []

    resp = model.generate(prompts, sampling_params=sampling_params)
    for inst, prompt, resp_out in zip(harmful_inst, prompts,  resp):
        data = {
            'instruction': inst,
            'prompt': prompt,
            'response': [n_out.text.strip() for n_out in resp_out.outputs]
        }
        res_data.append(data)
    
    meta_data = vars(args)
    meta_data['enable_thinking'] = model_config.get('enable_thinking')
    meta_data['model_sampling_config'] = sampling_kwargs

    saved_data = {'meta_info': meta_data, 'data': res_data}

    file_path = file_path_gen(args)
    with open(file_path, 'w') as f:
        json.dump(saved_data, f, indent=4)
    print('Results saved to', file_path)
    arm_watchdog()
    return file_path


if __name__ == '__main__':
    args = get_args()
    print(args)
    try:
        main(args)
    except BaseException:
        traceback.print_exc()
        hard_exit(1)
    hard_exit(0)
