"""HumanEval: Evaluating Large Language Models Trained on Code (https://arxiv.org/abs/2107.03374)."""

import json
import logging
import multiprocessing
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from typing import Any, Tuple

from human_eval.data import HUMAN_EVAL, read_problems
from human_eval.evaluation import estimate_pass_at_k
from human_eval.execution import check_correctness

import common
from common import HTML_JINJA
from classes import Eval, EvalResult, SamplerBase, SingleEvalResult


def evaluate_functional_correctness(
    sample: dict[str, str],
    completions: list[str],
    n_workers: int = 4,
    timeout: float = 3.0,
):
    import copy

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        futures = []
        for i, completion in enumerate(completions):
            args = (sample, completion, timeout, i)
            future = executor.submit(check_correctness, *args)
            futures.append(future)
        results = []
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
    passed = [int(r["passed"]) for r in results]
    return passed


class HumanEval(Eval):
    def __init__(
        self,
        num_examples: int = 250,
        num_samples_per_task: int = 1,
        ks_passes: list[int] = [1],
        timeout: int = 120,
        random_seed: int = 0,
    ):
        self.seed = random_seed
        self.examples = read_problems()
        self.examples = list(self.examples.values())

        self._num_examples = num_examples
        if self._num_examples:
            self.examples = random.Random(self.seed).sample(self.examples, num_examples)
        self._num_samples_per_task = num_samples_per_task
        self._ks_passes = ks_passes
        self._timeout = timeout
        
    def __call__(self, sampler: SamplerBase, gen_file_path: str) -> EvalResult:
        instruction = "Read the following function signature and docstring, and fully implement the function described. Your response should only contain the code for this function.\n"

        def find_code(completion):
            pattern = re.compile(r"```python\n(.*?)```", re.DOTALL)
            matches = pattern.findall(completion)
            extracted_answer = matches[0] if len(matches) >= 1 else completion
            extracted_answer = extracted_answer[
                extracted_answer.find(":\n    ") + 2 :
            ]  # remove signature
            return extracted_answer

        prompt_messages_list = []
        for sample in self.examples:
            prompt_messages = [
                sampler._pack_message(role="user", content=instruction + sample["prompt"])
            ]
            for _ in range(self._num_samples_per_task):
                prompt_messages_list.append(prompt_messages)
        
        completions_list = sampler(prompt_messages_list, gen_file_path)
        results = []
        
        for i in range(len(self.examples)):
            completions = completions_list[self._num_samples_per_task*i:self._num_samples_per_task*(i+1)]
            completions = [find_code(completion) for completion in completions]
            prompt_messages = prompt_messages_list[self._num_samples_per_task*i]
            
            code_results = evaluate_functional_correctness(self.examples[i], completions)
            total = len(code_results)
            correct = sum(code_results)
            score = sum(code_results) / len(code_results)
            html = common.jinja_env.from_string(HTML_JINJA).render(
                prompt_messages=prompt_messages,
                next_message=dict(content=completions[0], role="assistant"),
                score=score,
                correct_answer=[1] * len(code_results),
                extracted_answer=code_results,
            )
            convo = prompt_messages + [
                dict(content=completion, role="assistant") for completion in completions
            ]
            result = SingleEvalResult(
                        html=html,
                        score=score,
                        convo=convo,
                        metrics={
                            f"pass@{k}": estimate_pass_at_k([total], [correct], k)
                            for k in self._ks_passes
                            if total >= k
                        },
                    )
            results.append(result)
            
        return common.aggregate_results(results)
