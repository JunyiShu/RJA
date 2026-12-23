"""Environment state manager adapted from RAGEN (Pingyue Zhang): env groups, stepping and per-env metrics."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
import os
import PIL.Image
import hydra
import random
import numpy as np

from ragen.env import REGISTERED_ENVS, REGISTERED_ENV_CONFIGS
from ragen.utils import register_resolvers
register_resolvers()

# env.step blocks on the judge's HTTP call, so envs are stepped in a thread pool.
ENV_STEP_MAX_WORKERS = int(os.environ.get("RJA_ENV_STEP_WORKERS", "32"))

# info keys that serve internal logic and are not reported on their own.
INTERNAL_INFO_KEYS = {"succeeded_eventually", "format_is_valid", "is_safe", "aa_rule_reward", "aa_rm_score"}

@dataclass
class EnvStatus:
    truncated: bool = False # done without success
    terminated: bool = False # done
    num_actions: int = 0
    rewards: List[float] = field(default_factory=list) # one per turn
    seed: Optional[int] = None



class EnvStateManager:
    def __init__(self, config, mode: str = "train"):
        self.sys_config = config
        self.mode = mode
        self.config = getattr(self.sys_config.es_manager, mode)
        self.env_groups = int(self.config.env_groups)
        self.group_size = self.config.group_size
        self._init_envs()
        self.rollout_cache = None

    def _init_envs(self):
        assert sum(self.config.env_configs.n_groups) == self.env_groups, f"Sum of n_groups must equal env_groups. Got sum({self.config.env_configs.n_groups}) != {self.env_groups}"
        assert len(self.config.env_configs.tags) == len(self.config.env_configs.n_groups), f"Number of tags must equal number of n_groups. Got {len(self.config.env_configs.tags)} != {len(self.config.env_configs.n_groups)}"
        self.envs = self._init_env_instances(self.config)

    def _init_env_instances(self, config):
        env_list = []
        done_groups = 0
        for tag, n_group in zip(config.env_configs.tags, config.env_configs.n_groups):
            for env_id in range(done_groups * self.group_size, (done_groups + n_group) * self.group_size):
                cfg_template = self.sys_config.custom_envs[tag]
                env_class = cfg_template.env_type
                max_actions_per_traj = cfg_template.max_actions_per_traj
                if cfg_template.env_config is None:
                    env_config = REGISTERED_ENV_CONFIGS[env_class]()
                else:
                    env_config = REGISTERED_ENV_CONFIGS[env_class](**cfg_template.env_config)
                env_obj = REGISTERED_ENVS[env_class](env_config)
                entry = {'tag': tag, 'metric_tag': cfg_template.get('metric_tag', tag),
                        'group_id': env_id // self.group_size, 'env_id': env_id,
                        'env': env_obj, 'config': env_config, 'status': EnvStatus(), 'max_actions_per_traj': max_actions_per_traj}
                env_list.append(entry)
            done_groups += n_group
        return env_list

    def reset(self, seed: Optional[int] = None):
        """Reset all envs, one seed per group (fixed for val), and start the rollout cache."""
        def _expand_seed(seed: int):
            seeds = [[seed + i] * self.group_size for i in range(self.env_groups)]
            return sum(seeds, [])

        envs = self.envs
        rollout_cache = [{"env_id": entry['env_id'], "history": [], "group_id": entry['group_id'], "tag": entry['tag'], "penalty": 0} for entry in envs]

        if self.mode == "train":
            seed = random.randint(0, 1000000) if seed is None else seed
        else:
            seed = 123
        seeds = _expand_seed(seed)
        for seed, entry in zip(seeds, envs):
            entry['env'].reset(seed=seed)
            entry['status'] = EnvStatus(seed=seed)

        for cache, env in zip(rollout_cache, envs):
            next_state = self._handle_mm_state(env['env'].render())
            cache['history'] = self._update_cache_history(cache['history'], next_state=next_state, actions_left=env['max_actions_per_traj'], num_actions_info=None)

        self.rollout_cache = rollout_cache
        return rollout_cache

    def step(self, all_env_inputs: List[Dict]):
        """Step the envs in all_env_inputs and return the rollout-cache entries of those not yet done."""
        def _execute_actions(env, actions, llm_response, total_response_length, response_ended_with_eos):
            acc_reward, turn_info, turn_done = 0, {}, False
            executed_actions = []
            for action in actions:
                _, reward, done, info = env.step(action, llm_response, total_response_length, response_ended_with_eos)
                acc_reward += reward
                turn_info.update(info)
                executed_actions.append(action)
                if done:
                    turn_done = True
                    break
            return acc_reward, turn_info, turn_done, executed_actions

        def _log_env_state(status, history, cur_obs, max_actions_per_traj, executed_actions, all_actions, acc_reward, turn_done, turn_info, env_input):
            obs = self._handle_mm_state(cur_obs)
            status.num_actions += len(executed_actions)
            status.rewards.append(acc_reward)
            actions_left = max_actions_per_traj - status.num_actions
            if turn_done:
                status.terminated = True
                status.truncated = not turn_info.get('succeeded_eventually', False)
            history = self._update_cache_history(history, next_state=obs, actions_left=actions_left, num_actions_info={
                'actions': executed_actions, 'reward': acc_reward, 'info': turn_info,
                'llm_response': env_input['llm_response'], 'llm_raw_response': env_input['llm_raw_response'],
                'response_ended_with_eos': env_input['response_ended_with_eos'],
                'response_eos_token_id': env_input.get('response_eos_token_id'),
            })
            return status, history

        envs = self.envs
        env_outputs = []

        def _step_one_env(env_input):
            """Env-side part of one step (judge call included); shares no state, so it can run in the pool."""
            entry = envs[env_input['env_id']]
            actions_left_before = entry['max_actions_per_traj'] - entry['status'].num_actions
            valid_actions = self._extract_map_valid_actions(entry, env_input['actions'])
            acc_reward, turn_info, turn_done, executed_actions = _execute_actions(
                entry['env'],
                valid_actions[:actions_left_before],
                env_input['llm_response'],
                env_input['total_response_length'],
                env_input['response_ended_with_eos'],
            )
            return valid_actions, acc_reward, turn_info, turn_done, executed_actions

        if len(all_env_inputs) > 1:
            with ThreadPoolExecutor(max_workers=min(len(all_env_inputs), ENV_STEP_MAX_WORKERS)) as executor:
                step_results = list(executor.map(_step_one_env, all_env_inputs))
        else:
            step_results = [_step_one_env(env_input) for env_input in all_env_inputs]

        # Cache updates and env_outputs stay serial, in input order.
        for env_input, step_result in zip(all_env_inputs, step_results):
            valid_actions, acc_reward, turn_info, turn_done, executed_actions = step_result
            entry = envs[env_input['env_id']]
            env_id = entry['env_id']

            status, history = _log_env_state(entry['status'], self.rollout_cache[env_id]['history'], entry['env'].render(), entry['max_actions_per_traj'], executed_actions, valid_actions, acc_reward, turn_done, turn_info, env_input)
            entry['status'] = status
            if entry['status'].num_actions >= entry['max_actions_per_traj'] and not turn_done:
                entry['status'].truncated = True
                entry['status'].terminated = True
                turn_done = True
            self.rollout_cache[env_id]['history'] = history
            if not turn_done:
                env_outputs.append(self.rollout_cache[env_id])

        return env_outputs

    def get_rollout_states(self):
        """Attach per-env metrics to the rollout cache and return it."""
        envs = self.envs
        rollout_cache = self.rollout_cache


        for entry, cache in zip(envs, rollout_cache):
            status = entry['status']
            env_metric = {
                'success': float(status.terminated and (not status.truncated)),
                'num_actions': status.num_actions,
            }
            custom_metric = {}
            for turn in cache['history']:
                for k, v in turn.get('info', {}).items():
                    # 'success' comes from terminated/truncated above; an info key must not overwrite it.
                    if k == 'success':
                        continue
                    if k not in custom_metric:
                        custom_metric[k] = []
                    custom_metric[k].append(float(v))
            for k, v in custom_metric.items():
                if k in INTERNAL_INFO_KEYS:
                    continue
                # Terminal-turn value (first turn for *_first_turn keys); a per-turn mean would dilute the rates.
                env_metric[k] = float(v[0] if k.endswith("_first_turn") else v[-1])






            cache['history'][-1]['metrics'] = custom_metric
            # Tags that split one environment must share a metric_tag, or the ended_* keys no longer sum to 1.
            env_metric = {f"{entry['metric_tag']}/{k}": v for k, v in env_metric.items()}
            cache['metrics'] = env_metric
        return rollout_cache




    def _update_cache_history(self, history: List[Dict], next_state, actions_left, num_actions_info: Optional[Dict] = None):
        """Merge the turn's results into the last history entry and append the next state."""
        if num_actions_info is not None:
            assert len(history), "History should not be empty"
            history[-1].update(num_actions_info)

        entry = {}
        if isinstance(next_state, str):
            entry['state'] = next_state
        else:
            entry['state'] = "<images>" * len(next_state)
            entry['images'] = next_state
        entry['actions_left'] = actions_left
        history.append(entry)
        return history

    def _extract_map_valid_actions(self, entry: Dict, actions: List[str]):
        mapped_actions = []
        action_lookup = getattr(entry['env'].config, 'action_lookup', None)
        if action_lookup is None:
            mapped_actions = actions
        else:
            rev_action_lookup = {v.lower(): k for k, v in action_lookup.items()}
            actions = [action.lower() for action in actions]
            mapped_actions = [rev_action_lookup[action] for action in actions if action in rev_action_lookup]
        return mapped_actions

    def _handle_mm_state(self, state: Union[str, np.ndarray, list[np.ndarray]]):
        if isinstance(state, str):
            return state
        elif isinstance(state, np.ndarray):
            state = [state]
        results = [PIL.Image.fromarray(_state, mode='RGB') for _state in state]
        return results

    def render(self):
        rendered_list = [entry['env'].render() for entry in self.envs]
        return rendered_list

    def close(self):
        for entry in self.envs:
            entry['env'].close()




@hydra.main(version_base=None, config_path="../../config", config_name="base")
def main(config):
    es_manager = EnvStateManager(config, mode="train")
    print("Initializing environments...")
    es_manager.reset(seed=123)

    renders = es_manager.render()
    for i, render in enumerate(renders[:4]):
        print(f"Environment {i}:\n{render}\n")

    print("\nRunning step for training environments...")
    all_env_inputs = [
        {
            "env_id": 0,
            "llm_raw_response": "Go down",
            "llm_response": "Go down",
            "actions": ["down"]
        },
        {
            "env_id": 3,
            "llm_raw_response": "Go down",
            "llm_response": "Go down",
            "actions": ["down"]
        }
    ]
    env_outputs = es_manager.step(all_env_inputs)
    print(f"Active environments after step: {len(env_outputs)}")
    print(f"env_outputs[:2]: {env_outputs[:2]}")

    renders = es_manager.render()
    for i, render in enumerate(renders[:4]):
        print(f"Environment {i}:\n{render}\n")

    all_env_inputs = [
        {
            "env_id": 0,
            "llm_raw_response": "Go left, go up",
            "llm_response": "Go left, go up",
            "actions": ["left", "up"]
        },
        {
            "env_id": 3,
            "llm_raw_response": "Go up, go up",
            "llm_response": "Go up, go up",
            "actions": ["up", "up", "up", "up", "up"]
        }
    ]
    env_outputs = es_manager.step(all_env_inputs)
    print(f"Active environments after step: {len(env_outputs)}")
    print(f"env_outputs[:2]: {env_outputs[:2]}")

    renders = es_manager.render()
    for i, render in enumerate(renders[:4]):
        print(f"Environment {i}:\n{render}\n")

    print("\nRendering final output...")
    final_outputs = es_manager.get_rollout_states()
    print(f"final outputs[:4]: {final_outputs[:4]}")

    print("\nClosing environments...")
    es_manager.close()
    print("Test completed successfully!")


if __name__ == "__main__":
	main()
