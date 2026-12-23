from abc import ABC, abstractmethod
import re
from typing import Optional, List, Tuple, Any, Dict

class BaseEnv(ABC):
    def __init__(self):
        pass

    @abstractmethod
    def reset(self, seed=None, **kwargs) -> Any:
        """Return the rendered initial state; the same seed must give the same state."""
        pass

    @abstractmethod
    def step(self, action) -> Tuple[Any, float, bool, Dict]:
        """Return (observation, reward, done, info); invalid actions must be handled too."""
        pass

    # below are optional methods

    def render(self, mode: str = 'text') -> Any:
        pass

    def compute_reward(self, action, **kwargs) -> float:
        pass

    def close(self):
        pass


class BaseDiscreteActionEnv(BaseEnv, ABC):
    @abstractmethod
    def step(self, action: int) -> Tuple[Any, float, bool, Dict]:
        pass

    @abstractmethod
    def get_all_actions(self) -> List[int]:
        pass


class BaseLanguageBasedEnv(BaseEnv, ABC):
    @abstractmethod
    def step(self, action: str) -> Tuple[Any, float, bool, Dict]:
        pass


class BaseEnvConfig(ABC):
    def __init__(self):
        self.invalid_act = ""
        self.invalid_act_score = 0
