"""Agent contract shared by F2-F6 (INTEGRATION.md section 1.2).

Every single-agent policy (F2 tabular/ensembles, F4 HRL, F5 online learner)
implements ``AgentContract`` so the benchmark runner and the GUI can drive any
of them the same way:

    action = agent.select_action(obs, info, explore=False)
    obs2, r, term, trunc, info2 = env.step(action)
    metrics = agent.update(obs, action, r, obs2, term, trunc, info2)

F2's learned agents and ensembles subclass :class:`BaseAgent` (an ABC with the
same method surface plus ``reset``/``get_metadata`` helpers), so they satisfy
``AgentContract`` structurally as well. The F1 baselines in ``src.baselines``
keep their own ``policy(env) -> action`` interface (they read the env directly,
not the observation). ``as_agent`` wraps one of them so it satisfies
``AgentContract`` without changing it:

    from src.baselines import CoolestFirstPolicy
    agent = as_agent(CoolestFirstPolicy(), env)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Union, runtime_checkable

import numpy as np

PathLike = Union[str, Path]


@runtime_checkable
class AgentContract(Protocol):
    def select_action(self, obs, info: Optional[dict] = None, explore: bool = True):
        """Return a valid action for ``env.action_space``; greedy if ``explore=False``."""
        ...

    def update(self, obs, action, reward, next_obs, terminated, truncated,
               info: Optional[dict] = None) -> dict:
        """Learn from one transition; return training metrics (``{}`` if none)."""
        ...

    def save(self, path) -> None: ...

    def load(self, path) -> None: ...

    def get_metadata(self) -> dict:
        """Name, type, hyperparameters, training episodes (GUI HUD, benchmarks)."""
        ...


class BaseAgent(ABC):
    """Interface every single-agent policy implements.

    Mirrors :class:`AgentContract` and adds ``reset``/``get_metadata`` helpers;
    concrete agents only have to implement :meth:`select_action`.
    """

    #: short, unique policy name used in logs, checkpoints and the GUI HUD
    name: str = "base"
    #: family label: "baseline" | "tabular" | "ensemble" | ...
    agent_type: str = "agent"

    @abstractmethod
    def select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
        explore: bool = True,
    ) -> np.ndarray:
        """Return a valid action for ``obs``.

        ``explore=False`` must act greedily (no randomness). ``info`` is the
        F1 telemetry dictionary returned by ``reset`` / ``step``; agents that
        need the discrete state or the per-rack view read it from there.
        """

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        """Learn from one transition and return training metrics.

        ``info`` is the telemetry of the *next* step (the dict ``env.step``
        returned with ``next_obs``). Non-learning policies return ``{}``.
        """
        return {}

    def reset(self, seed: Optional[int] = None) -> None:
        """Episode-boundary hook (no-op by default)."""

    def save(self, path: PathLike) -> None:
        """Serialize the policy to ``path`` (``models/`` by convention)."""
        raise NotImplementedError(f"{type(self).__name__} does not implement save()")

    def load(self, path: PathLike) -> None:
        """Restore the policy from a checkpoint written by :meth:`save`."""
        raise NotImplementedError(f"{type(self).__name__} does not implement load()")

    def get_metadata(self) -> dict:
        """Name, type, hyperparameters and training progress (GUI HUD, logs)."""
        return {"name": self.name, "type": self.agent_type}

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"{type(self).__name__}(name={self.name!r})"


# Public settings of the baseline policies that are worth recording.
_POLICY_CONFIG_ATTRS = ("cooling", "thresholds")


class BaselineAgent:
    """Adapter: binds a ``policy(env) -> action`` baseline to an env.

    ``select_action`` ignores ``obs``/``explore`` and returns exactly what the
    policy returns, so wrapped baselines act identically to the raw ones.
    """

    def __init__(self, policy, env) -> None:
        self.policy = policy
        self.env = env

    @property
    def name(self) -> str:
        return getattr(self.policy, "name", type(self.policy).__name__)

    def reset(self, seed: Optional[int] = None) -> None:
        self.policy.reset(seed)

    def select_action(self, obs, info: Optional[dict] = None, explore: bool = True):
        return self.policy(self.env)

    def update(self, obs, action, reward, next_obs, terminated, truncated,
               info: Optional[dict] = None) -> dict:
        return {}

    def _config(self) -> dict[str, Any]:
        cfg = {}
        for attr in _POLICY_CONFIG_ATTRS:
            if hasattr(self.policy, attr):
                val = getattr(self.policy, attr)
                cfg[attr] = list(val) if isinstance(val, tuple) else val
        return cfg

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": "baseline",
            "policy_class": type(self.policy).__name__,
            "config": self._config(),
            "training_episodes": 0,
        }

    def save(self, path) -> None:
        """Baselines have nothing to learn; this records which one was used."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.get_metadata(), indent=2))

    def load(self, path) -> None:
        """Check the file was saved from the same baseline (nothing to restore)."""
        meta = json.loads(Path(path).read_text())
        if meta.get("name") != self.name or meta.get("type") != "baseline":
            raise ValueError(f"{path} holds {meta.get('type')} '{meta.get('name')}', "
                             f"not baseline '{self.name}'")


def as_agent(policy, env) -> BaselineAgent:
    """Wrap a ``src.baselines`` policy so it satisfies ``AgentContract``."""
    return BaselineAgent(policy, env)


__all__ = ["AgentContract", "BaseAgent", "BaselineAgent", "PathLike", "as_agent"]
