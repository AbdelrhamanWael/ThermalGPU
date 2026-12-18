"""Shared agent contract (INTEGRATION.md section 1.2).

Every single-agent policy in the project -- the F2 baselines, tabular agents and
ensembles, the F4 wrappers and the F5 online learner -- subclasses
:class:`BaseAgent`, so the F2 benchmark runner and the F6 ``agent_bridge`` can
drive any of them the same way and swap them at run time.

The contract is deliberately small: a policy only has to implement
``select_action``. ``update`` is a no-op for policies that do not learn, and
``save`` / ``load`` raise until a checkpoint format is implemented, so a partial
implementation is still a valid agent.

Example
-------
    from src.agents.tabular import QLearningAgent

    agent = QLearningAgent.from_env(env)            # implements BaseAgent
    obs, info = env.reset(seed=0)
    action = agent.select_action(obs, info, explore=True)
    next_obs, reward, term, trunc, next_info = env.step(action)
    metrics = agent.update(obs, action, reward, next_obs, term, trunc, next_info)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np

PathLike = Union[str, Path]


class BaseAgent(ABC):
    """Interface every single-agent policy implements."""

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
