"""Shared plumbing for the F2 ensemble agents.

An ensemble wraps several trained tabular agents (or any agent exposing
``greedy_flat`` / ``q_values``) and turns their individual preferences into one
action. It never learns itself: the members are trained first, then the
ensemble is evaluated -- which is why ``update`` is a no-op.

Checkpoints: ``save(path)`` writes a JSON manifest plus one member checkpoint
each (``<stem>_member0.pkl`` ...), and ``load`` rebuilds the members from those
files. Member classes must stay importable from their module.
"""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from ..masking import flat_action_mask, masked_argmax
from ...interfaces.agent_contract import BaseAgent, PathLike


def performance_weights(agents, last: int = 50, temperature: float = 0.5) -> list:
    """Weights for an ensemble from each member's *own training* returns.

    ``last`` is how many trailing training episodes to average. A member with no
    recorded training returns gets weight 0, so an untrained member cannot drag
    the ensemble towards its empty Q-table. These weights come from the
    members' training episodes only -- never from the evaluation seeds the
    ensemble is scored on.
    """
    scores = []
    for agent in agents:
        history = list(getattr(agent, "train_returns", []) or [])[-last:]
        scores.append(float(np.mean(history)) if history else float("-inf"))
    finite = [s for s in scores if np.isfinite(s)]
    if not finite:
        return [1.0] * len(agents)
    top = max(finite)
    weights = [float(np.exp((s - top) / temperature)) if np.isfinite(s) else 0.0 for s in scores]
    total = sum(weights)
    return [w / total for w in weights] if total > 0 else [1.0] * len(agents)


class EnsembleAgent(BaseAgent):
    """Base class: combine the actions of several trained members."""

    agent_type = "ensemble"
    name = "ensemble"

    def __init__(self, agents: Sequence[BaseAgent], *, weights: Optional[Sequence[float]] = None,
                 env=None) -> None:
        agents = list(agents)
        if not agents:
            raise ValueError("an ensemble needs at least one member")
        self.agents = agents
        self.weights = [float(w) for w in weights] if weights is not None else [1.0] * len(agents)
        if len(self.weights) != len(self.agents):
            raise ValueError("weights must have one entry per member")
        if any(w < 0 for w in self.weights):
            raise ValueError("weights must be non-negative")
        self.env = env
        if env is not None:
            for agent in self.agents:
                if hasattr(agent, "bind_env"):
                    agent.bind_env(env)
        first = self.agents[0]
        self.action_nvec = tuple(int(n) for n in first.action_nvec)
        self.n_actions = int(first.n_actions)
        self.state_sizes = getattr(first, "state_sizes", None)

    # ------------------------------------------------------------- helpers
    def state_index(self, obs, info: Optional[Mapping] = None) -> int:
        return self.agents[0].state_index(obs, info)

    def action_mask(self, obs=None, info: Optional[Mapping] = None) -> np.ndarray:
        if self.env is not None:
            return flat_action_mask(self.env)
        return np.ones(self.n_actions, dtype=bool)

    def flat_action(self, flat: int) -> np.ndarray:
        if len(self.action_nvec) == 1:
            return np.array([int(flat)], dtype=np.int64)
        return np.array(np.unravel_index(int(flat), self.action_nvec), dtype=np.int64)

    def member_actions(self, obs, info: Optional[Mapping] = None) -> list:
        """Greedy flat action of every member (masked)."""
        return [int(agent.greedy_flat(obs, info)) for agent in self.agents]

    # ------------------------------------------------------------ contract
    def select_action(self, obs, info: Optional[Mapping] = None,
                      explore: bool = False) -> np.ndarray:
        mask = self.action_mask(obs, info)
        flat = masked_argmax(self.combined_values(self.state_index(obs, info), mask), mask)
        return self.flat_action(flat)

    def combined_values(self, state: int, mask: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    # ---------------------------------------------------------- checkpoints
    def save(self, path: PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stem = path.with_suffix("")
        members = []
        for i, agent in enumerate(self.agents):
            checkpoint = Path(f"{stem}_member{i}.pkl")
            agent.save(checkpoint)
            members.append({
                "name": agent.name,
                "class": type(agent).__name__,
                "module": type(agent).__module__,
                "checkpoint": checkpoint.name,
            })
        path.write_text(json.dumps({
            "agent": self.name,
            "type": self.agent_type,
            "weights": self.weights,
            "action_nvec": list(self.action_nvec),
            "settings": self.settings(),
            "members": members,
        }, indent=2))

    def load(self, path: PathLike) -> None:
        path = Path(path)
        payload = json.loads(path.read_text())
        members = []
        for entry in payload["members"]:
            module = importlib.import_module(entry["module"])
            cls = getattr(module, entry["class"])
            agent = cls.__new__(cls)
            agent.load(path.parent / entry["checkpoint"])
            members.append(agent)
        self.agents = members
        self.weights = [float(w) for w in payload["weights"]]
        self.action_nvec = tuple(int(n) for n in payload["action_nvec"])
        self.n_actions = int(np.prod(self.action_nvec))
        self.state_sizes = getattr(members[0], "state_sizes", None)
        self.apply_settings(payload.get("settings") or {})

    def settings(self) -> dict:
        return {}

    def apply_settings(self, settings: Mapping) -> None:
        return None

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "members": [agent.get_metadata() for agent in self.agents],
            "weights": list(self.weights),
            **self.settings(),
        }
