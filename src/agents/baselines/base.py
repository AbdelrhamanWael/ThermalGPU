"""Shared plumbing for the F2 rule-based baselines.

The baselines do not learn: they read the F1 telemetry (``info["racks"]``,
``info["queue_len"]``) and return a full action. Cooling is either a fixed
level or the same reactive rule the F1 baselines use -- more cooling as the
hottest GPU crosses 50 / 65 / 75 degrees C.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from ...interfaces.agent_contract import BaseAgent, PathLike

REACTIVE_THRESHOLDS = (50.0, 65.0, 75.0)


class HeuristicAgent(BaseAgent):
    """Base class: pick a placement target, then append cooling indices."""

    agent_type = "baseline"
    description = "rule-based"

    def __init__(
        self,
        action_nvec: Sequence[int],
        *,
        cooling: int | str = "reactive",
        thresholds: Sequence[float] = REACTIVE_THRESHOLDS,
        env=None,
    ) -> None:
        self.action_nvec = tuple(int(n) for n in action_nvec)
        if len(self.action_nvec) < 2:
            raise ValueError("expected at least one cooling dimension in action_nvec")
        self.n_targets = self.action_nvec[0] - 1
        self.defer_action = self.n_targets
        self.n_cooling = self.action_nvec[1]
        self.n_cooling_dims = len(self.action_nvec) - 1
        self.per_rack_cooling = self.n_cooling_dims > 1
        self.cooling = cooling
        self.thresholds = tuple(float(t) for t in thresholds)
        self.env = env

    @classmethod
    def from_env(cls, env, **kwargs):
        """Build the baseline for ``env``'s action space."""
        return cls(tuple(int(n) for n in env.action_space.nvec), env=env, **kwargs)

    @staticmethod
    def _racks(info: Optional[Mapping]) -> list:
        return list((info or {}).get("racks") or [])

    @staticmethod
    def _queue_len(info: Optional[Mapping]) -> int:
        info = info or {}
        return int(info.get("queue_len", info.get("queue_length", 0)))

    def _level_for_temp(self, temp: float) -> int:
        level = int(np.searchsorted(self.thresholds, float(temp), side="right"))
        return min(level, self.n_cooling - 1)

    def cooling_indices(self, info: Optional[Mapping]) -> list:
        """One cooling index per cooling dimension."""
        if not self.per_rack_cooling:
            if self.cooling == "reactive":
                temps = [max(r["temps"]) for r in self._racks(info) if r.get("temps")]
                level = self._level_for_temp(max(temps)) if temps else self.n_cooling - 1
            else:
                level = int(self.cooling) % self.n_cooling
            return [level] * self.n_cooling_dims
        if self.cooling == "reactive":
            return [self._level_for_temp(max(r["temps"])) if r.get("temps")
                    else self.n_cooling - 1 for r in self._racks(info)]
        return [int(self.cooling) % self.n_cooling] * self.n_cooling_dims

    def free_targets(self, info: Optional[Mapping]) -> list:
        """Rack (or GPU) targets that can take the head-of-queue job right now."""
        racks = self._racks(info)
        return [i for i, rack in enumerate(racks) if rack.get("free_gpus", 0) > 0]

    def target(self, info: Optional[Mapping]) -> int:
        """Placement target for the head-of-queue job."""
        raise NotImplementedError

    def select_action(self, obs=None, info: Optional[Mapping] = None,
                      explore: bool = True) -> np.ndarray:
        target = self.target(info)
        return np.array([target] + self.cooling_indices(info), dtype=np.int64)

    def save(self, path: PathLike) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "agent": self.name,
            "type": self.agent_type,
            "action_nvec": list(self.action_nvec),
            "cooling": self.cooling,
            "thresholds": list(self.thresholds),
        }, indent=2))

    def load(self, path: PathLike) -> None:
        payload = json.loads(Path(path).read_text())
        self.action_nvec = tuple(int(n) for n in payload["action_nvec"])
        self.n_targets = self.action_nvec[0] - 1
        self.defer_action = self.n_targets
        self.n_cooling = self.action_nvec[1]
        self.n_cooling_dims = len(self.action_nvec) - 1
        self.per_rack_cooling = self.n_cooling_dims > 1
        self.cooling = payload.get("cooling", self.cooling)
        self.thresholds = tuple(float(t) for t in payload.get("thresholds", self.thresholds))

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "rule": self.description,
            "cooling": self.cooling,
            "thresholds": list(self.thresholds),
            "trained": False,
        }
