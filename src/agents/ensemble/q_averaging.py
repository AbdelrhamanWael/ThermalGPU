"""Normalized Q-value averaging ensemble (F2).

The members were trained separately, so their Q scales differ (different step
sizes, different visit counts, optimistic initialisation). Averaging the raw
numbers would let whichever agent happens to have the largest values decide
everything. Each member's row is therefore normalized over the *valid* actions
of the current state before the weighted average:

    minmax  (x - min) / (max - min)      -> each member votes on ranking
    zscore  (x - mean) / std             -> keeps relative confidence
    none    raw values                   -> plain averaging

States a member never visited are skipped, so a partially trained member does
not drag the ensemble towards its all-zero row.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from ..masking import masked_argmax
from .base import EnsembleAgent


class QAverageEnsemble(EnsembleAgent):
    name = "q_averaging"

    def __init__(self, agents, *, weights: Optional[Sequence[float]] = None,
                 normalize: str = "minmax", env=None) -> None:
        super().__init__(agents, weights=weights, env=env)
        if normalize not in ("minmax", "zscore", "none"):
            raise ValueError("normalize must be 'minmax', 'zscore' or 'none'")
        self.normalize = normalize

    # ------------------------------------------------------------- helpers
    def _normalize(self, row: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.zeros_like(row, dtype=float)
        if self.normalize == "none":
            return row.astype(float)
        values = row[mask]
        if values.size == 0:
            return out
        if self.normalize == "zscore":
            std = float(values.std())
            out[mask] = (values - values.mean()) / std if std > 1e-12 else 0.0
            return out
        lo, hi = float(values.min()), float(values.max())
        out[mask] = (values - lo) / (hi - lo) if hi - lo > 1e-12 else 0.0
        return out

    def combined_values(self, state: int, mask: np.ndarray) -> np.ndarray:
        """Weighted average of the members' normalized Q rows for ``state``."""
        total = np.zeros(self.n_actions, dtype=float)
        weight_sum = 0.0
        for agent, weight in zip(self.agents, self.weights):
            if weight <= 0 or not agent.has_state(state):
                continue
            total += weight * self._normalize(agent.q_values(state), mask)
            weight_sum += weight
        if weight_sum == 0.0:                     # nobody has seen this state yet
            return total
        return total / weight_sum

    def select_action(self, obs, info: Optional[Mapping] = None,
                      explore: bool = False) -> np.ndarray:
        mask = self.action_mask(obs, info)
        values = self.combined_values(self.state_index(obs, info), mask)
        return self.flat_action(masked_argmax(values, mask))

    def settings(self) -> dict:
        return {"normalize": self.normalize}

    def apply_settings(self, settings: Mapping) -> None:
        if "normalize" in settings:
            self.normalize = settings["normalize"]
