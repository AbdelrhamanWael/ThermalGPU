"""Majority-voting ensemble (F2).

Every member casts one greedy (masked) vote for an action and the action with
the most weight wins. Ties are broken deterministically -- more weight first,
then the lowest flat action index -- so a run is reproducible and the ensemble
never depends on dictionary ordering.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Optional, Sequence

from .base import EnsembleAgent


class MajorityVotingEnsemble(EnsembleAgent):
    name = "majority_voting"

    def __init__(self, agents, *, weights: Optional[Sequence[float]] = None, env=None) -> None:
        super().__init__(agents, weights=weights, env=env)

    def votes(self, obs, info: Optional[Mapping] = None) -> dict:
        """Flat action -> summed weight of the members that voted for it."""
        tally: dict = defaultdict(float)
        for flat, weight in zip(self.member_actions(obs, info), self.weights):
            tally[int(flat)] += float(weight)
        return dict(tally)

    def winner(self, tally: Mapping) -> int:
        """Highest weight, then lowest action index (deterministic)."""
        if not tally:
            raise ValueError("no votes to count")
        return int(min(tally.items(), key=lambda item: (-item[1], item[0]))[0])

    def select_action(self, obs, info: Optional[Mapping] = None,
                      explore: bool = False) -> np.ndarray:
        return self.flat_action(self.winner(self.votes(obs, info)))
