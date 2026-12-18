"""On-policy SARSA with decaying epsilon-greedy exploration (F2).

    Q(s, a) <- Q(s, a) + alpha * [G_t - Q(s, a)]
    G_t = r + gamma * Q(s', a')

``a'`` is the action the epsilon-greedy policy would actually take in ``s'``.
The agent picks it while building the target and hands it back from the next
``select_action`` call, so the action applied to the environment is the one that
was bootstrapped -- that is what makes the update on-policy.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .base import TabularAgent


class SarsaAgent(TabularAgent):
    name = "sarsa"
    algorithm = "sarsa"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pending: Optional[tuple[int, int]] = None

    def select_action(self, obs, info=None, explore: bool = True) -> np.ndarray:
        state = self.state_index(obs, info)
        if self._pending is not None and self._pending[0] == state:
            flat = self._pending[1]
            self._pending = None
        else:
            flat = self._choose_flat(state, obs, info, explore)
        self._last_state, self._last_flat = state, flat
        self._last_queue = self._queue_len(info)
        return self.flat_action(flat)

    def _bootstrap(self, state: int, mask: np.ndarray, obs, info) -> float:
        flat = self._choose_flat(state, obs, info, explore=True)
        self._pending = (state, flat)
        return float(self.q_values(state)[flat])

    def end_episode(self) -> None:
        super().end_episode()
        self._pending = None
