"""Expected SARSA with decaying epsilon-greedy exploration (F2).

    Q(s, a) <- Q(s, a) + alpha * [G_t - Q(s, a)]
    G_t = r + gamma * sum_a' pi(a'|s') Q(s', a')

``pi`` is the epsilon-greedy distribution over the *valid* actions of ``s'``
(``(1 - eps) + eps / n`` on the greedy action, ``eps / n`` on the rest), so the
target is the expectation over the same policy SARSA samples one action from.
That makes it lower variance than SARSA and, unlike Q-Learning, it does not
assume a greedy next action when valuing a state.
"""

from __future__ import annotations

import numpy as np

from ..masking import epsilon_greedy_probs
from .base import TabularAgent


class ExpectedSarsaAgent(TabularAgent):
    name = "expected_sarsa"
    algorithm = "expected_sarsa"

    def _bootstrap(self, state: int, mask: np.ndarray, obs, info) -> float:
        q_next = self.q_values(state)
        return float(np.dot(epsilon_greedy_probs(q_next, mask, self.epsilon), q_next))
