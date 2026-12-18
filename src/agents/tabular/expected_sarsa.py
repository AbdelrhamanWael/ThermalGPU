"""Expected SARSA (F2): bootstrap on the expectation under the current policy.

    Q(s, a) <- Q(s, a) + alpha * [r + gamma * sum_a' pi(a'|s') Q(s', a') - Q(s, a)]

with ``pi`` the epsilon-greedy distribution over the valid actions of ``s'``
(``(1 - eps) + eps / n`` on the greedy action, ``eps / n`` on the rest). Lower
variance than SARSA because it does not depend on the sampled ``a'``.
"""

from __future__ import annotations

import numpy as np

from ..masking import epsilon_greedy_probs
from .base import TabularAgent


class ExpectedSarsaAgent(TabularAgent):
    name = "expected_sarsa"
    algorithm = "expected_sarsa"

    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None) -> dict:
        state, flat = self._transition(action)
        if state is None:                      # nothing to learn from
            return {}
        if terminated:
            target = self._shaped_reward(reward, info)
        else:
            next_state, mask = self._next_state(next_obs, info)
            q_next = self.q_values(next_state)
            probs = epsilon_greedy_probs(q_next, mask, self.epsilon)
            target = self._shaped_reward(reward, info) + self.hp.gamma * float(np.dot(probs, q_next))
        metrics = self._apply_td(state, flat, target)
        metrics["target"] = target
        self._maybe_end_episode(terminated, truncated)
        return metrics
