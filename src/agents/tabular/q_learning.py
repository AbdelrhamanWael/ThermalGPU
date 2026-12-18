"""Off-policy TD(0) Q-Learning with decaying epsilon-greedy exploration (F2).

    Q(s, a) <- Q(s, a) + alpha * [r + gamma * max_a' Q(s', a') - Q(s, a)]

The bootstrap maximum is taken over *valid* actions only (strict action
masking), and ``terminated`` steps do not bootstrap. ``truncated`` steps do:
the episode was cut by the time limit, not by the environment.
"""

from __future__ import annotations

from .base import TabularAgent


class QLearningAgent(TabularAgent):
    name = "q_learning"
    algorithm = "q_learning"

    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None) -> dict:
        state, flat = self._transition(action)
        if state is None:                      # nothing to learn from
            return {}
        if terminated:
            target = self._shaped_reward(reward, info)
        else:
            next_state, mask = self._next_state(next_obs, info)
            target = self._shaped_reward(reward, info) + self.hp.gamma * self._bootstrap_value(next_state, mask)
        metrics = self._apply_td(state, flat, target)
        metrics["target"] = target
        self._maybe_end_episode(terminated, truncated)
        return metrics
