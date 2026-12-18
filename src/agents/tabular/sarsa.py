"""On-policy TD(0) SARSA with decaying epsilon-greedy exploration (F2).

    Q(s, a) <- Q(s, a) + alpha * [r + gamma * Q(s', a') - Q(s, a)]

``a'`` is the action the epsilon-greedy policy would actually take in ``s'``.
The agent picks it inside ``update`` and hands it back from the next
``select_action`` call, so the action really applied to the environment is the
one that was bootstrapped -- that is what makes the update on-policy.
"""

from __future__ import annotations

from typing import Optional

from .base import TabularAgent


class SarsaAgent(TabularAgent):
    name = "sarsa"
    algorithm = "sarsa"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._pending: Optional[tuple[int, int]] = None

    def select_action(self, obs, info=None, explore: bool = True):
        state = self.state_index(obs, info)
        if self._pending is not None and self._pending[0] == state:
            flat = self._pending[1]
            self._pending = None
        else:
            flat = self._choose_flat(state, obs, info, explore)
        self._last_state, self._last_flat = state, flat
        return self.flat_action(flat)

    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None) -> dict:
        state, flat = self._transition(action)
        if state is None:                      # nothing to learn from
            return {}
        if terminated:
            target = self._shaped_reward(reward, info)
            self._pending = None
        else:
            next_state, mask = self._next_state(next_obs, info)
            next_flat = self._choose_flat(next_state, next_obs, info, explore=True)
            self._pending = (next_state, next_flat)
            target = self._shaped_reward(reward, info) + self.hp.gamma * float(self.q_values(next_state)[next_flat])
        metrics = self._apply_td(state, flat, target)
        metrics["target"] = target
        self._maybe_end_episode(terminated, truncated)
        return metrics

    def end_episode(self) -> None:
        super().end_episode()
        self._pending = None
