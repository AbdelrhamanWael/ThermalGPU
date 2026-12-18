"""Off-policy Q-Learning with decaying epsilon-greedy exploration (F2).

    Q(s, a) <- Q(s, a) + alpha * [G_t - Q(s, a)]

``G_t`` is the ``n_step``-step return (one step by default) bootstrapping on
``max_a' Q(s', a')`` over the valid actions only, so a placement on a full or
offline target never leaks into the target value. ``terminated`` transitions do
not bootstrap; ``truncated`` ones do, because the episode was cut by the time
limit rather than by the environment.
"""

from __future__ import annotations

from .base import TabularAgent


class QLearningAgent(TabularAgent):
    name = "q_learning"
    algorithm = "q_learning"
