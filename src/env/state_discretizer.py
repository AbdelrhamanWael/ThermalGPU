"""Tabular state for F2/F4/F5 (TASKS.md F1 deliverable 4).

A thin wrapper over the env's own discretization: the bins live in
``EnvConfig`` (``temp_bin_edges``, ``load_bin_edges``, ``queue_bin_edges``)
and the encoding in ``ThermalGPUEnv.discrete_state()``. This class adds no
logic of its own, so it can never disagree with the env.

    from src.env.state_discretizer import StateDiscretizer

    disc = StateDiscretizer(env)
    q = {}                           # state index -> action values
    s = disc.index()                 # == env.discrete_state_index()
"""

from __future__ import annotations

from .thermal_env import ThermalGPUEnv


class StateDiscretizer:
    def __init__(self, env: ThermalGPUEnv) -> None:
        self.env = env

    def encode(self) -> tuple[int, ...]:
        """Per rack (max-temp bin, load bin), then queue bin, cooling index(es)."""
        return self.env.discrete_state()

    def index(self) -> int:
        """Flat state index in ``[0, n_states)``."""
        return self.env.discrete_state_index()

    @property
    def sizes(self) -> tuple[int, ...]:
        """Number of values each position of ``encode()`` can take."""
        return self.env.discrete_state_sizes

    @property
    def n_states(self) -> int:
        return self.env.n_discrete_states


def discretize(env: ThermalGPUEnv) -> int:
    """Flat tabular state index of ``env`` (same as ``env.discrete_state_index()``)."""
    return env.discrete_state_index()


__all__ = ["StateDiscretizer", "discretize"]
