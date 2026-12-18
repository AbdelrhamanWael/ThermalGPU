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

from typing import Optional, Sequence

import numpy as np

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


class CompactStateDiscretizer:
    """The 768-state aggregation of ``env.discrete_state()`` used by F4.

    Mirrors ``SemiMDPWrapper.encode_discrete_state`` in ``src/hrl`` exactly
    (``tests/test_compact_discretizer.py`` pins the two together). The logic
    is duplicated on purpose: ``src.env`` must not import ``src.hrl``.

        hot     (4)  max rack temp bin, clamped to 0..3
        load    (4)  round(mean rack load bin), clamped to 0..3
        queue   (4)  queue bin, clamped to 0..3
        cooling (4)  round(mean cooling index), clamped to 0..3
        zone    (3)  2 if several racks share the hottest bin or it is 0,
                     else 0 if that rack is in the first half, 1 otherwise

        index = (((hot*4 + load)*4 + queue)*4 + cooling)*3 + zone

    ``round`` is Python's (halves go to the even number), as in F4. The five
    components span indices 0-767. The env's own ``discrete_state()`` is not
    changed.
    """

    SIZES: tuple[int, ...] = (4, 4, 4, 4, 3)
    N_STATES = 768
    F4_TABLE_SIZE = 3072   # legacy: F4 allocates 4x more rows than are reachable;
                           # q_table[:, :CompactStateDiscretizer.N_STATES] slices an existing checkpoint

    def __init__(self, env: Optional[ThermalGPUEnv] = None, n_racks: int = 4) -> None:
        self.env = env
        self.n_racks = int(env.cfg.n_racks) if env is not None else int(n_racks)
        if self.n_racks < 1:
            raise ValueError("n_racks must be >= 1")

    @classmethod
    def from_env(cls, env: ThermalGPUEnv) -> "CompactStateDiscretizer":
        return cls(env)

    @property
    def sizes(self) -> tuple[int, ...]:
        return self.SIZES

    @property
    def n_states(self) -> int:
        return self.N_STATES

    def components(self, state: Optional[Sequence[int]] = None) -> tuple[int, int, int, int, int]:
        """(hot, load, queue, cooling, zone) of ``state`` (default: the env's current one).

        ``state`` is an ``env.discrete_state()`` tuple: (temp, load) per rack,
        the queue bin, then one global cooling index or one per rack.
        """
        if state is None:
            if self.env is None:
                raise ValueError("no state given and no env to read it from")
            state = self.env.discrete_state()
        state = tuple(int(x) for x in state)
        n = self.n_racks
        if len(state) not in (2 * n + 2, 3 * n + 1):
            raise ValueError(f"discrete_state for {n} racks has length {2 * n + 2} or "
                             f"{3 * n + 1}, got {len(state)}")
        temp_bins = list(state[0:2 * n:2])
        load_bins = list(state[1:2 * n:2])
        cooling_bins = state[2 * n + 1:] or (0,)       # F4's fallback (unreachable with the length rule)

        hottest = max(temp_bins)
        hot = min(3, max(0, hottest))
        load = min(3, max(0, int(round(float(np.mean(load_bins))))))
        queue = min(3, max(0, state[2 * n]))
        cooling = min(3, max(0, int(round(float(np.mean(cooling_bins))))))
        hot_racks = [i for i, v in enumerate(temp_bins) if v == hottest]
        if len(hot_racks) > 1 or hottest == 0:
            zone = 2
        else:
            zone = 0 if hot_racks[0] < max(1, n // 2) else 1
        return hot, load, queue, cooling, zone

    def encode(self, state: Optional[Sequence[int]] = None) -> int:
        """Index in ``[0, 768)``; ``state=None`` reads ``self.env.discrete_state()``."""
        hot, load, queue, cooling, zone = self.components(state)
        return (((hot * 4 + load) * 4 + queue) * 4 + cooling) * 3 + zone

    def decode(self, index: int) -> tuple[int, int, int, int, int]:
        """(hot, load, queue, cooling, zone) of an index."""
        index = int(index)
        if not 0 <= index < self.N_STATES:
            raise ValueError(f"index {index} out of range [0, {self.N_STATES})")
        return tuple(int(c) for c in np.unravel_index(index, self.SIZES))


__all__ = ["CompactStateDiscretizer", "StateDiscretizer", "discretize"]
