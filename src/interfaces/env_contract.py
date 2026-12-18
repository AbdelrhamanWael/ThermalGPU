"""Environment contract shared by F1-F6 (INTEGRATION.md section 1.1).

This describes the merged F1 environment, ``src.env.ThermalGPUEnv``, as it
is: the signatures below are copied from ``src/env/thermal_env.py``. Wrappers
(F3 MARL, F4 Semi-MDP, F5 drift) should expose the same surface so agents and
the GUI can treat them alike.

    from src.interfaces.env_contract import ThermalEnvContract, REQUIRED_INFO_KEYS

    assert isinstance(env, ThermalEnvContract)
    obs, info = env.reset(seed=0)
    assert all(k in info for k in REQUIRED_INFO_KEYS)

Note: ``isinstance`` on a runtime-checkable Protocol only checks that the
names exist, not their parameters; ``tests/test_contracts.py`` compares the
signatures as well.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence, TypedDict, runtime_checkable

import gymnasium as gym
import numpy as np

# Keys every reset()/step() info dict must contain (INTEGRATION.md 1.1).
REQUIRED_INFO_KEYS: tuple[str, ...] = (
    "rack_temps",        # np.ndarray (n_racks,), hottest GPU per rack, deg C
    "rack_utils",        # np.ndarray (n_racks,), mean GPU utilization per rack, [0, 1]
    "cooling_power_kw",  # float, cooling power during the last step
    "compute_power_kw",  # float, GPU power during the last step (0.0 after reset)
    "queue_length",      # int, jobs waiting
    "sla_violations",    # int, GPUs that hit t_max during the last step
    "pue",               # float, episode PUE so far
    "step_index",        # int, steps taken in this episode
)


class StateSnapshot(TypedDict):
    """Full continuous state from ``env.get_state_snapshot()`` (GUI, MARL, drift).

    Read from the live env at call time. Every key that also appears in
    ``info`` holds the same value as the ``info`` returned by the last
    ``reset()``/``step()``: power is the last step's average (compute power is
    0.0 right after ``reset()``) and ``sla_violations`` counts the last step
    only, while ``total_violations`` is the episode total.
    """

    step_index: int                    # steps taken in this episode
    t: int                             # same as step_index (env.t)
    max_steps: int                     # episode length (truncation point)
    ambient_temp: float                # current room temperature, deg C
    rack_temps: np.ndarray             # (n_racks,) hottest GPU per rack, deg C
    rack_inlet_temps: np.ndarray       # (n_racks,) rack inlet air, deg C
    rack_cooling_levels: np.ndarray    # (n_racks,) cooling level in [0, 1]
    rack_utils: np.ndarray             # (n_racks,) mean GPU utilization, [0, 1]
    free_gpus: int                     # GPUs that can take a job (whole room)
    throttled_gpus: int                # GPUs currently throttled
    offline_gpus: int                  # GPUs tripped offline
    cooling_power_kw: float            # cooling power during the last step
    compute_power_kw: float            # GPU power during the last step (0.0 after reset)
    pue: float                         # episode PUE so far
    queue_length: int                  # jobs waiting
    running_jobs: int                  # jobs on GPUs
    jobs_completed: int                # jobs finished this episode
    total_violations: int              # GPUs that hit t_max this episode
    sla_violations: int                # GPUs that hit t_max during the last step
    conditions: dict[str, Any]         # ambient, cooling efficiency, events (copy)
    discrete_state: tuple[int, ...]    # env.discrete_state()
    tariff_multiplier: float           # energy price of the last step billed (1.0 = off/after reset)
    tariff_is_peak: bool               # the last step was billed at peak
    next_tariff_multiplier: float      # energy price the next action will pay


STATE_SNAPSHOT_KEYS: tuple[str, ...] = tuple(StateSnapshot.__annotations__)


@runtime_checkable
class ThermalEnvContract(Protocol):
    """What ``ThermalGPUEnv`` implements and what F2-F6 may rely on."""

    observation_space: gym.Space
    action_space: gym.Space
    discrete_state_sizes: tuple[int, ...]

    # --- Gymnasium API -----------------------------------------------------
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """-> (obs, info)"""
        ...

    def step(self, action):
        """-> (obs, reward, terminated, truncated, info)"""
        ...

    # --- tabular state -----------------------------------------------------
    def discrete_state(self) -> tuple[int, ...]: ...

    def discrete_state_index(self) -> int: ...

    @property
    def n_discrete_states(self) -> int: ...

    # --- hooks (step() == apply_cooling + place_job + advance) ---------------
    def apply_cooling(self, cooling_idx: Sequence[int] | int) -> None: ...

    def place_job(self, target: int) -> bool: ...

    def advance(self, invalid: bool = False):
        """-> (obs, reward, terminated, truncated, info)"""
        ...

    def rack_view(self, rack_id: int) -> dict: ...

    def set_ambient(self, temp: float) -> None: ...

    def get_state_snapshot(self) -> StateSnapshot: ...


__all__ = [
    "REQUIRED_INFO_KEYS",
    "STATE_SNAPSHOT_KEYS",
    "StateSnapshot",
    "ThermalEnvContract",
]
