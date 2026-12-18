"""Cooling sub-agent, state discretizer, and zone mapping for F3 MARL.

Provides:
- ``CoolingMode``: discrete zone-level CRAC control modes (5 actions).
- ``zone_partition`` / ``zone_cooling_indices``: consistent Zone A / Zone B split
  matching ``ThermalGPUEnv.get_render_state()``.
- ``CoolingStateDiscretizer``: PDF-aligned compact state encoding with
  ``sizes = (3,) * n_racks + (3, 2, 2)`` (972 states on 4 racks).
- ``CoolingAgent``: sparse tabular Q-Learning sub-agent for cooling control.
- ``FixedCoolingController``: rule-based reactive and balanced HVAC controllers
  for single-agent baselines.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Mapping, Optional

import numpy as np

from ..agents.baselines.base import REACTIVE_THRESHOLDS
from ..agents.tabular.q_learning import QLearningAgent

COOLING_TEMP_EDGES: tuple[float, ...] = (65.0, 80.0)
COOLING_LOAD_EDGES: tuple[float, ...] = (0.35, 0.70)


class CoolingMode(IntEnum):
    """Discrete macro-actions for the cooperative cooling agent."""

    ECO_UNIFORM = 0
    BALANCED_UNIFORM = 1
    BOOST_ZONE_A = 2
    BOOST_ZONE_B = 3
    MAX_EMERGENCY = 4


def zone_partition(n_racks: int) -> tuple[range, range]:
    """Split racks into Zone A and Zone B matching ``get_render_state()``.

    For 4 racks: Zone A = range(0, 2), Zone B = range(2, 4).
    For 2 racks: Zone A = range(0, 1), Zone B = range(1, 2).
    """
    n = int(n_racks)
    if n < 1:
        raise ValueError(f"n_racks must be >= 1, got {n_racks}")
    split = max(1, n // 2)
    return range(0, split), range(split, n)


def zone_cooling_indices(
    mode: int | CoolingMode,
    n_racks: int,
    n_levels: int,
    per_rack_cooling: bool = True,
) -> list[int]:
    """Map a ``CoolingMode`` to cooling level indices for ``apply_cooling()``.

    When ``per_rack_cooling=False``, returns a single-element list as a clean
    global-cooling fallback.
    """
    m = CoolingMode(int(mode))
    n = int(n_racks)
    levels = int(n_levels)
    if n < 1:
        raise ValueError(f"n_racks must be >= 1, got {n_racks}")
    if levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")

    eco_idx = 0
    balanced_idx = max(0, min(levels - 1, (levels - 1) // 2))
    max_idx = levels - 1
    boost_global_idx = min(levels - 1, max(balanced_idx + 1, levels - 2)) if levels >= 3 else max_idx

    if not per_rack_cooling:
        if m == CoolingMode.ECO_UNIFORM:
            return [eco_idx]
        if m == CoolingMode.BALANCED_UNIFORM:
            return [balanced_idx]
        if m in (CoolingMode.BOOST_ZONE_A, CoolingMode.BOOST_ZONE_B):
            return [boost_global_idx]
        return [max_idx]

    zone_a, zone_b = zone_partition(n)
    out = [balanced_idx] * n
    if m == CoolingMode.ECO_UNIFORM:
        out = [eco_idx] * n
    elif m == CoolingMode.BALANCED_UNIFORM:
        out = [balanced_idx] * n
    elif m == CoolingMode.BOOST_ZONE_A:
        for i in zone_a:
            out[i] = max_idx
        for i in zone_b:
            out[i] = balanced_idx
    elif m == CoolingMode.BOOST_ZONE_B:
        for i in zone_a:
            out[i] = balanced_idx
        for i in zone_b:
            out[i] = max_idx
    elif m == CoolingMode.MAX_EMERGENCY:
        out = [max_idx] * n
    return out


def extract_fault_bin(info: Optional[Mapping[str, Any]]) -> int:
    """Return 1 if any rack has degraded cooling efficiency or a full fault."""
    if not info:
        return 0
    cond = info.get("conditions") or {}
    effs = cond.get("cooling_efficiency")
    if effs is not None:
        if any(float(e) < 0.999 for e in effs):
            return 1
    faults = info.get("rack_faults")
    if faults is not None and any(bool(f) for f in faults):
        return 1
    return 0


def extract_tariff_bin(info: Optional[Mapping[str, Any]]) -> int:
    """Return 1 if the environment is on a peak electricity tariff step."""
    if not info:
        return 0
    return 1 if bool(info.get("tariff_is_peak", False)) else 0


class CoolingStateDiscretizer:
    """Compact state encoder for the cooperative cooling agent.

    State tuple: ``(rack_temp_0, ..., rack_temp_{R-1}, load_bin, tariff_bin, fault_bin)``
    Dimension sizes: ``(3,) * n_racks + (3, 2, 2)`` (972 states on 4 racks).
    """

    def __init__(
        self,
        n_racks: int = 4,
        temp_edges: tuple[float, ...] = COOLING_TEMP_EDGES,
        load_edges: tuple[float, ...] = COOLING_LOAD_EDGES,
    ) -> None:
        if int(n_racks) < 1:
            raise ValueError(f"n_racks must be >= 1, got {n_racks}")
        self.n_racks = int(n_racks)
        self.temp_edges = tuple(float(e) for e in temp_edges)
        self.load_edges = tuple(float(e) for e in load_edges)
        self.sizes: tuple[int, ...] = (
            (len(self.temp_edges) + 1,) * self.n_racks
            + (len(self.load_edges) + 1, 2, 2)
        )
        self._n_states = int(np.prod(self.sizes))

    @property
    def n_states(self) -> int:
        return self._n_states

    def _temp_bin(self, temp: float) -> int:
        return int(np.searchsorted(self.temp_edges, float(temp), side="right"))

    def _load_bin(self, mean_util: float) -> int:
        return int(np.searchsorted(self.load_edges, float(mean_util), side="right"))

    def components(self, info: Optional[Mapping[str, Any]]) -> tuple[int, ...]:
        """Extract discrete state tuple from an environment ``info`` dictionary."""
        data = info or {}
        rack_temps = data.get("rack_temps")
        if rack_temps is None:
            racks = data.get("racks") or []
            temps = [max(r.get("temps") or [0.0]) for r in racks]
        else:
            temps = [float(t) for t in rack_temps]
        if len(temps) < self.n_racks:
            temps = temps + [0.0] * (self.n_racks - len(temps))
        temps = temps[: self.n_racks]

        rack_utils = data.get("rack_utils")
        if rack_utils is None:
            racks = data.get("racks") or []
            utils = [
                float(np.mean(r.get("utils") or [0.0])) if r.get("utils") else 0.0
                for r in racks
            ]
        else:
            utils = [float(u) for u in rack_utils]
        mean_util = float(np.mean(utils)) if utils else 0.0

        temp_bins = tuple(self._temp_bin(t) for t in temps)
        load_bin = self._load_bin(mean_util)
        tariff_bin = extract_tariff_bin(data)
        fault_bin = extract_fault_bin(data)
        return temp_bins + (load_bin, tariff_bin, fault_bin)

    def encode(self, info: Optional[Mapping[str, Any]]) -> int:
        """Encode an ``info`` dictionary into a flat integer state index."""
        parts = self.components(info)
        return int(np.ravel_multi_index(parts, self.sizes))

    def decode(self, index: int) -> tuple[int, ...]:
        """Decode a flat integer state index back into its component tuple."""
        idx = int(index)
        if not 0 <= idx < self._n_states:
            raise ValueError(f"state index {idx} out of range [0, {self._n_states})")
        return tuple(int(x) for x in np.unravel_index(idx, self.sizes))


class CoolingAgent(QLearningAgent):
    """Sparse tabular Q-Learning sub-agent for discrete cooling modes."""

    name = "marl_cooling"
    agent_type = "marl"

    def __init__(
        self,
        n_states: int = 972,
        *,
        emergency_temp_override: Optional[float] = None,
        alpha: float = 0.2,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        initial_value: float = 0.0,
        queue_potential: float = 0.0,
        n_step: int = 1,
        seed: int = 0,
        sparse: bool = True,
        auto_decay: bool = True,
    ) -> None:
        super().__init__(
            n_states=int(n_states),
            n_actions=len(CoolingMode),
            action_nvec=(len(CoolingMode),),
            state_sizes=None,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            initial_value=initial_value,
            queue_potential=queue_potential,
            n_step=n_step,
            seed=seed,
            sparse=sparse,
            auto_decay=auto_decay,
        )
        self.emergency_temp_override = (
            float(emergency_temp_override) if emergency_temp_override is not None else None
        )

    def select_action(
        self,
        obs: Any,
        info: Optional[Mapping[str, Any]] = None,
        explore: bool = True,
    ) -> int:
        if self.emergency_temp_override is not None and info is not None:
            rack_temps = info.get("rack_temps")
            if rack_temps is not None and len(rack_temps) > 0:
                if float(np.max(rack_temps)) >= self.emergency_temp_override:
                    state = self.state_index(obs, info)
                    mode = int(CoolingMode.MAX_EMERGENCY)
                    self._last_state = state
                    self._last_flat = mode
                    self._last_queue = self._queue_len(info)
                    return mode
        action = super().select_action(obs, info=info, explore=explore)
        return int(action[0])


class FixedCoolingController:
    """Rule-based cooling controller for single-agent baselines.

    Supports:
    - ``mode="reactive"``: per-rack (or global max) temperature thresholds
      matching ``src.agents.baselines.REACTIVE_THRESHOLDS``.
    - ``mode="balanced"``: constant ``CoolingMode.BALANCED_UNIFORM``.
    """

    def __init__(
        self,
        n_racks: int,
        n_levels: int,
        *,
        per_rack_cooling: bool = True,
        mode: str = "reactive",
        thresholds: tuple[float, ...] = REACTIVE_THRESHOLDS,
    ) -> None:
        if mode not in ("reactive", "balanced"):
            raise ValueError(f"mode must be 'reactive' or 'balanced', got {mode!r}")
        self.n_racks = int(n_racks)
        self.n_levels = int(n_levels)
        self.per_rack_cooling = bool(per_rack_cooling)
        self.mode = mode
        self.thresholds = tuple(float(t) for t in thresholds)

    def _level_for_temp(self, temp: float) -> int:
        level = int(np.searchsorted(self.thresholds, float(temp), side="right"))
        return min(level, self.n_levels - 1)

    def cooling_indices(self, info: Optional[Mapping[str, Any]]) -> list[int]:
        """Return cooling level indices suitable for ``env.apply_cooling()``."""
        if self.mode == "balanced":
            return zone_cooling_indices(
                CoolingMode.BALANCED_UNIFORM,
                self.n_racks,
                self.n_levels,
                per_rack_cooling=self.per_rack_cooling,
            )

        data = info or {}
        rack_temps = data.get("rack_temps")
        if rack_temps is None:
            racks = data.get("racks") or []
            temps = [max(r.get("temps") or [0.0]) for r in racks]
        else:
            temps = [float(t) for t in rack_temps]

        if not temps:
            fallback = self.n_levels - 1
            return [fallback] * (self.n_racks if self.per_rack_cooling else 1)

        if not self.per_rack_cooling:
            return [self._level_for_temp(max(temps))]

        out = [self._level_for_temp(t) for t in temps[: self.n_racks]]
        while len(out) < self.n_racks:
            out.append(self._level_for_temp(max(temps)))
        return out

    def select_mode(self, info: Optional[Mapping[str, Any]]) -> int:
        """Return an approximate ``CoolingMode`` integer representation."""
        if self.mode == "balanced":
            return int(CoolingMode.BALANCED_UNIFORM)
        indices = self.cooling_indices(info)
        if not indices:
            return int(CoolingMode.BALANCED_UNIFORM)
        if all(i == 0 for i in indices):
            return int(CoolingMode.ECO_UNIFORM)
        if all(i == self.n_levels - 1 for i in indices):
            return int(CoolingMode.MAX_EMERGENCY)
        if self.per_rack_cooling and len(indices) >= 2:
            zone_a, zone_b = zone_partition(len(indices))
            mean_a = float(np.mean([indices[i] for i in zone_a]))
            mean_b = float(np.mean([indices[i] for i in zone_b]))
            if mean_a > mean_b:
                return int(CoolingMode.BOOST_ZONE_A)
            if mean_b > mean_a:
                return int(CoolingMode.BOOST_ZONE_B)
        return int(CoolingMode.BALANCED_UNIFORM)


__all__ = [
    "COOLING_LOAD_EDGES",
    "COOLING_TEMP_EDGES",
    "CoolingAgent",
    "CoolingMode",
    "CoolingStateDiscretizer",
    "FixedCoolingController",
    "extract_fault_bin",
    "extract_tariff_bin",
    "zone_cooling_indices",
    "zone_partition",
]
