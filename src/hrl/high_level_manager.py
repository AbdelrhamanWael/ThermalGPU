"""High-level Semi-MDP manager for ThermalGPU hierarchical RL."""
from __future__ import annotations

from enum import IntEnum
from pathlib import Path
from typing import Any

import numpy as np



class OperatingMode(IntEnum):
    """F4 option identifiers; kept local so F4 depends only on the frozen F1 API."""
    ECO_POWER_CAP = 0
    BALANCED_SLA = 1
    MAX_THROUGHPUT = 2


class HighLevelManager:
    """Selects operating-mode options over a compact 18-state macro representation."""

    NUM_TEMP_BINS = 3
    NUM_QUEUE_BINS = 3
    NUM_TARIFF_BINS = 2
    NUM_MACRO_STATES = NUM_TEMP_BINS * NUM_QUEUE_BINS * NUM_TARIFF_BINS  # 18
    NUM_OPTIONS = len(OperatingMode)  # 3

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.985,
        option_horizon: int = 20,
        seed: int | None = 42,
    ) -> None:
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.option_horizon = int(option_horizon)
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((self.NUM_MACRO_STATES, self.NUM_OPTIONS), dtype=np.float64)
        self.total_updates = 0

    @classmethod
    def discretize_macro_state(cls, telemetry: dict[str, Any]) -> int:
        """Map official ThermalGPUEnv info/telemetry to [0, 17]."""
        rack_temps = telemetry.get("rack_temps")
        if rack_temps is None:
            rack_temps = [max(rack.get("temps", [24.0])) for rack in telemetry.get("racks", [])] or [24.0]
        queue_len = int(telemetry.get("queue_len", telemetry.get("queue_length", 0)))
        conditions = telemetry.get("conditions", {})
        if "tariff_is_peak" in telemetry:
            is_peak = bool(telemetry["tariff_is_peak"])
        elif "tariff_multiplier" in telemetry:
            is_peak = float(telemetry["tariff_multiplier"]) > 1.0
        else:
            is_peak = bool(conditions.get("tariff_is_peak", False))

        max_temp = float(np.max(rack_temps))
        if max_temp < 65.0:
            temp_bin = 0  # Cool
        elif max_temp < 80.0:
            temp_bin = 1  # Warm
        else:
            temp_bin = 2  # Hot

        if queue_len <= 2:
            queue_bin = 0  # Low
        elif queue_len <= 5:
            queue_bin = 1  # Medium
        else:
            queue_bin = 2  # High

        tariff_bin = 1 if is_peak else 0
        return int((temp_bin * cls.NUM_QUEUE_BINS + queue_bin) * cls.NUM_TARIFF_BINS + tariff_bin)

    def select_option(self, macro_state: int, explore: bool = True) -> int:
        """Select an OperatingMode option (0..2) using epsilon-greedy exploration."""
        if not 0 <= int(macro_state) < self.NUM_MACRO_STATES:
            raise ValueError(f"macro_state must be in [0, {self.NUM_MACRO_STATES}), got {macro_state}")
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.NUM_OPTIONS))
        q_vals = self.q_table[int(macro_state)]
        best_val = np.max(q_vals)
        best_options = np.flatnonzero(np.isclose(q_vals, best_val))
        return int(self.rng.choice(best_options))

    def update(
        self,
        macro_state: int,
        option: int,
        r_option: float,
        next_macro_state: int,
        tau: int,
        done: bool = False,
    ) -> float:
        """Semi-MDP Q-Learning update with duration-aware discounting gamma ** tau."""
        s = int(macro_state)
        o = int(option)
        s_next = int(next_macro_state)
        duration = max(1, int(tau))

        bootstrap = 0.0 if done else (self.gamma ** duration) * float(np.max(self.q_table[s_next]))
        target = float(r_option) + bootstrap
        td_error = target - float(self.q_table[s, o])
        self.q_table[s, o] += self.alpha * td_error
        self.total_updates += 1
        return float(td_error)

    def decay_epsilon(self) -> float:
        """Decay exploration rate down to epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def save(self, path: str | Path) -> None:
        """Persist manager Q-table to disk as a .npy file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            np.save(f, self.q_table)

    def load(self, path: str | Path) -> None:
        """Load manager Q-table from disk."""
        target = Path(path)
        with target.open("rb") as f:
            loaded = np.load(f)
        if loaded.shape != (self.NUM_MACRO_STATES, self.NUM_OPTIONS):
            raise ValueError(
                f"Expected Q-table shape {(self.NUM_MACRO_STATES, self.NUM_OPTIONS)}, got {loaded.shape}"
            )
        self.q_table = loaded.astype(np.float64, copy=True)
