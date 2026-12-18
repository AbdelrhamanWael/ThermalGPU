"""Low-level subgoal-conditioned executor for ThermalGPU hierarchical RL."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.hrl.high_level_manager import OperatingMode


class LowLevelExecutor:
    """Subgoal-conditioned tabular Q-learning executor over (mode, state, action)."""

    NUM_MODES = len(OperatingMode)  # 3
    NUM_STATES = 3072
    NUM_ACTIONS = 6

    def __init__(
        self,
        alpha: float = 0.15,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        intrinsic_weight: float = 0.25,
        seed: int | None = 42,
    ) -> None:
        self.name = "HRL-LowLevelExecutor"
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.intrinsic_weight = float(intrinsic_weight)
        self.rng = np.random.default_rng(seed)
        self.active_mode = OperatingMode.BALANCED_SLA
        self.q_table = np.zeros((self.NUM_MODES, self.NUM_STATES, self.NUM_ACTIONS), dtype=np.float64)
        self.total_updates = 0

    def set_mode(self, mode: int | OperatingMode) -> None:
        """Set the active OperatingMode subgoal."""
        self.active_mode = OperatingMode(int(mode))

    def _resolve_mode(self, mode: int | OperatingMode | None) -> OperatingMode:
        return self.active_mode if mode is None else OperatingMode(int(mode))

    def select_action(
        self,
        state: int,
        action_mask: np.ndarray,
        explore: bool = False,
        mode: int | OperatingMode | None = None,
    ) -> int:
        """Select a valid primitive scheduler action strictly respecting action_mask."""
        mask = np.asarray(action_mask, dtype=bool).reshape(-1)
        self.ensure_action_count(mask.size)
        valid_actions = np.flatnonzero(mask)
        if len(valid_actions) == 0:
            raise ValueError("action_mask contains no valid actions")

        active_mode = int(self._resolve_mode(mode))
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid_actions))

        q_valid = self.q_table[active_mode, int(state), valid_actions]
        max_q = np.max(q_valid)
        best_indices = np.flatnonzero(np.isclose(q_valid, max_q))
        return int(valid_actions[int(self.rng.choice(best_indices))])

    def select_cooling_action(
        self,
        telemetry: dict[str, Any],
        mode: int | OperatingMode | None = None,
        env=None,
    ) -> int | list[int]:
        """Choose official F1 cooling-level indices from info/rack telemetry."""
        active_mode = self._resolve_mode(mode)
        racks = telemetry.get("racks", [])
        temps = np.asarray(telemetry.get("rack_temps", [max(r.get("temps", [25.0])) for r in racks] or [25.0]), dtype=float)
        n_levels = len(env.cfg.cooling_levels) if env is not None else 4
        highest = n_levels - 1

        def choose(temp: float) -> int:
            # Thermal protection takes precedence over the selected objective.
            if temp >= 88.0:
                return highest
            if active_mode == OperatingMode.ECO_POWER_CAP:
                return 0 if temp < 72.0 else min(1, highest)
            if active_mode == OperatingMode.BALANCED_SLA:
                return 0 if temp < 60.0 else min(1, highest) if temp < 72.0 else highest
            return min(1, highest) if temp < 65.0 else highest

        if env is not None and env.cfg.per_rack_cooling:
            per_rack = [choose(float(t)) for t in temps]
            return per_rack
        return choose(float(np.max(temps)))

    def ensure_action_count(self, count: int) -> None:
        """Grow the scheduler head of the Q table for non-default F1 topologies."""
        count = max(1, int(count))
        if count <= self.q_table.shape[2]:
            return
        expanded = np.zeros((self.NUM_MODES, self.NUM_STATES, count), dtype=np.float64)
        expanded[:, :, : self.q_table.shape[2]] = self.q_table
        self.q_table = expanded

    def compute_intrinsic_reward(
        self,
        mode: int | OperatingMode,
        action: int,
        cooling_action: int | None = None,
        info: dict[str, Any] | None = None,
    ) -> float:
        """Lightweight subgoal-conditioned intrinsic reward shaping."""
        resolved_mode = OperatingMode(int(mode))
        shaping = 0.0

        info = info or {}
        cooling_kw = float(info.get("cooling_power_kw", 0.0))
        queue_len = int(info.get("queue_len", info.get("queue_length", 0)))
        if "rack_temps" in info:
            max_temp = float(np.max(info["rack_temps"]))
        else:
            max_temp = max((max(r.get("temps", [24.0])) for r in info.get("racks", [])), default=24.0)

        if resolved_mode == OperatingMode.ECO_POWER_CAP:
            # Reward energy conservation and eco cooling without stalling the queue
            if cooling_action == 0:
                shaping += 0.4
            elif cooling_action is not None and cooling_action >= 3:
                shaping -= 0.4
            shaping -= 0.05 * cooling_kw
            if queue_len >= 6 and int(action) == 4:
                shaping -= 0.2
        elif resolved_mode == OperatingMode.BALANCED_SLA:
            # Reward keeping temperatures safe without excessive queue buildup
            if max_temp < 80.0:
                shaping += 0.25
            else:
                shaping -= 0.4
            shaping -= 0.05 * queue_len
        elif resolved_mode == OperatingMode.MAX_THROUGHPUT:
            # Reward immediate rack placement and penalize idle deferral
            if 0 <= int(action) <= 3:
                shaping += 0.5
            elif int(action) == 4:
                shaping -= 0.4
            shaping -= 0.1 * queue_len

        return float(self.intrinsic_weight * np.clip(shaping, -1.0, 1.0))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool,
        next_action_mask: np.ndarray | None = None,
        mode: int | OperatingMode | None = None,
        info: dict[str, Any] | None = None,
        cooling_action: int | None = None,
    ) -> float:
        """Update subgoal-conditioned Q-value for (mode, state, action)."""
        resolved_mode = self._resolve_mode(mode)
        m = int(resolved_mode)
        s = int(state)
        a = int(action)
        s_next = int(next_state)

        intrinsic = self.compute_intrinsic_reward(
            resolved_mode, a, cooling_action=cooling_action, info=info
        )
        shaped_reward = float(reward) + intrinsic

        if done:
            max_next_q = 0.0
        elif next_action_mask is not None:
            next_mask = np.asarray(next_action_mask, dtype=bool).reshape(-1)
            self.ensure_action_count(next_mask.size)
            valid_next = np.flatnonzero(next_mask)
            max_next_q = float(np.max(self.q_table[m, s_next, valid_next])) if len(valid_next) > 0 else 0.0
        else:
            max_next_q = float(np.max(self.q_table[m, s_next]))

        target = shaped_reward + self.gamma * max_next_q
        td_error = target - float(self.q_table[m, s, a])
        self.q_table[m, s, a] += self.alpha * td_error
        self.total_updates += 1
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return float(td_error)

    def save(self, path: str | Path) -> None:
        """Persist executor 3D Q-table to disk as a .npy file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            np.save(f, self.q_table)

    def load(self, path: str | Path) -> None:
        """Load executor 3D Q-table from disk."""
        target = Path(path)
        with target.open("rb") as f:
            loaded = np.load(f)
        if loaded.ndim != 3 or loaded.shape[:2] != (self.NUM_MODES, self.NUM_STATES) or loaded.shape[2] < self.NUM_ACTIONS:
            raise ValueError(f"Expected Q-table shape ({self.NUM_MODES}, {self.NUM_STATES}, >= {self.NUM_ACTIONS}), got {loaded.shape}")
        self.q_table = loaded.astype(np.float64, copy=True)

    def get_status_metadata(self) -> dict[str, Any]:
        """Return status metadata for logging and GUI integration."""
        return {
            "name": self.name,
            "active_mode": self.active_mode.name,
            "epsilon": float(self.epsilon),
            "total_updates": int(self.total_updates),
        }
