"""Low-level subgoal-conditioned executor for ThermalGPU hierarchical RL."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.interfaces.agent_contract import BaseAgent
from src.interfaces.env_contract import CoolingAction, OperatingMode, RenderState


class LowLevelExecutor(BaseAgent):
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
        mask = np.asarray(action_mask, dtype=bool).reshape(self.NUM_ACTIONS)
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
        render_state: RenderState,
        mode: int | OperatingMode | None = None,
    ) -> int:
        """Return a CoolingAction (0..4) aligned with the active OperatingMode."""
        active_mode = self._resolve_mode(mode)
        temps = np.asarray(render_state.rack_temps, dtype=float)
        max_temp = float(np.max(temps))
        zone_a_max = float(np.max(temps[:2]))
        zone_b_max = float(np.max(temps[2:]))

        # Thermal emergency override across all modes
        if max_temp >= 88.0:
            return int(CoolingAction.MAX_EMERGENCY)

        if active_mode == OperatingMode.ECO_POWER_CAP:
            if max_temp < 72.0:
                return int(CoolingAction.ECO_UNIFORM)
            return int(CoolingAction.BALANCED_UNIFORM)

        if active_mode == OperatingMode.BALANCED_SLA:
            if zone_a_max >= 72.0 and zone_a_max - zone_b_max >= 4.0:
                return int(CoolingAction.BOOST_ZONE_A)
            if zone_b_max >= 72.0 and zone_b_max - zone_a_max >= 4.0:
                return int(CoolingAction.BOOST_ZONE_B)
            if max_temp >= 65.0:
                return int(CoolingAction.BALANCED_UNIFORM)
            return int(CoolingAction.ECO_UNIFORM)

        # OperatingMode.MAX_THROUGHPUT: proactive cooling to avoid throttling
        if max_temp >= 82.0:
            return int(CoolingAction.MAX_EMERGENCY)
        if zone_a_max >= 70.0 and zone_a_max >= zone_b_max:
            return int(CoolingAction.BOOST_ZONE_A)
        if zone_b_max >= 70.0 and zone_b_max > zone_a_max:
            return int(CoolingAction.BOOST_ZONE_B)
        return int(CoolingAction.BALANCED_UNIFORM)

    def compute_intrinsic_reward(
        self,
        mode: int | OperatingMode,
        action: int,
        cooling_action: int | None = None,
        render_state: RenderState | None = None,
        info: dict[str, Any] | None = None,
    ) -> float:
        """Lightweight subgoal-conditioned intrinsic reward shaping."""
        resolved_mode = OperatingMode(int(mode))
        shaping = 0.0

        cooling_kw = float(info.get("cooling_power_kw", 0.0)) if info else 0.0
        queue_len = int(info.get("queue_length", render_state.pending_queue_len if render_state else 0)) if info else (
            render_state.pending_queue_len if render_state else 0
        )
        max_temp = float(np.max(info["rack_temps"])) if info and "rack_temps" in info else (
            float(np.max(render_state.rack_temps)) if render_state else 24.0
        )

        if resolved_mode == OperatingMode.ECO_POWER_CAP:
            # Reward energy conservation and eco cooling without stalling the queue
            if cooling_action == int(CoolingAction.ECO_UNIFORM):
                shaping += 0.4
            elif cooling_action == int(CoolingAction.MAX_EMERGENCY):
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
        render_state: RenderState | None = None,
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
            resolved_mode, a, cooling_action=cooling_action, render_state=render_state, info=info
        )
        shaped_reward = float(reward) + intrinsic

        if done:
            max_next_q = 0.0
        elif next_action_mask is not None:
            valid_next = np.flatnonzero(np.asarray(next_action_mask, dtype=bool).reshape(self.NUM_ACTIONS))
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
        expected = (self.NUM_MODES, self.NUM_STATES, self.NUM_ACTIONS)
        if loaded.shape != expected:
            raise ValueError(f"Expected Q-table shape {expected}, got {loaded.shape}")
        self.q_table = loaded.astype(np.float64, copy=True)

    def get_status_metadata(self) -> dict[str, Any]:
        """Return status metadata for logging and GUI integration."""
        return {
            "name": self.name,
            "active_mode": self.active_mode.name,
            "epsilon": float(self.epsilon),
            "total_updates": int(self.total_updates),
        }
