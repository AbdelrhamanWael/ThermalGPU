"""Semi-MDP options over the frozen Feature 1 ThermalGPUEnv API."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.env import ThermalGPUEnv
from src.hrl.high_level_manager import OperatingMode
from src.hrl.low_level_executor import LowLevelExecutor


class SemiMDPWrapper:
    """Execute a high-level mode for up to K official F1 primitive steps."""

    NUM_LOW_LEVEL_STATES = LowLevelExecutor.NUM_STATES

    def __init__(self, env: ThermalGPUEnv, gamma: float = 0.99,
                 thermal_safety_threshold: float = 85.0) -> None:
        self.env = env
        self.gamma = float(gamma)
        self.thermal_safety_threshold = float(thermal_safety_threshold)
        self.current_state = 0
        self.last_info: dict[str, Any] = {}
        self.active_mode: OperatingMode | None = None
        self.steps_remaining_in_option = 0
        self.episode_reward = 0.0

    @classmethod
    def encode_discrete_state(cls, state: tuple[int, ...], n_racks: int) -> int:
        """Compact official per-rack state tuple into the fixed F4 3,072 bins.

        The official F1 state may have hundreds of thousands of combinations.
        This aggregation preserves hottest rack, average load, queue, cooling,
        and hot-zone category while keeping the F4 Q table practical.
        """
        state = tuple(int(x) for x in state)
        rack_values = state[: 2 * n_racks]
        if len(rack_values) != 2 * n_racks:
            raise ValueError("official discrete_state tuple has unexpected rack layout")
        temp_bins = [rack_values[2 * i] for i in range(n_racks)]
        load_bins = [rack_values[2 * i + 1] for i in range(n_racks)]
        queue_pos = 2 * n_racks
        if len(state) <= queue_pos:
            raise ValueError("official discrete_state tuple is missing queue bin")
        queue_bin = state[queue_pos]
        cooling_bins = state[queue_pos + 1:] or (0,)

        hot_bin = min(3, max(0, max(temp_bins, default=0)))
        load_bin = min(3, max(0, int(round(float(np.mean(load_bins))))))
        queue_bin = min(3, max(0, queue_bin))
        cooling_bin = min(3, max(0, int(round(float(np.mean(cooling_bins))))))
        hottest = max(temp_bins, default=0)
        hot_racks = [i for i, value in enumerate(temp_bins) if value == hottest]
        midpoint = max(1, n_racks // 2)
        if len(hot_racks) > 1 or hottest == 0:
            zone_bin = 2
        else:
            zone_bin = 0 if hot_racks[0] < midpoint else 1
        # 4 * 4 * 4 * 4 * 3 = 3,072 states.
        index = ((((hot_bin * 4 + load_bin) * 4 + queue_bin) * 4 + cooling_bin) * 3 + zone_bin)
        return int(index)

    def _state(self) -> int:
        return self.encode_discrete_state(self.env.discrete_state(), self.env.cfg.n_racks)

    def get_action_mask(self) -> np.ndarray:
        """Build scheduler validity from documented F1 rack/queue state.

        F1's frozen API does not expose a mask method. Its public placement
        contract says busy/offline placements are invalid, so this adapter
        derives the placement mask from rack_view()/dc.gpu().availability.
        Slot 5 remains false for the legacy F4 six-action table; F1 has no
        live-migration action.
        """
        native = getattr(self.env, "get_action_mask", None)
        n_targets = int(self.env.n_targets)
        count = max(LowLevelExecutor.NUM_ACTIONS, n_targets + 1)
        self.executor.ensure_action_count(count) if hasattr(self, "executor") and self.executor else None
        mask = np.zeros(count, dtype=np.int8)
        queue_empty = not bool(self.env.queue)
        if queue_empty:
            mask[:n_targets] = 1  # documented valid no-op when no job is queued
        elif self.env.cfg.placement == "rack":
            for rack_id in range(n_targets):
                view = self.env.rack_view(rack_id)
                mask[rack_id] = int(view["free_gpus"] > 0)
        else:
            for gpu_id in range(n_targets):
                mask[gpu_id] = int(bool(self.env.dc.gpu(gpu_id).available))
        mask[self.env.defer_action] = 1

        # Future compatible native masks, if F1 adds one without changing the
        # documented action representation. Never enable actions F1 can't take.
        if callable(native):
            candidate = np.asarray(native(), dtype=np.int8).reshape(-1)
            usable = min(candidate.size, n_targets + 1)
            mask[:usable] &= candidate[:usable]
            mask[self.env.defer_action] = 1
        return mask

    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        _, info = self.env.reset(seed=seed)
        self.current_state = self._state()
        self.last_info = dict(info)
        self.active_mode = None
        self.steps_remaining_in_option = 0
        self.episode_reward = 0.0
        info = dict(info)
        info["hrl_active_mode"] = None
        info["hrl_total_reward"] = 0.0
        return self.current_state, info

    def step_option(self, option: int | OperatingMode, executor: LowLevelExecutor,
                    max_duration: int = 20, explore: bool = True):
        if max_duration < 1:
            raise ValueError("max_duration must be >= 1")
        mode = OperatingMode(int(option))
        self.active_mode = mode
        self.last_info["hrl_active_mode"] = mode.name
        executor.set_mode(mode)
        executor.ensure_action_count(max(LowLevelExecutor.NUM_ACTIONS, self.env.n_targets + 1))

        discounted_reward = 0.0
        tau = 0
        terminated = truncated = early_terminated = False
        throttled_steps = 0
        info = dict(self.last_info)

        for k in range(int(max_duration)):
            self.steps_remaining_in_option = int(max_duration) - k
            action_mask = self.get_action_mask()
            action = executor.select_action(self.current_state, action_mask, explore=explore, mode=mode)
            cooling = executor.select_cooling_action(info, mode=mode, env=self.env)
            cooling_values = cooling if isinstance(cooling, (list, tuple, np.ndarray)) else [cooling]
            action_array = np.asarray([action, *cooling_values], dtype=np.int64)
            if not self.env.action_space.contains(action_array):
                raise ValueError(f"HRL produced invalid MultiDiscrete action {action_array.tolist()}")

            next_obs, reward, terminated, truncated, raw_info = self.env.step(action_array)
            info = dict(raw_info)
            discounted_reward += (self.gamma ** k) * float(reward)
            self.episode_reward += float(reward)
            tau = k + 1
            temps = np.asarray(info.get("rack_temps", []), dtype=float)
            throttled_steps += int(np.sum(temps >= 83.0))
            next_state = self._state()
            next_mask = None if (terminated or truncated) else self.get_action_mask()

            if explore:
                cool_scalar = int(np.max(cooling_values)) if cooling_values else 0
                executor.update(
                    state=self.current_state, action=action, reward=float(reward),
                    next_state=next_state, done=bool(terminated or truncated),
                    next_action_mask=next_mask, mode=mode, info=info,
                    cooling_action=cool_scalar,
                )
            self.current_state = next_state
            self.last_info = dict(info)
            if terminated or truncated:
                break
            if mode == OperatingMode.ECO_POWER_CAP and temps.size and float(np.max(temps)) >= self.thermal_safety_threshold:
                early_terminated = True
                break

        self.steps_remaining_in_option = 0
        info.update({
            "hrl_active_mode": mode.name,
            "hrl_total_reward": float(self.episode_reward),
            "early_option_termination": bool(early_terminated),
            "option_duration": int(tau),
            "option_mode": mode.name,
            "option_throttled_racks": int(throttled_steps),
        })
        self.last_info = dict(info)
        return self.current_state, float(discounted_reward), int(tau), bool(terminated), bool(truncated), info

    def get_status_metadata(self) -> dict[str, Any]:
        """F6-friendly active option telemetry."""
        return {
            "active_hrl_mode": self.active_mode.name if self.active_mode is not None else None,
            "steps_remaining_in_option": int(self.steps_remaining_in_option),
        }
