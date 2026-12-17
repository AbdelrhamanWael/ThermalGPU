"""Two-level Semi-MDP wrapper over ThermalEnv for temporal abstraction."""
from __future__ import annotations

from typing import Any

import numpy as np

from src.env.thermal_env import ThermalEnv
from src.hrl.low_level_executor import LowLevelExecutor
from src.interfaces.env_contract import OperatingMode


class SemiMDPWrapper:
    """Executes temporally extended options over ThermalEnv."""

    def __init__(
        self,
        env: ThermalEnv,
        gamma: float = 0.99,
        thermal_safety_threshold: float = 85.0,
    ) -> None:
        self.env = env
        self.gamma = float(gamma)
        self.thermal_safety_threshold = float(thermal_safety_threshold)
        self.current_state: int = 0
        self.last_info: dict[str, Any] = {}
        self.active_mode: OperatingMode | None = None
        self.steps_remaining_in_option: int = 0

    def reset(self, seed: int | None = None) -> tuple[int, dict[str, Any]]:
        """Reset underlying ThermalEnv and Semi-MDP option state."""
        state, info = self.env.reset(seed=seed)
        self.current_state = int(state)
        self.last_info = dict(info)
        self.active_mode = None
        self.steps_remaining_in_option = 0
        self.env.active_hrl_mode = None
        return self.current_state, info

    def step_option(
        self,
        option: int | OperatingMode,
        executor: LowLevelExecutor,
        max_duration: int = 20,
        explore: bool = True,
    ) -> tuple[int, float, int, bool, bool, dict[str, Any]]:
        """Run one macro-option for up to max_duration primitive steps."""
        if max_duration < 1:
            raise ValueError("max_duration must be >= 1")

        mode = OperatingMode(int(option))
        self.active_mode = mode
        self.env.active_hrl_mode = mode.name
        executor.set_mode(mode)

        discounted_reward = 0.0
        tau = 0
        terminated = False
        truncated = False
        early_terminated = False
        throttled_steps = 0
        info: dict[str, Any] = dict(self.last_info)

        for k in range(int(max_duration)):
            self.steps_remaining_in_option = int(max_duration) - k
            action_mask = self.env.get_action_mask()
            if not np.any(action_mask):
                truncated = True
                early_terminated = True
                break
            render_state = self.env.get_render_state()

            action = executor.select_action(
                self.current_state,
                action_mask,
                explore=explore,
                mode=mode,
            )
            cooling_action = executor.select_cooling_action(render_state, mode=mode)

            next_state, reward, terminated, truncated, info = self.env.step(
                action, cooling_action=cooling_action
            )

            discounted_reward += (self.gamma ** k) * float(reward)
            tau = k + 1
            throttled_steps += int(np.sum(np.asarray(info["rack_temps"]) >= 80.0))

            if explore:
                next_mask = None if (terminated or truncated) else self.env.get_action_mask()
                executor.update(
                    state=self.current_state,
                    action=action,
                    reward=float(reward),
                    next_state=int(next_state),
                    done=bool(terminated or truncated),
                    next_action_mask=next_mask,
                    mode=mode,
                    render_state=render_state,
                    info=info,
                    cooling_action=cooling_action,
                )

            self.current_state = int(next_state)
            self.last_info = dict(info)

            if terminated or truncated:
                break

            max_temp = float(np.max(info["rack_temps"]))
            if mode == OperatingMode.ECO_POWER_CAP and max_temp >= self.thermal_safety_threshold:
                early_terminated = True
                break

        self.steps_remaining_in_option = 0
        info["early_option_termination"] = early_terminated
        info["option_duration"] = tau
        info["option_mode"] = mode.name
        info["option_throttled_racks"] = throttled_steps

        return (
            self.current_state,
            float(discounted_reward),
            int(tau),
            bool(terminated),
            bool(truncated),
            info,
        )

    def get_status_metadata(self) -> dict[str, Any]:
        """Expose active HRL mode and remaining option steps for the F6 GUI."""
        return {
            "active_hrl_mode": self.active_mode.name if self.active_mode is not None else None,
            "steps_remaining_in_option": int(self.steps_remaining_in_option),
        }
