"""Joint training and evaluation for Two-Level Semi-MDP HRL."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.env.thermal_env import ThermalEnv
from src.hrl.high_level_manager import HighLevelManager
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper
from src.interfaces.env_contract import OperatingMode


class HRLTrainer:
    """Jointly trains HighLevelManager and LowLevelExecutor over SemiMDPWrapper."""

    MANAGER_FILENAME = "hrl_manager.npy"
    EXECUTOR_FILENAME = "hrl_executor.npy"

    def __init__(
        self,
        env: ThermalEnv | None = None,
        manager: HighLevelManager | None = None,
        executor: LowLevelExecutor | None = None,
        gamma: float = 0.99,
        max_option_duration: int = 20,
        seed: int | None = 42,
    ) -> None:
        self.env = env if env is not None else ThermalEnv(seed=seed)
        self.manager = manager if manager is not None else HighLevelManager(gamma=gamma, option_horizon=max_option_duration, seed=seed)
        self.executor = executor if executor is not None else LowLevelExecutor(gamma=gamma, seed=seed)
        self.gamma = float(gamma)
        self.max_option_duration = int(max_option_duration)
        self.seed = seed
        self.wrapper = SemiMDPWrapper(self.env, gamma=self.gamma)

    def train(
        self,
        episodes: int = 50,
        max_option_duration: int | None = None,
        seed: int | None = None,
        save_dir: str | Path = "models",
    ) -> dict[str, Any]:
        """Train manager and executor jointly over multiple 200-step episodes."""
        horizon = int(max_option_duration or self.max_option_duration)
        base_seed = self.seed if seed is None else int(seed)

        episode_rewards: list[float] = []
        episode_sla_rates: list[float] = []
        episode_throttles: list[int] = []
        mode_counts = {mode.name: 0 for mode in OperatingMode}

        for ep in range(int(episodes)):
            ep_seed = None if base_seed is None else base_seed + ep
            _, info = self.wrapper.reset(seed=ep_seed)
            macro_state = self.manager.discretize_macro_state(info)
            ep_throttles = 0
            done = False

            while not done:
                option = self.manager.select_option(macro_state, explore=True)
                mode_counts[OperatingMode(option).name] += 1

                _, r_option, tau, terminated, truncated, next_info = self.wrapper.step_option(
                    option=option,
                    executor=self.executor,
                    max_duration=horizon,
                    explore=True,
                )
                done = terminated or truncated
                next_macro_state = self.manager.discretize_macro_state(next_info)

                self.manager.update(
                    macro_state=macro_state,
                    option=option,
                    r_option=r_option,
                    next_macro_state=next_macro_state,
                    tau=tau,
                    done=done,
                )

                ep_throttles += int(next_info.get("option_throttled_racks", 0))
                macro_state = next_macro_state
                info = next_info

            self.manager.decay_epsilon()
            episode_rewards.append(float(info.get("total_reward", self.env.total_reward)))
            episode_sla_rates.append(float(info.get("sla_success_rate", self.env.sla_success_rate)))
            episode_throttles.append(ep_throttles)

        self.save_checkpoints(save_dir)

        total_options = max(1, sum(mode_counts.values()))
        return {
            "episodes": int(episodes),
            "episode_rewards": episode_rewards,
            "avg_reward": float(np.mean(episode_rewards)) if episode_rewards else 0.0,
            "avg_sla_success_rate": float(np.mean(episode_sla_rates)) if episode_sla_rates else 0.0,
            "total_throttling_count": int(sum(episode_throttles)),
            "mode_usage_distribution": {k: v / total_options for k, v in mode_counts.items()},
        }

    def save_checkpoints(self, save_dir: str | Path = "models") -> tuple[Path, Path]:
        """Save manager and executor checkpoints under models/."""
        directory = Path(save_dir)
        directory.mkdir(parents=True, exist_ok=True)
        manager_path = directory / self.MANAGER_FILENAME
        executor_path = directory / self.EXECUTOR_FILENAME
        self.manager.save(manager_path)
        self.executor.save(executor_path)
        return manager_path, executor_path

    def load_checkpoints(self, save_dir: str | Path = "models") -> None:
        """Load manager and executor checkpoints from models/."""
        directory = Path(save_dir)
        self.manager.load(directory / self.MANAGER_FILENAME)
        self.executor.load(directory / self.EXECUTOR_FILENAME)

    def evaluate(
        self,
        env: ThermalEnv | None = None,
        episodes: int = 10,
        seed: int = 42,
        max_option_duration: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate the trainer's current manager and executor greedily."""
        target_env = self.env if env is None else env
        horizon = int(max_option_duration or self.max_option_duration)
        return evaluate_hrl(
            env=target_env,
            episodes=episodes,
            seed=seed,
            manager=self.manager,
            executor=self.executor,
            max_option_duration=horizon,
            gamma=self.gamma,
        )


def evaluate_hrl(
    env: ThermalEnv,
    episodes: int = 10,
    seed: int = 42,
    manager: HighLevelManager | None = None,
    executor: LowLevelExecutor | None = None,
    model_dir: str | Path = "models",
    max_option_duration: int = 20,
    gamma: float = 0.99,
) -> dict[str, Any]:
    """Evaluate trained HRL manager and executor over multiple episodes."""
    eval_manager = manager if manager is not None else HighLevelManager(gamma=gamma, option_horizon=max_option_duration, seed=seed)
    eval_executor = executor if executor is not None else LowLevelExecutor(gamma=gamma, seed=seed)

    if manager is None:
        manager_ckpt = Path(model_dir) / HRLTrainer.MANAGER_FILENAME
        if manager_ckpt.exists():
            eval_manager.load(manager_ckpt)
    if executor is None:
        executor_ckpt = Path(model_dir) / HRLTrainer.EXECUTOR_FILENAME
        if executor_ckpt.exists():
            eval_executor.load(executor_ckpt)

    wrapper = SemiMDPWrapper(env, gamma=gamma)
    rewards: list[float] = []
    sla_rates: list[float] = []
    total_throttles = 0
    mode_counts = {mode.name: 0 for mode in OperatingMode}

    for ep in range(int(episodes)):
        _, info = wrapper.reset(seed=int(seed) + ep)
        macro_state = eval_manager.discretize_macro_state(info)
        done = False

        while not done:
            option = eval_manager.select_option(macro_state, explore=False)
            mode_counts[OperatingMode(option).name] += 1

            _, _, _, terminated, truncated, next_info = wrapper.step_option(
                option=option,
                executor=eval_executor,
                max_duration=max_option_duration,
                explore=False,
            )
            done = terminated or truncated
            total_throttles += int(next_info.get("option_throttled_racks", 0))
            macro_state = eval_manager.discretize_macro_state(next_info)
            info = next_info

        rewards.append(float(info.get("total_reward", env.total_reward)))
        sla_rates.append(float(info.get("sla_success_rate", env.sla_success_rate)))

    total_options = max(1, sum(mode_counts.values()))
    return {
        "episodes": int(episodes),
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "sla_success_rate": float(np.mean(sla_rates)) if sla_rates else 0.0,
        "throttling_count": int(total_throttles),
        "mode_usage_distribution": {k: v / total_options for k, v in mode_counts.items()},
    }
