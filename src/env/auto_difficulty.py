"""Automatic closed-loop difficulty controller for adaptive environments (Bonus 4).

Adjusts ``AdaptiveConfig.difficulty`` across episodes using rolling Average
Reward and Success Rate so the environment adapts to agent performance.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from src.env.adaptive_controller import AdaptiveConfig


@dataclass(frozen=True)
class AutoDifficultyConfig:
    initial_difficulty: float = 0.25
    min_difficulty: float = 0.0
    max_difficulty: float = 1.0
    step_up: float = 0.15
    step_down: float = 0.15
    window_size: int = 5
    reward_up_threshold: float = -180.0
    reward_down_threshold: float = -240.0
    success_up_threshold: float = 0.95
    success_down_threshold: float = 0.80


class AutoDifficultyController:
    """Adjusts environment difficulty based on rolling reward and success rate."""

    def __init__(self, config: AutoDifficultyConfig | None = None) -> None:
        self.config = config if config is not None else AutoDifficultyConfig()
        self.difficulty: float = float(self.config.initial_difficulty)
        self.reward_history: list[float] = []
        self.success_history: list[float] = []
        self.difficulty_history: list[float] = []

    def record_episode(self, episode_reward: float, success_rate: float) -> float:
        """Record one episode outcome and return the updated difficulty."""
        self.reward_history.append(float(episode_reward))
        self.success_history.append(float(success_rate))

        w = self.config.window_size
        if len(self.reward_history) >= w:
            avg_reward = sum(self.reward_history[-w:]) / w
            avg_success = sum(self.success_history[-w:]) / w
            if (
                avg_reward >= self.config.reward_up_threshold
                and avg_success >= self.config.success_up_threshold
            ):
                self.difficulty = min(
                    self.config.max_difficulty,
                    round(self.difficulty + self.config.step_up, 4),
                )
            elif (
                avg_reward <= self.config.reward_down_threshold
                or avg_success <= self.config.success_down_threshold
            ):
                self.difficulty = max(
                    self.config.min_difficulty,
                    round(self.difficulty - self.config.step_down, 4),
                )

        self.difficulty_history.append(self.difficulty)
        return self.difficulty

    def build_adaptive_config(self, base_config: AdaptiveConfig) -> AdaptiveConfig:
        """Return a new frozen ``AdaptiveConfig`` with the current difficulty."""
        return replace(base_config, difficulty=self.difficulty)
