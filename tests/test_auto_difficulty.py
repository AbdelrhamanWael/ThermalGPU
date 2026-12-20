"""Unit tests for AutoDifficultyController (Bonus 4)."""

from __future__ import annotations

import pytest

from src.env.adaptive_controller import AdaptiveConfig
from src.env.auto_difficulty import AutoDifficultyConfig, AutoDifficultyController


def test_difficulty_increases_when_reward_and_success_high() -> None:
    ctrl = AutoDifficultyController(AutoDifficultyConfig(initial_difficulty=0.25, window_size=5, step_up=0.15))
    for _ in range(4):
        d = ctrl.record_episode(episode_reward=-100.0, success_rate=0.98)
        assert d == pytest.approx(0.25)
    d = ctrl.record_episode(episode_reward=-100.0, success_rate=0.98)
    assert d == pytest.approx(0.40)
    assert len(ctrl.difficulty_history) == 5


def test_difficulty_decreases_when_success_drops() -> None:
    ctrl = AutoDifficultyController(AutoDifficultyConfig(initial_difficulty=0.50, window_size=3, step_down=0.15))
    for _ in range(3):
        d = ctrl.record_episode(episode_reward=-100.0, success_rate=0.50)
    assert d == pytest.approx(0.35)


def test_difficulty_clamped_to_bounds() -> None:
    ctrl_hi = AutoDifficultyController(
        AutoDifficultyConfig(initial_difficulty=0.95, max_difficulty=1.0, window_size=1, step_up=0.15)
    )
    assert ctrl_hi.record_episode(episode_reward=0.0, success_rate=1.0) == pytest.approx(1.0)

    ctrl_lo = AutoDifficultyController(
        AutoDifficultyConfig(initial_difficulty=0.05, min_difficulty=0.0, window_size=1, step_down=0.15)
    )
    assert ctrl_lo.record_episode(episode_reward=-500.0, success_rate=0.0) == pytest.approx(0.0)


def test_build_adaptive_config_returns_new_frozen_instance() -> None:
    base = AdaptiveConfig(random_events=True, difficulty=0.5, day_night_amplitude=4.0)
    ctrl = AutoDifficultyController(AutoDifficultyConfig(initial_difficulty=0.25))
    updated = ctrl.build_adaptive_config(base)
    assert updated is not base
    assert base.difficulty == pytest.approx(0.5)
    assert updated.difficulty == pytest.approx(0.25)
    assert updated.random_events is True
    assert updated.day_night_amplitude == pytest.approx(4.0)
