"""Unit and integration tests for Feature 4 (Two-Level Semi-MDP HRL)."""
from __future__ import annotations

import numpy as np
import pytest

from src.env.thermal_env import ThermalEnv
from src.hrl.high_level_manager import HighLevelManager
from src.hrl.hrl_trainer import HRLTrainer, evaluate_hrl
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper
from src.interfaces.env_contract import CoolingAction, OperatingMode, RenderState


def test_macro_state_discretization_and_semi_mdp_q_update():
    cool_low_off = HighLevelManager.discretize_macro_state(
        {"rack_temps": [40.0, 50.0, 55.0, 60.0], "queue_length": 0, "tariff_multiplier": 1.0}
    )
    hot_high_peak = HighLevelManager.discretize_macro_state(
        RenderState(
            step=10,
            rack_temps=[60.0, 82.0, 70.0, 65.0],
            rack_gpu_grid=[[0] * 8 for _ in range(4)],
            zone_airflow=(0.5, 0.5),
            rack_faults=[False] * 4,
            pending_queue_len=7,
            tariff_is_peak=True,
            total_reward=0.0,
            sla_success_rate=1.0,
            throttled_racks=1,
        )
    )
    assert cool_low_off == 0
    assert hot_high_peak == 17

    mgr = HighLevelManager(alpha=0.5, gamma=0.9, seed=1)
    mgr.q_table[5, :] = [1.0, 4.0, 2.0]
    td_err = mgr.update(macro_state=0, option=1, r_option=10.0, next_macro_state=5, tau=4, done=False)
    expected_target = 10.0 + (0.9 ** 4) * 4.0
    assert np.isclose(td_err, expected_target)
    assert np.isclose(mgr.q_table[0, 1], 0.5 * expected_target)


def test_manual_discounted_reward_and_tau_accounting():
    env = ThermalEnv(trace=[], seed=11)
    gamma = 0.9
    wrapper = SemiMDPWrapper(env, gamma=gamma)
    executor = LowLevelExecutor(seed=11)
    wrapper.reset(seed=11)

    step_rewards = [2.0, -1.0, 3.5, 0.5, 4.0]
    call_idx = {"i": 0}
    orig_step = env.step

    def mock_step(action, cooling_action=None):
        obs, _, term, trunc, info = orig_step(action, cooling_action=cooling_action)
        r = step_rewards[call_idx["i"]]
        call_idx["i"] += 1
        return obs, r, term, trunc, info

    env.step = mock_step
    _, r_opt, tau, terminated, truncated, info = wrapper.step_option(
        option=OperatingMode.BALANCED_SLA,
        executor=executor,
        max_duration=5,
        explore=False,
    )

    expected_r = sum((gamma ** k) * r for k, r in enumerate(step_rewards))
    assert tau == 5
    assert not terminated and not truncated
    assert np.isclose(r_opt, expected_r)
    assert info["option_duration"] == 5
    assert wrapper.get_status_metadata() == {
        "active_hrl_mode": "BALANCED_SLA",
        "steps_remaining_in_option": 0,
    }


def test_early_option_termination_on_episode_end_and_thermal_spike():
    # 1. Early termination on episode end
    env_end = ThermalEnv(trace=[], seed=3)
    wrapper_end = SemiMDPWrapper(env_end, gamma=0.95)
    executor = LowLevelExecutor(seed=3)
    wrapper_end.reset(seed=3)
    env_end.step_index = env_end.EPISODE_STEPS - 3  # 3 steps left in episode

    _, _, tau_end, terminated, _, info_end = wrapper_end.step_option(
        option=OperatingMode.MAX_THROUGHPUT,
        executor=executor,
        max_duration=20,
        explore=False,
    )
    assert terminated
    assert tau_end == 3
    assert info_end["early_option_termination"] is False

    # 2. Early termination on thermal safety spike (>= 85.0 C) in ECO_POWER_CAP
    env_hot = ThermalEnv(trace=[], seed=5)
    wrapper_hot = SemiMDPWrapper(env_hot, gamma=0.95, thermal_safety_threshold=85.0)
    wrapper_hot.reset(seed=5)
    env_hot.physics.fault_probability = 0.0
    env_hot.physics.step = lambda utils, cooling_action=None: (np.array([86.5, 40.0, 40.0, 40.0]), 0.5)

    _, _, tau_hot, terminated_hot, _, info_hot = wrapper_hot.step_option(
        option=OperatingMode.ECO_POWER_CAP,
        executor=executor,
        max_duration=20,
        explore=False,
    )
    assert not terminated_hot
    assert tau_hot == 1
    assert info_hot["early_option_termination"] is True


def test_strict_action_mask_compliance_across_all_modes():
    executor = LowLevelExecutor(epsilon=0.5, seed=9)
    # Only action 4 (DEFER) and 2 (PLACE_RACK_2) are valid
    mask = np.array([0, 0, 1, 0, 1, 0], dtype=np.int8)

    for mode in OperatingMode:
        # Poison Q-values for invalid actions to ensure mask overrides high Q-values
        executor.q_table[int(mode), 100, :] = [999.0, 999.0, -5.0, 999.0, -10.0, 999.0]
        for explore in (False, True):
            for _ in range(25):
                action = executor.select_action(100, mask, explore=explore, mode=mode)
                assert mask[action] == 1

        render = RenderState(
            step=1,
            rack_temps=[75.0, 60.0, 62.0, 64.0],
            rack_gpu_grid=[[0] * 8 for _ in range(4)],
            zone_airflow=(0.5, 0.5),
            rack_faults=[False] * 4,
            pending_queue_len=2,
            tariff_is_peak=False,
            total_reward=0.0,
            sla_success_rate=1.0,
            throttled_racks=0,
        )
        cooling = executor.select_cooling_action(render, mode=mode)
        assert cooling in tuple(int(c) for c in CoolingAction)


def test_checkpoint_save_load_round_trip(tmp_path):
    mgr = HighLevelManager(seed=1)
    mgr.q_table[3, 2] = 42.75
    mgr_path = tmp_path / "hrl_manager.npy"
    mgr.save(mgr_path)

    mgr_loaded = HighLevelManager(seed=2)
    mgr_loaded.load(mgr_path)
    assert np.allclose(mgr.q_table, mgr_loaded.q_table)

    exe = LowLevelExecutor(seed=1)
    exe.q_table[1, 123, 4] = -7.25
    exe_path = tmp_path / "hrl_executor.npy"
    exe.save(exe_path)

    exe_loaded = LowLevelExecutor(seed=2)
    exe_loaded.load(exe_path)
    assert np.allclose(exe.q_table, exe_loaded.q_table)


def test_hrl_training_and_evaluation_smoke(tmp_path):
    env = ThermalEnv(seed=42)
    trainer = HRLTrainer(env=env, seed=42)
    train_summary = trainer.train(episodes=3, max_option_duration=20, seed=42, save_dir=tmp_path)

    assert (tmp_path / "hrl_manager.npy").exists()
    assert (tmp_path / "hrl_executor.npy").exists()
    assert train_summary["episodes"] == 3
    assert np.isclose(sum(train_summary["mode_usage_distribution"].values()), 1.0)

    eval_summary = evaluate_hrl(env=ThermalEnv(seed=100), episodes=2, seed=100, model_dir=tmp_path)
    assert eval_summary["episodes"] == 2
    assert isinstance(eval_summary["avg_reward"], float)
    assert 0.0 <= eval_summary["sla_success_rate"] <= 1.0
    assert eval_summary["throttling_count"] >= 0
    assert np.isclose(sum(eval_summary["mode_usage_distribution"].values()), 1.0)
