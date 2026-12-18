"""Feature 4 integration tests against the frozen official F1 environment."""
from __future__ import annotations

import numpy as np

from src.env import EnvConfig, Job, SyntheticWorkload, ThermalGPUEnv
from src.hrl.high_level_manager import HighLevelManager, OperatingMode
from src.hrl.hrl_trainer import HRLTrainer, evaluate_hrl
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper


def make_env(**kwargs):
    config = EnvConfig(
        n_racks=kwargs.pop("n_racks", 4),
        gpus_per_rack=kwargs.pop("gpus_per_rack", 2),
        max_steps=kwargs.pop("max_steps", 40),
        workload=kwargs.pop("workload", SyntheticWorkload(arrival_rate=0.25, mean_duration=4)),
        **kwargs,
    )
    return ThermalGPUEnv(config)


def test_official_discrete_state_is_compacted_and_macro_state_uses_f1_info():
    env = make_env()
    _, info = env.reset(seed=3)
    wrapper = SemiMDPWrapper(env)
    state = wrapper._state()
    assert isinstance(env.discrete_state(), tuple)
    assert 0 <= state < 3072
    assert HighLevelManager.discretize_macro_state(info) == 0

    info.update(rack_temps=np.array([61.0, 82.0, 72.0, 65.0]), queue_len=7,
                tariff_is_peak=True)
    assert HighLevelManager.discretize_macro_state(info) == 17


def test_manager_uses_duration_discount_gamma_to_tau():
    manager = HighLevelManager(alpha=0.5, gamma=0.9, seed=1)
    manager.q_table[5, :] = [1.0, 4.0, 2.0]
    td_error = manager.update(0, 1, 10.0, 5, tau=4, done=False)
    expected_target = 10.0 + (0.9 ** 4) * 4.0
    assert np.isclose(td_error, expected_target)
    assert np.isclose(manager.q_table[0, 1], 0.5 * expected_target)


def test_wrapper_accumulates_discounted_reward_and_formats_multidiscrete_action():
    env = make_env(max_steps=30, workload=SyntheticWorkload(arrival_rate=0.0))
    wrapper = SemiMDPWrapper(env, gamma=0.9)
    executor = LowLevelExecutor(seed=11)
    wrapper.reset(seed=11)
    rewards = [2.0, -1.0, 3.5, 0.5, 4.0]
    call_idx = {"i": 0}
    original_step = env.step
    observed_actions = []

    def mock_step(action):
        action = np.asarray(action)
        assert env.action_space.contains(action)
        observed_actions.append(action.copy())
        obs, _, terminated, truncated, info = original_step(action)
        reward = rewards[call_idx["i"]]
        call_idx["i"] += 1
        return obs, reward, terminated, truncated, info

    env.step = mock_step
    _, option_reward, tau, terminated, truncated, info = wrapper.step_option(
        OperatingMode.BALANCED_SLA, executor, max_duration=5, explore=False
    )
    expected = sum((0.9 ** i) * reward for i, reward in enumerate(rewards))
    assert tau == 5
    assert not terminated and not truncated
    assert np.isclose(option_reward, expected)
    assert len(observed_actions) == 5
    assert all(action.shape == env.action_space.nvec.shape for action in observed_actions)
    assert info["option_duration"] == 5
    assert wrapper.get_status_metadata() == {
        "active_hrl_mode": "BALANCED_SLA", "steps_remaining_in_option": 0
    }


def test_wrapper_terminates_option_on_episode_end_and_eco_thermal_threshold():
    env_end = make_env(max_steps=30, workload=SyntheticWorkload(arrival_rate=0.0))
    wrapper_end = SemiMDPWrapper(env_end, gamma=0.95)
    executor = LowLevelExecutor(seed=3)
    wrapper_end.reset(seed=3)
    env_end.t = env_end.cfg.max_steps - 3
    _, _, tau, terminated, truncated, info = wrapper_end.step_option(
        OperatingMode.MAX_THROUGHPUT, executor, max_duration=20, explore=False
    )
    assert not terminated and truncated
    assert tau == 3
    assert not info["early_option_termination"]

    env_hot = make_env(max_steps=30, workload=SyntheticWorkload(arrival_rate=0.0))
    wrapper_hot = SemiMDPWrapper(env_hot, thermal_safety_threshold=85.0)
    wrapper_hot.reset(seed=5)
    original_step = env_hot.step

    def hot_step(action):
        obs, reward, term, trunc, info = original_step(action)
        info["rack_temps"] = np.array([86.0, 40.0, 40.0, 40.0])
        return obs, reward, term, trunc, info

    env_hot.step = hot_step
    _, _, tau_hot, term_hot, trunc_hot, info_hot = wrapper_hot.step_option(
        OperatingMode.ECO_POWER_CAP, executor, max_duration=20, explore=False
    )
    assert not term_hot and not trunc_hot
    assert tau_hot == 1
    assert info_hot["early_option_termination"]


def test_action_mask_respects_official_rack_availability_across_modes():
    env = make_env(gpus_per_rack=1)
    env.reset(seed=9)
    env.queue.append(Job(99, env.t, 2))
    env.dc.gpu(0).assign_job(98, 1.0)
    wrapper = SemiMDPWrapper(env)
    executor = LowLevelExecutor(epsilon=0.5, seed=9)
    mask = wrapper.get_action_mask()
    assert mask.shape == (6,)
    assert mask.tolist() == [0, 1, 1, 1, 1, 0]  # rack 0 full; defer valid; migration absent in F1

    for mode in OperatingMode:
        executor.q_table[int(mode), 100, :] = [999, -5, 999, 999, -10, 999]
        for explore in (False, True):
            for _ in range(20):
                action = executor.select_action(100, mask, explore=explore, mode=mode)
                assert mask[action] == 1


def test_official_cooling_levels_and_per_rack_action_shape():
    env = make_env(per_rack_cooling=True)
    env.reset(seed=4)
    info = env._info(reward_terms={}, invalid=False, stats=None)
    executor = LowLevelExecutor(seed=4)
    for mode in OperatingMode:
        cooling = executor.select_cooling_action(info, mode=mode, env=env)
        assert len(cooling) == env.cfg.n_racks
        assert all(0 <= value < len(env.cfg.cooling_levels) for value in cooling)


def test_checkpoint_save_load_round_trip_and_f6_metadata(tmp_path):
    manager = HighLevelManager(seed=1)
    manager.q_table[3, 2] = 42.75
    manager_path = tmp_path / "hrl_manager.npy"
    manager.save(manager_path)
    manager_loaded = HighLevelManager(seed=2)
    manager_loaded.load(manager_path)
    assert np.allclose(manager.q_table, manager_loaded.q_table)

    executor = LowLevelExecutor(seed=1)
    executor.q_table[1, 123, 4] = -7.25
    executor_path = tmp_path / "hrl_executor.npy"
    executor.save(executor_path)
    executor_loaded = LowLevelExecutor(seed=2)
    executor_loaded.load(executor_path)
    assert np.allclose(executor.q_table, executor_loaded.q_table)
    assert executor_loaded.get_status_metadata()["name"] == "HRL-LowLevelExecutor"


def test_hrl_training_and_evaluation_smoke(tmp_path):
    env = make_env(max_steps=25, workload=SyntheticWorkload(arrival_rate=0.2, mean_duration=3))
    trainer = HRLTrainer(env=env, seed=42)
    train_summary = trainer.train(episodes=2, max_option_duration=10, seed=42, save_dir=tmp_path)
    assert (tmp_path / "hrl_manager.npy").exists()
    assert (tmp_path / "hrl_executor.npy").exists()
    assert train_summary["episodes"] == 2
    assert "avg_jobs_completed" in train_summary
    assert np.isclose(sum(train_summary["mode_usage_distribution"].values()), 1.0)

    eval_summary = evaluate_hrl(
        env=make_env(max_steps=20, workload=SyntheticWorkload(arrival_rate=0.2, mean_duration=3)),
        episodes=2, seed=100, model_dir=tmp_path, max_option_duration=10,
    )
    assert eval_summary["episodes"] == 2
    assert isinstance(eval_summary["avg_reward"], float)
    assert eval_summary["avg_jobs_completed"] >= 0
    assert eval_summary["throttling_count"] >= 0
    assert np.isclose(sum(eval_summary["mode_usage_distribution"].values()), 1.0)
