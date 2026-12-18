"""Unit and integration tests for Feature F3 (PettingZoo MARL)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from pettingzoo.test import parallel_api_test

from src.env.thermal_env import EnvConfig, TariffConfig, ThermalGPUEnv
from src.env.workload import SyntheticWorkload
from src.interfaces.agent_contract import AgentContract
from src.interfaces.env_contract import REQUIRED_INFO_KEYS
from src.marl import (
    CoolingAgent,
    CoolingMode,
    CoolingStateDiscretizer,
    FixedCoolingController,
    JointMARLAgent,
    MARLTrainer,
    MARLTrainerConfig,
    SchedulerMARLAgent,
    SchedulerStateDiscretizer,
    ThermalParallelEnv,
    run_marl_benchmark,
    zone_cooling_indices,
    zone_partition,
)


def _small_config(
    *,
    n_racks: int = 4,
    gpus_per_rack: int = 4,
    per_rack_cooling: bool = True,
    max_steps: int = 30,
    arrival_rate: float = 0.4,
    tariff: TariffConfig | None = None,
) -> EnvConfig:
    return EnvConfig(
        n_racks=n_racks,
        gpus_per_rack=gpus_per_rack,
        per_rack_cooling=per_rack_cooling,
        max_steps=max_steps,
        workload=SyntheticWorkload(arrival_rate=arrival_rate, mean_duration=10),
        tariff=tariff or TariffConfig(),
    )


# ----------------------------------------------------------- PettingZoo API
@pytest.mark.parametrize(
    "n_racks,per_rack",
    [
        (4, True),
        (2, True),
        (4, False),
    ],
)
def test_parallel_api_compliance(n_racks: int, per_rack: bool) -> None:
    cfg = _small_config(n_racks=n_racks, per_rack_cooling=per_rack, max_steps=20)
    env = ThermalParallelEnv(config=cfg)
    parallel_api_test(env, num_cycles=20)
    env.close()


def test_determinism_and_required_info_keys() -> None:
    env1 = ThermalParallelEnv(config=_small_config(n_racks=4, per_rack_cooling=True, max_steps=15))
    env2 = ThermalParallelEnv(config=_small_config(n_racks=4, per_rack_cooling=True, max_steps=15))
    n_racks = env1.n_racks

    obs1, info1 = env1.reset(seed=123)
    obs2, info2 = env2.reset(seed=123)
    for agent in env1.possible_agents:
        assert np.allclose(obs1[agent], obs2[agent])
        assert all(k in info1[agent] for k in REQUIRED_INFO_KEYS)
        assert isinstance(info1[agent]["discrete_state"], int)
    assert "action_mask" in info1["scheduler"]

    for step in range(15):
        actions = {"scheduler": step % (n_racks + 1), "cooling": step % len(CoolingMode)}
        obs1, rew1, term1, trunc1, info1 = env1.step(actions)
        obs2, rew2, term2, trunc2, info2 = env2.step(actions)
        for agent in env1.possible_agents:
            assert np.allclose(obs1[agent], obs2[agent])
            assert math.isclose(rew1[agent], rew2[agent], rel_tol=1e-9, abs_tol=1e-9)
            assert math.isfinite(rew1[agent])
            assert all(k in info1[agent] for k in REQUIRED_INFO_KEYS)
            assert np.all(np.isfinite(obs1[agent]))
        if term1["scheduler"] or trunc1["scheduler"]:
            assert env1.agents == []
            assert env2.agents == []
            break

    # Empty actions after done must not crash or deadlock.
    assert env1.step({}) == ({}, {}, {}, {}, {})
    env1.close()
    env2.close()


def test_no_nan_under_rack_fault_drift() -> None:
    cfg = _small_config(n_racks=4, per_rack_cooling=True, max_steps=20, arrival_rate=0.8)
    env = ThermalParallelEnv(config=cfg)
    obs, infos = env.reset(seed=7)
    env.env.inject_drift({"rack_fault": 0})
    for _ in range(20):
        if not env.agents:
            break
        mask = infos["scheduler"]["action_mask"]
        valid_actions = np.flatnonzero(mask)
        actions = {
            "scheduler": int(valid_actions[0]),
            "cooling": int(CoolingMode.BOOST_ZONE_A),
        }
        obs, rewards, terms, truncs, infos = env.step(actions)
        for agent in env.possible_agents:
            assert np.all(np.isfinite(obs[agent]))
            assert math.isfinite(rewards[agent])
        if terms["scheduler"] or truncs["scheduler"]:
            assert env.agents == []
            break
    env.close()


# --------------------------------------------------- Discretizers & Zone Map
def test_discretizer_sizes_and_roundtrips() -> None:
    cool_disc = CoolingStateDiscretizer(n_racks=4)
    sched_disc = SchedulerStateDiscretizer(n_racks=4)
    assert cool_disc.n_states == 972
    assert sched_disc.n_states == 3072

    info = {
        "rack_temps": np.array([40.0, 70.0, 82.0, 50.0]),
        "rack_utils": np.array([0.1, 0.5, 0.9, 0.2]),
        "racks": [
            {"temps": [40.0], "free_gpus": 4, "utils": [0.1]},
            {"temps": [70.0], "free_gpus": 2, "utils": [0.5]},
            {"temps": [82.0], "free_gpus": 0, "utils": [0.9]},
            {"temps": [50.0], "free_gpus": 3, "utils": [0.2]},
        ],
        "queue_length": 5,
        "tariff_is_peak": False,
        "conditions": {"cooling_efficiency": [1.0, 1.0, 1.0, 1.0]},
    }
    c_idx = cool_disc.encode(info)
    assert cool_disc.decode(c_idx) == cool_disc.components(info)
    assert cool_disc.decode(c_idx)[-2:] == (0, 0)

    s_idx = sched_disc.encode(info)
    assert sched_disc.decode(s_idx) == sched_disc.components(info)
    assert sched_disc.decode(s_idx)[:4] == (0, 1, 3, 0)
    assert sched_disc.decode(s_idx)[4:] == (2, 0, 0)

    # Flip tariff and fault bits
    info_fault = dict(info)
    info_fault["tariff_is_peak"] = True
    info_fault["conditions"] = {"cooling_efficiency": [0.45, 1.0, 1.0, 1.0]}
    assert cool_disc.decode(cool_disc.encode(info_fault))[-2:] == (1, 1)
    assert sched_disc.decode(sched_disc.encode(info_fault))[-2:] == (1, 1)


def test_zone_partition_and_cooling_indices() -> None:
    za, zb = zone_partition(4)
    assert list(za) == [0, 1]
    assert list(zb) == [2, 3]

    assert zone_cooling_indices(CoolingMode.ECO_UNIFORM, 4, 4, True) == [0, 0, 0, 0]
    assert zone_cooling_indices(CoolingMode.BALANCED_UNIFORM, 4, 4, True) == [1, 1, 1, 1]
    assert zone_cooling_indices(CoolingMode.BOOST_ZONE_A, 4, 4, True) == [3, 3, 1, 1]
    assert zone_cooling_indices(CoolingMode.BOOST_ZONE_B, 4, 4, True) == [1, 1, 3, 3]
    assert zone_cooling_indices(CoolingMode.MAX_EMERGENCY, 4, 4, True) == [3, 3, 3, 3]

    # Global fallback returns 1-element list
    for mode in CoolingMode:
        out = zone_cooling_indices(mode, 4, 4, per_rack_cooling=False)
        assert len(out) == 1
        assert 0 <= out[0] < 4


# ------------------------------------------------------------ Coordination
def test_boost_zone_a_cools_better_than_eco_and_cheaper_than_max() -> None:
    def _run_mode(mode: CoolingMode) -> tuple[float, float]:
        cfg = _small_config(n_racks=4, gpus_per_rack=4, per_rack_cooling=True, max_steps=15)
        env = ThermalGPUEnv(cfg)
        env.reset(seed=99)
        # Load Zone A heavily (racks 0 and 1).
        for rack_idx in (0, 1):
            for gpu in env.dc.racks[rack_idx].gpus:
                gpu.assign_job(100 + gpu.gpu_id, 0.95)
        indices = zone_cooling_indices(mode, 4, len(cfg.cooling_levels), per_rack_cooling=True)
        cool_energy = 0.0
        for _ in range(10):
            env.apply_cooling(indices)
            _, _, term, trunc, info = env.advance()
            cool_energy += float(info["stats"].cooling_energy)
            if term or trunc:
                break
        zone_a_temp = float(np.mean(info["rack_temps"][:2]))
        return zone_a_temp, cool_energy

    temp_eco, _ = _run_mode(CoolingMode.ECO_UNIFORM)
    temp_boost_a, energy_boost_a = _run_mode(CoolingMode.BOOST_ZONE_A)
    _, energy_max = _run_mode(CoolingMode.MAX_EMERGENCY)

    assert temp_boost_a < temp_eco
    assert energy_boost_a < energy_max


# ------------------------------------------ Agents, Contracts & Persistence
def test_agents_contract_update_and_save_load(tmp_path: Path) -> None:
    cfg = _small_config(n_racks=4, gpus_per_rack=4, per_rack_cooling=True, max_steps=12)
    env = ThermalParallelEnv(config=cfg)
    obs, infos = env.reset(seed=5)

    sched = SchedulerMARLAgent(
        n_states=env.scheduler_discretizer.n_states,
        n_actions=env.action_space("scheduler").n,
        seed=5,
    )
    cool = CoolingAgent(
        n_states=env.cooling_discretizer.n_states,
        emergency_temp_override=90.0,
        seed=6,
    )
    joint = JointMARLAgent(sched, cool, env=env.env)
    assert isinstance(sched, AgentContract)
    assert isinstance(cool, AgentContract)
    assert isinstance(joint, AgentContract)

    s_state = infos["scheduler"]["discrete_state"]
    c_state = infos["cooling"]["discrete_state"]
    a_sched = sched.select_action(obs["scheduler"], infos["scheduler"], explore=True)
    a_cool = cool.select_action(obs["cooling"], infos["cooling"], explore=True)
    assert isinstance(a_sched, int)
    assert isinstance(a_cool, int)

    next_obs, rewards, terms, truncs, next_infos = env.step(
        {"scheduler": a_sched, "cooling": a_cool}
    )
    sched.update(
        obs["scheduler"],
        a_sched,
        rewards["scheduler"],
        next_obs["scheduler"],
        terms["scheduler"],
        truncs["scheduler"],
        info=next_infos["scheduler"],
    )
    cool.update(
        obs["cooling"],
        a_cool,
        rewards["cooling"],
        next_obs["cooling"],
        terms["cooling"],
        truncs["cooling"],
        info=next_infos["cooling"],
    )
    assert sched.updates == 1
    assert cool.updates == 1

    # Emergency override check
    hot_info = dict(next_infos["cooling"])
    hot_info["rack_temps"] = np.array([92.0, 50.0, 50.0, 50.0])
    assert cool.select_action(next_obs["cooling"], hot_info, explore=False) == int(
        CoolingMode.MAX_EMERGENCY
    )

    # Save / load round-trip
    sched_pkl = tmp_path / "sched.pkl"
    cool_pkl = tmp_path / "cool.pkl"
    sched.save(sched_pkl)
    cool.save(cool_pkl)

    sched2 = SchedulerMARLAgent(
        n_states=env.scheduler_discretizer.n_states,
        n_actions=env.action_space("scheduler").n,
    )
    cool2 = CoolingAgent(n_states=env.cooling_discretizer.n_states)
    sched2.load(sched_pkl)
    cool2.load(cool_pkl)
    assert np.allclose(sched.q_values(s_state), sched2.q_values(s_state))
    assert np.allclose(cool.q_values(c_state), cool2.q_values(c_state))

    # FixedCoolingController smoke check
    reactive = FixedCoolingController(4, 4, per_rack_cooling=True, mode="reactive")
    balanced = FixedCoolingController(4, 4, per_rack_cooling=True, mode="balanced")
    assert len(reactive.cooling_indices(next_infos["cooling"])) == 4
    assert balanced.cooling_indices(next_infos["cooling"]) == [1, 1, 1, 1]
    env.close()


def test_trainer_joint_agent_and_benchmark_smoke(tmp_path: Path) -> None:
    cfg = _small_config(n_racks=2, gpus_per_rack=4, per_rack_cooling=True, max_steps=15)
    parallel_env = ThermalParallelEnv(config=cfg, team_reward_weight=0.7)
    trainer_cfg = MARLTrainerConfig(
        episodes=3,
        seed=0,
        save_dir=str(tmp_path / "models"),
        prefix="test_marl",
    )
    trainer = MARLTrainer(env=parallel_env, config=trainer_cfg)
    train_out = trainer.train(episodes=3, seed=0, save_checkpoints=True)
    assert len(train_out["team_returns"]) == 3
    for p in train_out["checkpoints"]:
        assert Path(p).exists()

    eval_out = trainer.evaluate(episodes=2, seed=10_000)
    assert "return_mean" in eval_out
    assert "sla_ok" in eval_out

    # JointMARLAgent works on raw ThermalGPUEnv
    raw_env = ThermalGPUEnv(cfg)
    joint = trainer.as_joint_agent().bind_env(raw_env)
    obs, info = raw_env.reset(seed=1)
    action = joint.select_action(obs, info, explore=False)
    assert raw_env.action_space.contains(action)
    joint.save(tmp_path / "joint.pkl")
    joint2 = JointMARLAgent(
        SchedulerMARLAgent(n_states=parallel_env.scheduler_discretizer.n_states, n_actions=3),
        CoolingAgent(n_states=parallel_env.cooling_discretizer.n_states),
        env=raw_env,
    )
    joint2.load(tmp_path / "joint.pkl")

    # Benchmark smoke test
    bench_cfg = {
        "seed": 0,
        "env": {
            "n_racks": 2,
            "gpus_per_rack": 4,
            "per_rack_cooling": True,
            "max_steps": 15,
        },
        "workload": {"type": "synthetic", "arrival_rate": 0.3, "mean_duration": 8},
    }
    out_dir = tmp_path / "results"
    bench = run_marl_benchmark(
        bench_cfg,
        seeds=(0,),
        episodes=2,
        out_dir=out_dir,
        name="smoke",
        plot=False,
    )
    expected_agents = {
        "marl_cooperative",
        "single_agent_reactive_hvac",
        "single_agent_balanced_hvac",
        "greedy_best_fit",
        "coolest_rack",
    }
    assert set(bench["summary"].keys()) == expected_agents
    assert (out_dir / "smoke_metrics.csv").exists()
    assert (out_dir / "smoke_summary.json").exists()
    assert (out_dir / "smoke_learning_curves.json").exists()
    parallel_env.close()
    raw_env.close()
