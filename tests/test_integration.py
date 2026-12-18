"""Task 1.8: end-to-end runs and baseline sanity."""

from pathlib import Path

import numpy as np
import pytest

from src.baselines import (
    BASELINES, CoolestFirstPolicy, RandomPolicy, RoundRobinPolicy, evaluate, run_episode,
)
from src.data import load_jobs
from src.env import AdaptiveConfig, EnvConfig, SyntheticWorkload, ThermalGPUEnv, TraceWorkload

DATA = Path(__file__).parent / "data"


def test_full_episode_random_policy_on_trace():
    df = load_jobs(DATA / "pai_task_table_sample.csv", DATA / "pai_job_table_sample.csv",
                   cache_dir=None, dt=60, cluster_gpus=32)
    env = ThermalGPUEnv(EnvConfig(workload=TraceWorkload(df), max_steps=1440))
    m = run_episode(env, RandomPolicy(0), seed=0)
    assert m["steps"] <= 1440
    assert np.isfinite(m["return"])
    assert m["jobs_completed"] > 0


@pytest.mark.parametrize("name", list(BASELINES))
@pytest.mark.parametrize("kw", [{}, {"per_rack_cooling": True}, {"placement": "gpu"}])
def test_every_baseline_runs_in_every_mode(name, kw):
    env = ThermalGPUEnv(EnvConfig(max_steps=100, **kw))
    m = run_episode(env, BASELINES[name](), seed=0)
    assert m["steps"] == 100 and np.isfinite(m["return"])


def test_coolest_first_beats_random_on_thermal_safety():
    env = ThermalGPUEnv(EnvConfig(
        cooling_levels=(0.0, 0.5, 1.0), max_steps=600,
        workload=SyntheticWorkload(arrival_rate=0.6, mean_duration=30)))
    rnd = evaluate(env, RandomPolicy(0), seeds=(0, 1))
    cf = evaluate(env, CoolestFirstPolicy(), seeds=(0, 1))
    assert cf["violations"] < rnd["violations"]
    assert cf["throttle_gpu_steps"] < rnd["throttle_gpu_steps"]
    assert cf["return"] > rnd["return"]


def test_coolest_first_fewer_violations_than_round_robin_under_failures():
    env = ThermalGPUEnv(EnvConfig(max_steps=1440, adaptive=AdaptiveConfig.curriculum(1.0)))
    rr = evaluate(env, RoundRobinPolicy(), seeds=(0, 1))
    cf = evaluate(env, CoolestFirstPolicy(), seeds=(0, 1))
    assert cf["violations"] <= rr["violations"]


def test_round_robin_cycles_targets():
    env = ThermalGPUEnv(EnvConfig(workload=SyntheticWorkload(arrival_rate=5.0)))
    env.reset(seed=0)
    pol = RoundRobinPolicy(cooling=3)
    targets = []
    for _ in range(4):
        a = pol(env)
        targets.append(a[0])
        env.step(a)
    assert targets == [0, 1, 2, 3]


def test_evaluate_is_deterministic():
    env = ThermalGPUEnv(EnvConfig(max_steps=200))
    assert evaluate(env, RandomPolicy(1), seeds=(0,)) == evaluate(env, RandomPolicy(1), seeds=(0,))
