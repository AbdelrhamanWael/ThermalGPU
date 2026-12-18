"""Task 1.5: workload generators."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_jobs
from src.env import EnvConfig, SyntheticWorkload, ThermalGPUEnv, TraceWorkload

DATA = Path(__file__).parent / "data"


def trace_df():
    return load_jobs(DATA / "pai_task_table_sample.csv", DATA / "pai_job_table_sample.csv",
                     cache_dir=None, dt=60, cluster_gpus=32)


def toy_df(rows):
    return pd.DataFrame(rows, columns=["job_id", "submit_step", "duration_steps", "gpu_request"])


def collect(w, steps, seed=0):
    w.reset(np.random.default_rng(seed))
    return {s: w.arrivals(s) for s in range(steps)}


# --- synthetic -----------------------------------------------------------------------

def test_synthetic_rate_within_5_percent():
    w = SyntheticWorkload(arrival_rate=2.0, mean_duration=10)
    arr = collect(w, 20000)
    rate = sum(len(v) for v in arr.values()) / 20000
    assert abs(rate - 2.0) / 2.0 < 0.05
    durs = [j.duration for v in arr.values() for j in v]
    assert abs(np.mean(durs) - 10) / 10 < 0.1


def test_synthetic_ids_unique_and_seeded():
    a = collect(SyntheticWorkload(1.0), 200, seed=1)
    b = collect(SyntheticWorkload(1.0), 200, seed=1)
    ids = [j.job_id for v in a.values() for j in v]
    assert len(ids) == len(set(ids))
    assert [(j.duration, j.utilization) for v in a.values() for j in v] == \
           [(j.duration, j.utilization) for v in b.values() for j in v]


# --- trace replay ----------------------------------------------------------------------

def test_trace_replays_in_order_at_right_steps():
    df = toy_df([["a", 0, 5, 1.0], ["b", 2, 3, 0.5], ["c", 2, 1, 1.0]])
    arr = collect(TraceWorkload(df), 4)
    assert [j.source_id for j in arr[0]] == ["a"]
    assert arr[1] == []
    assert [j.source_id for j in arr[2]] == ["b", "c"]
    b = arr[2][0]
    assert b.duration == 3 and b.utilization == 0.5 and b.submit_step == 2


def test_multi_gpu_jobs_split():
    df = toy_df([["big", 0, 10, 2.5]])
    jobs = collect(TraceWorkload(df), 1)[0]
    assert len(jobs) == 3
    assert all(j.source_id == "big" for j in jobs)
    assert sum(j.utilization for j in jobs) == pytest.approx(2.5)


def test_tiny_fraction_gets_min_util_and_zero_gpu_skipped():
    df = toy_df([["tiny", 0, 1, 0.01], ["cpu", 0, 1, 0.0]])
    jobs = collect(TraceWorkload(df, min_util=0.05), 1)[0]
    assert [j.source_id for j in jobs] == ["tiny"] and jobs[0].utilization == 0.05


def test_every_trace_job_delivered_once():
    df = trace_df()
    w = TraceWorkload(df)
    arr = collect(w, int(df["submit_step"].max()) + 2)
    sources = {j.source_id for v in arr.values() for j in v}
    assert sources == set(df["job_id"])
    assert w.exhausted(int(df["submit_step"].max()) + 2)


def test_keep_prob_thins_deterministically():
    df = toy_df([[f"j{i}", i, 1, 1.0] for i in range(2000)])
    a = collect(TraceWorkload(df, keep_prob=0.25), 2000, seed=3)
    b = collect(TraceWorkload(df, keep_prob=0.25), 2000, seed=3)
    n = sum(len(v) for v in a.values())
    assert 400 < n < 600
    assert [j.source_id for v in a.values() for j in v] == [j.source_id for v in b.values() for j in v]


def test_random_start_window():
    df = toy_df([[f"j{i}", i, 1, 1.0] for i in range(1000)])
    w = TraceWorkload(df, random_start=True, window=100)
    starts = set()
    for seed in range(5):
        arr = collect(w, 100, seed)
        first = arr[0][0].source_id
        starts.add(first)
        assert arr[0][0].submit_step == 0          # re-stamped to episode time
        assert w.exhausted(100) and not w.exhausted(99)
    assert len(starts) > 1


def test_trace_bad_input():
    with pytest.raises(ValueError):
        TraceWorkload(pd.DataFrame({"job_id": ["a"]}))
    with pytest.raises(ValueError):
        TraceWorkload(toy_df([["a", 0, 1, 1.0]]), keep_prob=0)


def test_env_runs_on_trace_and_terminates():
    df = trace_df()
    env = ThermalGPUEnv(EnvConfig(workload=TraceWorkload(df), max_steps=5000))
    env.reset(seed=0)
    from src.baselines import CoolestFirstPolicy
    pol = CoolestFirstPolicy()
    while True:
        _, _, term, trunc, info = env.step(pol(env))
        if term or trunc:
            break
    assert term, "trace finished, queue empty and nothing running -> terminated"
    expected_jobs = sum(max(1, int(np.ceil(g - 1e-9))) for g in df["gpu_request"])
    assert info["jobs_completed"] == expected_jobs
    for j in env.completed:
        assert j.submit_step <= j.start_step <= j.finish_step
