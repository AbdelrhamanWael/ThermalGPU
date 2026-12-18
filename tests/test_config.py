"""Task 1.7: config, seeding, logging."""

import csv
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.config import ConfigError, StepLogger, build_env_config, make_env, seed_everything
from src.env import SyntheticWorkload, ThermalGPUEnv, TraceWorkload

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(__file__).parent / "data"


@pytest.mark.parametrize("name", ["default.yaml", "adaptive.yaml"])
def test_shipped_configs_build_and_run(name):
    env, raw = make_env(ROOT / "configs" / name)
    env.reset(seed=raw["seed"])
    for _ in range(5):
        env.step(env.action_space.sample())


def test_trace_config_with_sample(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    raw = yaml.safe_load((ROOT / "configs" / "trace.yaml").read_text())
    raw["workload"]["task_table"] = str(DATA / "pai_task_table_sample.csv")
    raw["workload"]["job_table"] = str(DATA / "pai_job_table_sample.csv")
    raw["workload"]["keep_prob"] = 1.0
    raw["workload"]["random_start"] = False
    raw.pop("logging", None)
    env, _ = make_env(raw)
    assert isinstance(env.unwrapped.workload, TraceWorkload)
    env.reset(seed=0)
    env.step([env.unwrapped.defer_action, 0])


def test_values_reach_env():
    cfg = build_env_config({
        "env": {"n_racks": 3, "gpus_per_rack": 2, "cooling_levels": [0.5, 1.0]},
        "thermal": {"t_throttle": 80.0},
        "reward": {"energy": 2.0},
        "workload": {"type": "synthetic", "arrival_rate": 0.1},
        "adaptive": {"events": [{"type": "load_spike", "start": 3, "magnitude": 1.0}]},
    })
    assert cfg.n_racks == 3 and cfg.cooling_levels == (0.5, 1.0)
    assert cfg.thermal.t_throttle == 80.0 and cfg.reward.energy == 2.0
    assert isinstance(cfg.workload, SyntheticWorkload) and cfg.workload.arrival_rate == 0.1
    assert cfg.adaptive.events[0].type == "load_spike"


@pytest.mark.parametrize("raw, msg", [
    ({"envv": {}}, "unknown key"),
    ({"env": {"n_rack": 3}}, "n_rack"),
    ({"thermal": {"t_max": 50}}, "thermal"),
    ({"reward": {"engery": 1}}, "engery"),
    ({"workload": {"type": "magic"}}, "unknown workload type"),
    ({"workload": {"type": "trace"}}, "task_table"),
    ({"workload": {"type": "trace", "task_table": "nope.csv"}}, "not found"),
    ({"adaptive": {"events": [{"type": "meteor", "start": 0}]}}, "event"),
    ({"env": {"placement": "row"}}, "placement"),
    ({"env": []}, "mapping"),
])
def test_bad_config_gives_clear_error(raw, msg):
    with pytest.raises(ConfigError, match=msg):
        build_env_config(raw)


def test_seed_everything():
    seed_everything(5)
    a = (random.random(), np.random.rand())
    seed_everything(5)
    assert a == (random.random(), np.random.rand())


def test_same_config_same_run():
    def run():
        env, raw = make_env(ROOT / "configs" / "adaptive.yaml")
        env.reset(seed=raw["seed"])
        rng = np.random.default_rng(0)
        return [env.step(rng.integers(env.action_space.nvec))[1] for _ in range(100)]

    assert run() == run()


def test_step_logger_csv(tmp_path):
    path = tmp_path / "runs" / "log.csv"
    env = StepLogger(ThermalGPUEnv(), path)
    for ep in range(2):
        env.reset(seed=ep)
        for _ in range(7):
            env.step(env.action_space.sample())
    env.close()
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 14
    assert list(rows[0]) == env.columns
    assert {r["episode"] for r in rows} == {"0", "1"}
    assert [int(r["t"]) for r in rows[:7]] == list(range(1, 8))
    assert all(float(r["max_temp"]) >= 25.0 for r in rows)


def test_logging_from_config(tmp_path):
    out = tmp_path / "x.csv"
    env, _ = make_env({"env": {"max_steps": 3}, "logging": {"csv_path": str(out)}})
    assert isinstance(env, StepLogger)
    env.reset(seed=0)
    for _ in range(3):
        env.step(env.action_space.sample())
    env.close()
    assert len(out.read_text().strip().splitlines()) == 4
