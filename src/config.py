"""Config loading, global seeding and per-step CSV logging (Task 1.7).

    from src.config import make_env
    env, cfg = make_env("configs/default.yaml")

YAML sections (all optional; unknown keys are an error so typos don't pass
silently):

    seed: 0
    env:       EnvConfig fields (n_racks, gpus_per_rack, cooling_levels, ...)
    thermal:   ThermalParams fields
    reward:    RewardWeights fields
    workload:  type: synthetic | trace, plus that workload's options
    adaptive:  AdaptiveConfig fields; events: list of Event dicts
    tariff:    TariffConfig fields (peak_multiplier, peak_steps, cycle_steps); off if absent
    logging:   csv_path: runs/log.csv
"""

from __future__ import annotations

import csv
import dataclasses
import os
import random
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np
import yaml

from .env.thermal_env import EnvConfig, RewardWeights, TariffConfig, ThermalGPUEnv
from .env.adaptive_controller import AdaptiveConfig, Event
from .env.physics_model import ThermalParams
from .env.workload import SyntheticWorkload, TraceWorkload

TOP_KEYS = {"seed", "env", "thermal", "reward", "workload", "adaptive", "tariff", "logging"}
ENV_KEYS = {f.name for f in dataclasses.fields(EnvConfig)} - {
    "thermal", "reward", "workload", "adaptive", "tariff"}
SYNTH_KEYS = {"type", "arrival_rate", "mean_duration", "util_range"}
TRACE_KEYS = {
    "type", "task_table", "job_table", "cache_dir", "split", "train_frac",
    "keep_prob", "random_start", "window", "min_util",
    "gpu_only", "statuses", "time_scale", "max_duration",
}
LOG_KEYS = {"csv_path"}


class ConfigError(ValueError):
    pass


def _check_keys(section: str, given: dict, allowed: set[str]) -> None:
    if not isinstance(given, dict):
        raise ConfigError(f"section '{section}' must be a mapping, got {type(given).__name__}")
    unknown = set(given) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in '{section}': {sorted(unknown)}; "
                          f"allowed: {sorted(allowed)}")


def _build(cls, section: str, given: dict):
    _check_keys(section, given, {f.name for f in dataclasses.fields(cls)})
    try:
        return cls(**given)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"invalid '{section}': {e}") from e


def _section(raw: dict, name: str) -> dict:
    sec = raw.get(name)
    if sec is None:
        return {}
    if not isinstance(sec, dict):
        raise ConfigError(f"section '{name}' must be a mapping, got {type(sec).__name__}")
    return dict(sec)


def load_yaml(path: str | Path) -> dict:
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError("config file must contain a mapping at the top level")
    return raw


def build_env_config(raw: dict, base_dir: Optional[Path] = None) -> EnvConfig:
    """Turn a parsed config dict into an EnvConfig (validated)."""
    _check_keys("<top>", raw, TOP_KEYS)
    env_kw = _section(raw, "env")
    _check_keys("env", env_kw, ENV_KEYS)
    for k in ("cooling_levels", "temp_bin_edges", "load_bin_edges", "queue_bin_edges"):
        if k in env_kw:
            env_kw[k] = tuple(env_kw[k])
    thermal = _build(ThermalParams, "thermal", _section(raw, "thermal"))
    reward = _build(RewardWeights, "reward", _section(raw, "reward"))
    tariff = _build(TariffConfig, "tariff", _section(raw, "tariff"))

    adaptive = None
    if raw.get("adaptive"):
        ad = _section(raw, "adaptive")
        evs = ad.pop("events", []) or []
        try:
            events = tuple(Event(**e) for e in evs)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"invalid adaptive event: {e}") from e
        adaptive = _build(AdaptiveConfig, "adaptive", {**ad, "events": events})

    n_gpus = env_kw.get("n_racks", 4) * env_kw.get("gpus_per_rack", 8)
    workload = build_workload(_section(raw, "workload"), thermal.dt, n_gpus, base_dir)
    try:
        return EnvConfig(**env_kw, thermal=thermal, reward=reward,
                         workload=workload, adaptive=adaptive, tariff=tariff)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"invalid 'env': {e}") from e


def build_workload(w: dict, dt: float, cluster_gpus: int, base_dir: Optional[Path] = None):
    kind = w.get("type", "synthetic")
    if kind == "synthetic":
        _check_keys("workload", w, SYNTH_KEYS)
        kw = {k: v for k, v in w.items() if k != "type"}
        if "util_range" in kw:
            kw["util_range"] = tuple(kw["util_range"])
        try:
            return SyntheticWorkload(**kw)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"invalid 'workload': {e}") from e
    if kind == "trace":
        _check_keys("workload", w, TRACE_KEYS)
        from .data import load_jobs, time_split

        def resolve(p):
            if p is None:
                return None
            p = Path(p)
            return p if p.is_absolute() or base_dir is None else (base_dir / p)

        if "task_table" not in w:
            raise ConfigError("trace workload needs 'task_table'")
        task_path = resolve(w["task_table"])
        if not task_path.exists():
            raise ConfigError(f"task table not found: {task_path} "
                              "(run scripts/download_trace.py first)")
        prep = {k: w[k] for k in ("gpu_only", "time_scale", "max_duration") if k in w}
        if "statuses" in w:
            prep["statuses"] = tuple(w["statuses"])
        jobs = load_jobs(task_path, resolve(w.get("job_table")),
                         cache_dir=resolve(w.get("cache_dir", "data/cache")),
                         dt=dt, cluster_gpus=cluster_gpus, **prep)
        split = w.get("split", "all")
        if split in ("train", "test"):
            train, test = time_split(jobs, w.get("train_frac", 0.8))
            jobs = train if split == "train" else test
        elif split != "all":
            raise ConfigError("workload.split must be all, train or test")
        kw = {k: w[k] for k in ("keep_prob", "random_start", "window", "min_util") if k in w}
        try:
            return TraceWorkload(jobs, **kw)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"invalid 'workload': {e}") from e
    raise ConfigError(f"unknown workload type {kind!r} (synthetic | trace)")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy (and torch if installed). Envs are seeded via reset(seed=)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch  # type: ignore
        torch.manual_seed(seed)
    except ImportError:
        pass


def make_env(config: str | Path | dict, seed_globals: bool = True):
    """Build an env from a YAML path or dict. Returns (env, raw_config).

    If ``logging.csv_path`` is set the env is wrapped in a StepLogger. Pass
    ``raw_config["seed"]`` to ``env.reset(seed=...)`` for reproducible runs.
    Relative paths in the config are relative to the current working
    directory (run scripts from the repo root).
    """
    raw = load_yaml(config) if isinstance(config, (str, Path)) else dict(config)
    env_cfg = build_env_config(raw)
    raw.setdefault("seed", 0)
    if seed_globals:
        seed_everything(int(raw["seed"]))
    env: gym.Env = ThermalGPUEnv(env_cfg)
    log = _section(raw, "logging")
    _check_keys("logging", log, LOG_KEYS)
    if log.get("csv_path"):
        env = StepLogger(env, log["csv_path"])
    return env, raw


class StepLogger(gym.Wrapper):
    """Append one CSV row per step (for plots, the GUI in F6, comparisons in F2)."""

    BASE_COLS = [
        "episode", "t", "reward", "energy_kwh", "pue", "max_temp", "mean_temp",
        "throttled_gpus", "offline_gpus", "violations", "queue_len", "running",
        "jobs_completed", "jobs_dropped", "jobs_preempted", "ambient_temp",
        "invalid_action",
    ]
    TERM_COLS = ["energy", "throttle", "violation", "wait", "drop", "invalid", "complete"]

    def __init__(self, env: gym.Env, path: str | Path) -> None:
        super().__init__(env)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        n_racks = self.env.unwrapped.cfg.n_racks
        self.columns = (self.BASE_COLS + [f"r_{t}" for t in self.TERM_COLS]
                        + [f"cooling_{i}" for i in range(n_racks)])
        self._fh = open(self.path, "w", newline="")
        self._writer = csv.writer(self._fh)
        self._writer.writerow(self.columns)
        self.episode = -1

    def reset(self, **kwargs):
        self.episode += 1
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, term, trunc, info = self.env.step(action)
        s = info["stats"]
        rt = info["reward_terms"]
        u = self.env.unwrapped
        row = [
            self.episode, info["t"], reward, info["total_energy_kwh"], info["pue"],
            s.max_temp, s.mean_temp, s.throttled_gpus, s.offline_gpus, s.violations,
            info["queue_len"], info["running"], info["jobs_completed"],
            info["jobs_dropped"], info["jobs_preempted"],
            info["conditions"]["ambient_temp"], int(info["invalid_action"]),
        ] + [rt.get(k, 0.0) for k in self.TERM_COLS] + [r.cooling_level for r in u.dc.racks]
        self._writer.writerow(row)
        return obs, reward, term, trunc, info

    def close(self):
        if not self._fh.closed:
            self._fh.close()
        super().close()
