"""Frozen policy vs. continual online learner under mid-run drift (Bonus 3).

    python -m src.online_rl.online_benchmark --seeds 0 1 2 3 4 \
        --scenario combined --pretrain-episodes 300 --deploy-episodes 40

Protocol (per seed)
-------------------
1. **Pretrain** one F2 tabular agent on the *stationary* environment.
2. **Deploy** three copies of it, paired on identical episode seeds, through a
   run of ``deploy_episodes`` episodes in which a drift (default: Rack 1
   cooling fault + ambient heatwave + heavier 4-GPU workload) hits at
   ``drift_episode`` / ``drift_step`` and stays for the rest of the run:

   ``frozen``         fixed greedy policy, never updated
   ``online_static``  continual learning at a constant small epsilon/alpha
                      (ignores the drift alarm)
   ``online_drift``   continual learning + drift-triggered exploration boost

   Every arm runs the same drift monitor, so the detection delay is reported
   for all of them; only ``online_drift`` reacts to it.

Metrics (``compute_run_metrics``; episode rewards are *episode returns*)
-----------------------------------------------------------------------
pre_drift_reward / post_drift_reward
    Mean return of the last ``pre_window`` complete episodes before the drift
    episode / of all complete episodes after it (``final_post_drift_reward``:
    the last ``final_window``). The drift episode itself is partial and left out.
recovery_time_{5,10,90}
    Steps from the drift until the arm has regained 5 % / 10 % / 90 % of the
    drift-induced loss. Progress is the *paired improvement over the frozen
    policy* on identical episodes (same env seed, hence the same workload),
    smoothed over ``recovery_window`` episodes, measured on a scale where 0 is
    the frozen policy's initial post-drift level and 1 is the pre-drift level.
    The drifted data centre is permanently worse (a tabular agent trained from
    scratch inside the drifted env also stays far below the pre-drift level),
    so the 90 % target mirrors the literal "recover to 90 % of pre-drift
    performance" criterion and is expected to stay unreached; 5 % / 10 % are
    the informative ones. ``recovered_*`` is 0/1; unrecovered runs are censored
    at the end of the run. The frozen arm is its own reference and never recovers.
cumulative_regret
    Sum over post-drift episodes of (pre-drift reward - episode return).
sla_completion_{pre,post}, sla_violations_{pre,post}
    jobs_completed / (completed + dropped) and GPUs that hit t_max, per episode.
throttle_gpu_steps_{pre,post}, throttle_events_{pre,post}
    GPU-steps spent throttled and 0 -> >0 throttle onsets, per episode.
detection_delay_steps, detected, false_alarms
    Steps from drift injection to the first alarm (censored at the end of the
    run if never detected), and alarms raised before the drift.

Outputs in ``out_dir`` (default ``results/``): ``<name>_metrics.csv`` (arm x seed),
``<name>_summary.json``, ``<name>_curves.json`` and three PNG plots.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import numpy as np

from ..agents.tabular import AGENTS
from ..config import make_env
from .drift_detector import DriftMonitor, MonitorConfig
from .drift_injector import SCENARIOS, DriftConfig, DriftInjector, make_drift_config
from .online_learner import AdaptationConfig, OnlineLearner

REPO_ROOT = Path(__file__).resolve().parents[2]
ARMS = ("frozen", "online_static", "online_drift")
PRETRAIN_SEED_BASE = 1_000
DEPLOY_SEED_BASE = 20_000

#: pretraining hyper-parameters, mirroring ``src.eval.benchmark_runner.HYPERPARAMS`` (F2)
PRETRAIN_HYPERPARAMS = {
    "alpha": 0.2, "gamma": 0.9, "epsilon": 1.0, "epsilon_min": 0.05,
    "epsilon_decay": 0.995, "queue_potential": 0.2,
}

ARM_LABELS = {"frozen": "Frozen policy", "online_static": "Online (no drift trigger)",
              "online_drift": "Online + drift adaptation"}
ARM_COLORS = {"frozen": "#7f7f7f", "online_static": "#1f77b4", "online_drift": "#d62728"}


@dataclass
class BenchmarkConfig:
    """Everything that defines one benchmark run (all fields serialisable)."""

    env_config: Union[str, dict] = "configs/f2_benchmark.yaml"
    scenario: str = "combined"
    drift: Optional[dict] = None                    # DriftConfig overrides
    seeds: tuple = (0, 1, 2, 3, 4)
    algorithm: str = "q_learning"
    pretrain_episodes: int = 300
    deploy_episodes: int = 40
    drift_episode: int = 8
    drift_step: int = 120
    arms: tuple = ARMS
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)
    recovery_fracs: tuple = (0.05, 0.10, 0.90)
    recovery_window: int = 3
    pre_window: int = 5
    final_window: int = 5
    reference_window: int = 3
    rolling_window: int = 360                        # steps, for the reward plot
    out_dir: str = "results"
    name: str = "online_rl"
    plot: bool = True
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise ValueError(f"scenario must be one of {SCENARIOS}")
        bad = [a for a in self.arms if a not in ARMS]
        if bad:
            raise ValueError(f"unknown arm(s) {bad}; choose from {ARMS}")
        if self.algorithm not in AGENTS:
            raise ValueError(f"algorithm must be one of {sorted(AGENTS)}")
        if self.drift_episode < 1:
            raise ValueError("drift_episode must be >= 1 (need pre-drift episodes)")
        if self.deploy_episodes <= self.drift_episode + 1:
            raise ValueError("deploy_episodes must leave complete post-drift episodes")
        if not self.seeds:
            raise ValueError("at least one seed is required")
        for name in ("recovery_window", "pre_window", "final_window", "reference_window"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if not all(0.0 < f <= 1.0 for f in self.recovery_fracs):
            raise ValueError("recovery_fracs must be in (0, 1]")

    def drift_config(self) -> DriftConfig:
        return make_drift_config(self.scenario, trigger_episode=self.drift_episode,
                                 trigger_step=self.drift_step, **(self.drift or {}))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["arms"], d["seeds"] = list(self.arms), list(self.seeds)
        d["recovery_fracs"] = list(self.recovery_fracs)
        return d


# ------------------------------------------------------------------------ run log
@dataclass
class RunLog:
    """Raw record of one deployment run (one arm, one seed)."""

    step_reward: np.ndarray
    step_throttled: np.ndarray
    step_temp: np.ndarray
    ep_return: np.ndarray
    ep_len: np.ndarray
    ep_completed: np.ndarray
    ep_dropped: np.ndarray
    ep_violations: np.ndarray
    ep_final_queue: np.ndarray
    ep_throttle_events: np.ndarray
    drift_step: int                       # global step count at injection
    drift_episode: int
    alarm_steps: list
    n_adaptations: int

    @property
    def total_steps(self) -> int:
        return int(self.step_reward.size)

    @property
    def ep_end(self) -> np.ndarray:
        """Global step count at the end of every episode."""
        return np.cumsum(self.ep_len)


def _resolve(path: Union[str, Path]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def build_env(cfg: BenchmarkConfig, drift: Optional[DriftConfig] = None):
    """A fresh env (``DriftInjector``-wrapped if ``drift`` is given) and its seed."""
    src = cfg.env_config if isinstance(cfg.env_config, dict) else str(_resolve(cfg.env_config))
    env, raw = make_env(src, seed_globals=False)
    return (DriftInjector(env, drift, seed=None) if drift is not None else env), raw


# ---------------------------------------------------------------------- pretrain
def pretrain(cfg: BenchmarkConfig, seed: int):
    """Train the F2 agent on the stationary env; returns the agent (greedy)."""
    env, _ = build_env(cfg)
    agent = AGENTS[cfg.algorithm].from_env(env.unwrapped, seed=seed, **PRETRAIN_HYPERPARAMS)
    base = PRETRAIN_SEED_BASE + 1000 * int(seed)
    for ep in range(cfg.pretrain_episodes):
        obs, info = env.reset(seed=base + ep)
        while True:
            action = agent.select_action(obs, info, explore=True)
            obs2, r, term, trunc, info2 = env.step(action)
            agent.update(obs, action, r, obs2, term, trunc, info2)
            obs, info = obs2, info2
            if term or trunc:
                break
    agent.epsilon = 0.0
    return agent


# ------------------------------------------------------------------------ deploy
def make_arm(name: str, pretrained, env, cfg: BenchmarkConfig, seed: int) -> OnlineLearner:
    """Fresh learner for ``arm`` starting from the pretrained Q table."""
    mode = "frozen" if name == "frozen" else "online"
    return OnlineLearner.from_agent(
        pretrained, env=env, seed=seed, mode=mode, adapt_on_drift=(name == "online_drift"),
        adaptation=cfg.adaptation, monitor=DriftMonitor(cfg.monitor))


def deploy(learner: OnlineLearner, env: DriftInjector, cfg: BenchmarkConfig, seed: int) -> RunLog:
    """Run ``deploy_episodes`` episodes through the drift schedule, learning online."""
    rewards, throttled, temps = [], [], []
    ep = {k: [] for k in ("return", "len", "completed", "dropped", "violations",
                          "queue", "events")}
    base = DEPLOY_SEED_BASE + 1000 * int(seed)
    for e in range(cfg.deploy_episodes):
        obs, info = env.reset(seed=base + e)
        total, steps, events, prev_thr = 0.0, 0, 0, 0
        while True:
            action = learner.select_action(obs, info, explore=True)
            obs2, r, term, trunc, info2 = env.step(action)
            learner.update(obs, action, r, obs2, term, trunc, info2)
            thr = int(info2["stats"].throttled_gpus)
            events += int(thr > 0 and prev_thr == 0)
            prev_thr = thr
            rewards.append(float(r))
            throttled.append(thr)
            temps.append(float(np.max(info2["rack_temps"])))
            total += float(r)
            steps += 1
            obs, info = obs2, info2
            if term or trunc:
                break
        ep["return"].append(total)
        ep["len"].append(steps)
        ep["completed"].append(int(info["jobs_completed"]))
        ep["dropped"].append(int(info["jobs_dropped"]))
        ep["violations"].append(int(info["total_violations"]))
        ep["queue"].append(int(info["queue_len"]))
        ep["events"].append(events)
    return RunLog(
        step_reward=np.array(rewards), step_throttled=np.array(throttled),
        step_temp=np.array(temps), ep_return=np.array(ep["return"]),
        ep_len=np.array(ep["len"], dtype=int), ep_completed=np.array(ep["completed"]),
        ep_dropped=np.array(ep["dropped"]), ep_violations=np.array(ep["violations"]),
        ep_final_queue=np.array(ep["queue"]), ep_throttle_events=np.array(ep["events"]),
        drift_step=int(env.drift_step), drift_episode=int(env.drift_episode),
        alarm_steps=list(learner.drift_alarm_steps), n_adaptations=learner.n_adaptations)


# ------------------------------------------------------------------------ metrics
def recovery_time(episode_returns: Sequence[float], target: float, window: int = 3) -> Optional[int]:
    """Episodes needed until the rolling mean return reaches ``target``.

    Returns the smallest ``k >= window`` such that the mean of
    ``episode_returns[k - window:k]`` is ``>= target`` (``k`` counts complete
    episodes after the drift), or ``None`` if that never happens.
    """
    r = np.asarray(episode_returns, dtype=float)
    for k in range(window, r.size + 1):
        if float(np.mean(r[k - window:k])) >= target:
            return k
    return None


def _mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(x)) if x.size else 0.0


def _sla(completed, dropped) -> float:
    done = np.asarray(completed, float) + np.asarray(dropped, float)
    return float(np.mean(np.where(done > 0, np.asarray(completed, float) / np.maximum(done, 1), 1.0)))


def _throttle_per_episode(log: RunLog) -> np.ndarray:
    edges = np.concatenate([[0], log.ep_end])
    return np.array([log.step_throttled[a:b].sum() for a, b in zip(edges[:-1], edges[1:])],
                    dtype=float)


def compute_run_metrics(log: RunLog, cfg: BenchmarkConfig,
                        ref_returns: Optional[np.ndarray] = None) -> dict:
    """Metrics of one run (see the module docstring); every value is a finite float.

    ``ref_returns`` are the episode returns of the reference (frozen) policy on
    the same episodes; the recovery metrics measure the improvement over them.
    Without it the run's own initial post-drift level is the reference.
    """
    d = log.drift_episode
    n_ep = log.ep_return.size
    pre = slice(max(0, d - cfg.pre_window), d)
    post = slice(d + 1, n_ep)
    pre_reward = _mean(log.ep_return[pre])
    post_returns = log.ep_return[post]
    own_initial = _mean(post_returns[:cfg.reference_window])
    if ref_returns is None:
        baseline = np.full(post_returns.shape, own_initial)
    else:
        baseline = np.asarray(ref_returns, dtype=float)[post]
    ref_level = _mean(baseline[:cfg.reference_window])
    improvement = post_returns - baseline            # paired, per post-drift episode
    thr = _throttle_per_episode(log)
    pre_slice_all, post_slice_all = slice(0, d), post

    out = {
        "pre_drift_reward": pre_reward,
        "post_drift_reward": _mean(post_returns),
        "final_post_drift_reward": _mean(post_returns[-cfg.final_window:]),
        "initial_post_drift_reward": own_initial,
        "drift_episode_return": float(log.ep_return[d]),
        "reward_drop": pre_reward - own_initial,
        "cumulative_regret": float(np.sum(pre_reward - post_returns)),
        "baseline_post_drift_reward": float(ref_level),
        "improvement_over_frozen": _mean(improvement),
    }
    remaining = log.total_steps - log.drift_step
    gap = pre_reward - ref_level                     # drift-induced loss of the baseline
    ends = log.ep_end
    for frac in cfg.recovery_fracs:
        pct = int(round(frac * 100))
        k = recovery_time(improvement, frac * gap, cfg.recovery_window) if gap > 1e-9 else 0
        recovered = k is not None
        steps = (0 if k == 0 else int(ends[d + k] - log.drift_step)) if recovered else remaining
        out[f"recovered_{pct}"] = float(recovered)
        out[f"recovery_time_steps_{pct}"] = float(steps)
        out[f"recovery_time_episodes_{pct}"] = float(k if recovered else post_returns.size)
    for tag, sl in (("pre", pre_slice_all), ("post", post_slice_all)):
        out[f"sla_completion_{tag}"] = _sla(log.ep_completed[sl], log.ep_dropped[sl])
        out[f"sla_violations_{tag}"] = _mean(log.ep_violations[sl])
        out[f"throttle_gpu_steps_{tag}"] = _mean(thr[sl])
        out[f"throttle_events_{tag}"] = _mean(log.ep_throttle_events[sl])
        out[f"final_queue_{tag}"] = _mean(log.ep_final_queue[sl])
        out[f"jobs_completed_{tag}"] = _mean(log.ep_completed[sl])
    alarms = np.asarray(log.alarm_steps, dtype=int)
    after = alarms[alarms > log.drift_step]
    out["detected"] = float(after.size > 0)
    out["detection_delay_steps"] = float(after[0] - log.drift_step if after.size else remaining)
    out["false_alarms"] = float(np.sum(alarms <= log.drift_step))
    out["n_alarms"] = float(alarms.size)
    out["n_adaptations"] = float(log.n_adaptations)
    return out


# ---------------------------------------------------------------------- benchmark
def _agg(values: Sequence[float]) -> dict:
    v = np.asarray(values, dtype=float)
    std = float(np.std(v, ddof=1)) if v.size > 1 else 0.0
    return {"mean": float(np.mean(v)), "std": std,
            "ci95": float(1.96 * std / math.sqrt(v.size)) if v.size > 1 else 0.0,
            "n": int(v.size)}


PAIRED_METRICS = ("post_drift_reward", "final_post_drift_reward", "cumulative_regret",
                  "throttle_gpu_steps_post", "recovery_time_steps_10")


def run_online_benchmark(cfg: Optional[BenchmarkConfig] = None, **overrides) -> dict:
    """Run the benchmark; returns ``{"config", "rows", "summary", "paired", "files"}``.

    Keyword ``overrides`` replace :class:`BenchmarkConfig` fields.
    """
    if cfg is None:
        cfg = BenchmarkConfig(**overrides)
    elif overrides:
        cfg = replace(cfg, **overrides)
    drift = cfg.drift_config()
    arms = [a for a in ARMS if a in cfg.arms]
    rows, logs = [], {a: {} for a in arms}
    for seed in cfg.seeds:
        pretrained = pretrain(cfg, seed)
        ref_returns: Optional[np.ndarray] = None
        for arm in arms:                              # "frozen" comes first in ARMS
            env, _ = build_env(cfg, drift)
            learner = make_arm(arm, pretrained, env, cfg, seed)
            log = deploy(learner, env, cfg, seed)
            if arm == "frozen":
                ref_returns = log.ep_return           # the frozen arm is its own reference
            metrics = compute_run_metrics(log, cfg, ref_returns)
            logs[arm][seed] = log
            rows.append({"arm": arm, "seed": int(seed), **metrics})
            if cfg.verbose:
                print(f"seed {seed} {arm:14s} pre {metrics['pre_drift_reward']:8.1f} "
                      f"post {metrics['post_drift_reward']:8.1f} "
                      f"delay {metrics['detection_delay_steps']:6.0f}")

    keys = [k for k in rows[0] if k not in ("arm", "seed")]
    summary = {arm: {k: _agg([r[k] for r in rows if r["arm"] == arm]) for k in keys}
               for arm in arms}
    paired = _paired(rows, arms)
    result = {"config": cfg.to_dict(), "drift": drift_summary(drift), "rows": rows,
              "summary": summary, "paired": paired, "files": {}}
    result["files"] = save_results(result, logs, cfg)
    return result


def drift_summary(drift: DriftConfig) -> dict:
    return {"scenario": drift.name, "components": list(drift.components),
            "rack": drift.rack, "cooling_efficiency": drift.cooling_efficiency,
            "ambient_delta": drift.ambient_delta, "heavy_job_rate": drift.heavy_job_rate,
            "gpus_per_heavy_job": drift.gpus_per_heavy_job}


def _paired(rows: Sequence[Mapping], arms: Sequence[str]) -> dict:
    out: dict = {}
    if "online_drift" not in arms:
        return out
    for other in ("frozen", "online_static"):
        if other not in arms:
            continue
        out[f"online_drift_minus_{other}"] = {}
        for metric in PAIRED_METRICS:
            a = {r["seed"]: r[metric] for r in rows if r["arm"] == "online_drift"}
            b = {r["seed"]: r[metric] for r in rows if r["arm"] == other}
            diff = np.array([a[s] - b[s] for s in a if s in b])
            # a positive difference is "better" for reward, negative for the others
            better = diff > 0 if "reward" in metric else diff < 0
            out[f"online_drift_minus_{other}"][metric] = {
                **_agg(diff), "seeds_better": int(better.sum()), "n": int(diff.size)}
    return out


# ------------------------------------------------------------------------ output
def save_results(result: dict, logs: Mapping, cfg: BenchmarkConfig) -> dict:
    out = _resolve(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    rows = result["rows"]
    csv_path = out / f"{cfg.name}_metrics.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    files["metrics_csv"] = str(csv_path)
    json_path = out / f"{cfg.name}_summary.json"
    json_path.write_text(json.dumps({k: result[k] for k in
                                     ("config", "drift", "summary", "paired")}, indent=2))
    files["summary_json"] = str(json_path)
    curves = {arm: {str(seed): {"episode_return": log.ep_return.tolist(),
                                "drift_step": log.drift_step,
                                "alarm_steps": [int(s) for s in log.alarm_steps]}
                    for seed, log in per_seed.items()} for arm, per_seed in logs.items()}
    curves_path = out / f"{cfg.name}_curves.json"
    curves_path.write_text(json.dumps(curves))
    files["curves_json"] = str(curves_path)
    if cfg.plot:
        files.update(plot_results(result, logs, cfg, out))
    return files


def _rolling(x: np.ndarray, window: int) -> np.ndarray:
    w = max(1, min(window, x.size))
    csum = np.cumsum(np.insert(x, 0, 0.0))
    out = np.empty(x.size)
    for i in range(x.size):
        lo = max(0, i + 1 - w)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def plot_results(result: dict, logs: Mapping, cfg: BenchmarkConfig, out: Path) -> dict:
    """Write the comparison plots; returns ``{name: path}``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = list(logs)
    files = {}
    any_log = next(iter(next(iter(logs.values())).values()))
    drift_step = any_log.drift_step

    # 1) rolling per-step reward with drift / detection markers
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for arm in arms:
        curves = np.stack([_rolling(l.step_reward, cfg.rolling_window)
                           for l in logs[arm].values()])
        x = np.arange(curves.shape[1])
        m, s = curves.mean(0), curves.std(0)
        ax.plot(x, m, color=ARM_COLORS[arm], label=ARM_LABELS[arm], lw=1.6)
        ax.fill_between(x, m - s, m + s, color=ARM_COLORS[arm], alpha=0.12)
    ax.axvline(drift_step, color="black", lw=1.6, label="drift injected")
    if "online_drift" in logs:
        firsts = [min([a for a in l.alarm_steps if a > drift_step], default=None)
                  for l in logs["online_drift"].values()]
        firsts = [f for f in firsts if f is not None]
        for f in firsts:
            ax.axvline(f, color=ARM_COLORS["online_drift"], lw=0.7, ls=":", alpha=0.6)
        if firsts:
            ax.axvline(float(np.mean(firsts)), color=ARM_COLORS["online_drift"], lw=1.6,
                       ls="--", label=f"drift detected (mean +{np.mean(firsts) - drift_step:.0f} steps)")
    ax.set(xlabel="environment step", ylabel=f"reward / step ({cfg.rolling_window}-step rolling mean)",
           title=f"Mid-run drift ({result['drift']['scenario']}): frozen vs. online learner "
                 f"(mean ± std over {len(cfg.seeds)} seeds)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    files["reward_curve_png"] = str(out / f"{cfg.name}_reward_curve.png")
    fig.savefig(files["reward_curve_png"], dpi=140)
    plt.close(fig)

    # 2) episode return
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for arm in arms:
        r = np.stack([l.ep_return for l in logs[arm].values()])
        x = np.arange(r.shape[1])
        ax.plot(x, r.mean(0), color=ARM_COLORS[arm], marker="o", ms=3, label=ARM_LABELS[arm])
        ax.fill_between(x, r.mean(0) - r.std(0), r.mean(0) + r.std(0),
                        color=ARM_COLORS[arm], alpha=0.12)
    ax.axvline(any_log.drift_episode + any_log.drift_step / max(1, any_log.ep_len[0]),
               color="black", lw=1.4, label="drift injected")
    ax.set(xlabel="deployment episode", ylabel="episode return",
           title="Episode return across the drift")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    files["episode_return_png"] = str(out / f"{cfg.name}_episode_return.png")
    fig.savefig(files["episode_return_png"], dpi=140)
    plt.close(fig)

    # 3) summary bars
    panels = [("post_drift_reward", "post-drift reward / episode"),
              ("recovery_time_steps_10", "recovery time, 10 % of loss regained (steps)"),
              ("throttle_gpu_steps_post", "throttled GPU-steps / episode (post)"),
              ("detection_delay_steps", "detection delay (steps)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, (key, title) in zip(axes, panels):
        for i, arm in enumerate(arms):
            s = result["summary"][arm][key]
            ax.bar(i, s["mean"], yerr=s["ci95"], color=ARM_COLORS[arm], capsize=3)
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([a.replace("online_", "online\n") for a in arms], fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Summary (mean ± 95% CI over seeds)", fontsize=10)
    fig.tight_layout()
    files["summary_png"] = str(out / f"{cfg.name}_summary.png")
    fig.savefig(files["summary_png"], dpi=140)
    plt.close(fig)
    return files


# --------------------------------------------------------------------------- CLI
def main(argv: Optional[Sequence[str]] = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/f2_benchmark.yaml")
    p.add_argument("--scenario", default="combined", choices=SCENARIOS)
    p.add_argument("--algorithm", default="q_learning", choices=sorted(AGENTS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--pretrain-episodes", type=int, default=300)
    p.add_argument("--deploy-episodes", type=int, default=40)
    p.add_argument("--drift-episode", type=int, default=8)
    p.add_argument("--drift-step", type=int, default=120)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--name", default="online_rl")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--quiet", action="store_true")
    a = p.parse_args(argv)
    cfg = BenchmarkConfig(
        env_config=a.config, scenario=a.scenario, algorithm=a.algorithm, seeds=tuple(a.seeds),
        pretrain_episodes=a.pretrain_episodes, deploy_episodes=a.deploy_episodes,
        drift_episode=a.drift_episode, drift_step=a.drift_step, arms=tuple(a.arms),
        out_dir=a.out_dir, name=a.name, plot=not a.no_plots, verbose=not a.quiet)
    result = run_online_benchmark(cfg)
    print_summary(result)
    for label, path in result["files"].items():
        print(f"wrote {path}")
    return result


def print_summary(result: dict) -> None:
    s = result["summary"]
    cols = ["pre_drift_reward", "post_drift_reward", "final_post_drift_reward",
            "recovery_time_steps_10", "recovered_10", "throttle_gpu_steps_post",
            "sla_completion_post", "detection_delay_steps"]
    print(f"\n{'arm':15s}" + "".join(f"{c[:17]:>19s}" for c in cols))
    for arm, metrics in s.items():
        print(f"{arm:15s}" + "".join(f"{metrics[c]['mean']:19.2f}" for c in cols))
    for name, block in result["paired"].items():
        m = block["post_drift_reward"]
        print(f"{name}: post-drift reward diff {m['mean']:+.1f} ± {m['ci95']:.1f} "
              f"(better in {m['seeds_better']}/{m['n']} seeds)")


if __name__ == "__main__":
    main()
