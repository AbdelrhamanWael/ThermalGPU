"""Multi-seed benchmark comparing cooperative MARL vs single-agent baselines (F3).

Compared policies:
1. ``marl_cooperative``: trained ``SchedulerMARLAgent`` + ``CoolingAgent``.
2. ``single_agent_reactive_hvac``: trained ``SchedulerMARLAgent`` + reactive HVAC.
3. ``single_agent_balanced_hvac``: trained ``SchedulerMARLAgent`` + balanced HVAC.
4. ``greedy_best_fit``: ``GreedyBestFit`` placement + reactive HVAC.
5. ``coolest_rack``: ``CoolestRack`` placement + reactive HVAC.

Outputs written to ``out_dir``:
- ``<name>_metrics.csv``
- ``<name>_summary.json``
- ``<name>_learning_curves.json``
- ``<name>_learning_curves.png`` (when ``plot=True``)
- ``<name>_cooling_energy.png`` (when ``plot=True``)
- ``<name>_peak_temp.png`` (when ``plot=True``)
- ``<name>_return.png`` (when ``plot=True``)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..agents.baselines import CoolestRack, GreedyBestFit
from ..agents.masking import target_mask
from ..config import make_env
from ..env.thermal_env import ThermalGPUEnv
from ..eval.benchmark_runner import EVAL_SEED_BASE, SLA_TARGET, TRAIN_SEED_BASE
from .cooling_agent import FixedCoolingController
from .marl_trainer import MARLTrainer, MARLTrainerConfig, SchedulerMARLAgent
from .pettingzoo_env import SchedulerStateDiscretizer, ThermalParallelEnv

METRIC_KEYS: list[str] = [
    "return",
    "steps",
    "energy_kwh",
    "cooling_energy_kwh",
    "it_energy_kwh",
    "peak_rack_temp",
    "mean_rack_temp",
    "pue",
    "throttle_gpu_steps",
    "violations",
    "jobs_completed",
    "jobs_dropped",
    "sla_job_completion",
    "sla_thermal",
]

DEFAULT_HYPER: dict[str, Any] = {
    "alpha": 0.2,
    "gamma": 0.9,
    "epsilon": 1.0,
    "epsilon_min": 0.05,
    "epsilon_decay": 0.995,
    "queue_potential": 0.0,
    "n_step": 1,
}


def _episode_metrics(
    env: ThermalGPUEnv,
    info: Mapping[str, Any],
    total_return: float,
    steps: int,
    terms: Mapping[str, float],
    cooling_energy_j: float,
    it_energy_j: float,
    peak_temp: float,
    mean_temp_samples: Sequence[float],
) -> dict[str, Any]:
    n_gpus = int(env.cfg.n_racks * env.cfg.gpus_per_rack)
    completed = int(info.get("jobs_completed", 0))
    dropped = int(info.get("jobs_dropped", 0))
    violations = int(info.get("total_violations", 0))
    throttle_w = float(env.cfg.reward.throttle)
    throttle_steps = (-float(terms.get("throttle", 0.0)) / throttle_w) if throttle_w else 0.0
    finished = completed + dropped
    return {
        "return": float(total_return),
        "steps": int(steps),
        "energy_kwh": float(info.get("total_energy_kwh", (cooling_energy_j + it_energy_j) / 3.6e6)),
        "cooling_energy_kwh": float(cooling_energy_j / 3.6e6),
        "it_energy_kwh": float(it_energy_j / 3.6e6),
        "peak_rack_temp": float(peak_temp),
        "mean_rack_temp": float(np.mean(mean_temp_samples)) if mean_temp_samples else 0.0,
        "pue": float(info.get("pue", 0.0)),
        "throttle_gpu_steps": float(throttle_steps),
        "violations": violations,
        "jobs_completed": completed,
        "jobs_dropped": dropped,
        "sla_job_completion": float(completed / finished) if finished else 1.0,
        "sla_thermal": float(1.0 - violations / max(1, n_gpus * max(1, steps))),
    }


def _rollout_parallel(
    parallel_env: ThermalParallelEnv,
    scheduler: SchedulerMARLAgent,
    cooling_agent,
    *,
    seed: int,
    learn: bool = False,
) -> dict[str, Any]:
    obs, infos = parallel_env.reset(seed=seed)
    total_return = 0.0
    steps = 0
    terms: dict[str, float] = {}
    cooling_j = 0.0
    it_j = 0.0
    peak_temp = 0.0
    mean_temps: list[float] = []
    last_info = infos["scheduler"]

    while parallel_env.agents:
        a_sched = scheduler.select_action(obs["scheduler"], info=infos["scheduler"], explore=learn)
        a_cool = cooling_agent.select_action(obs["cooling"], info=infos["cooling"], explore=learn)
        next_obs, rewards, termins, truncs, next_infos = parallel_env.step(
            {"scheduler": a_sched, "cooling": a_cool}
        )
        if learn:
            scheduler.update(
                obs["scheduler"],
                a_sched,
                rewards["scheduler"],
                next_obs["scheduler"],
                termins["scheduler"],
                truncs["scheduler"],
                info=next_infos["scheduler"],
            )
            cooling_agent.update(
                obs["cooling"],
                a_cool,
                rewards["cooling"],
                next_obs["cooling"],
                termins["cooling"],
                truncs["cooling"],
                info=next_infos["cooling"],
            )
        last_info = next_infos["scheduler"]
        rt = last_info.get("reward_terms") or {}
        for k, v in rt.items():
            terms[k] = terms.get(k, 0.0) + float(v)
        total_return += float(sum(rt.values()))
        stats = last_info.get("stats")
        if stats is not None:
            cooling_j += float(stats.cooling_energy)
            it_j += float(stats.it_energy)
        temps = last_info.get("rack_temps")
        if temps is not None and len(temps) > 0:
            peak_temp = max(peak_temp, float(np.max(temps)))
            mean_temps.append(float(np.mean(temps)))
        steps += 1
        obs, infos = next_obs, next_infos

    return _episode_metrics(
        parallel_env.env,
        last_info,
        total_return,
        steps,
        terms,
        cooling_j,
        it_j,
        peak_temp,
        mean_temps,
    )


def _rollout_fixed_hvac(
    env: ThermalGPUEnv,
    scheduler: SchedulerMARLAgent,
    controller: FixedCoolingController,
    discretizer: SchedulerStateDiscretizer,
    *,
    seed: int,
    learn: bool = False,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total_return = 0.0
    steps = 0
    terms: dict[str, float] = {}
    cooling_j = 0.0
    it_j = 0.0
    peak_temp = 0.0
    mean_temps: list[float] = []

    while True:
        sched_info = dict(info)
        sched_info["discrete_state"] = discretizer.encode(info)
        sched_info["action_mask"] = target_mask(env)

        sched_action = scheduler.select_action(obs, info=sched_info, explore=learn)
        cool_indices = controller.cooling_indices(info)
        action = np.array([int(sched_action)] + cool_indices, dtype=np.int64)

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        if learn:
            next_sched_info = dict(next_info)
            next_sched_info["discrete_state"] = discretizer.encode(next_info)
            next_sched_info["action_mask"] = target_mask(env)
            scheduler.update(
                obs,
                sched_action,
                reward,
                next_obs,
                terminated,
                truncated,
                info=next_sched_info,
            )

        rt = next_info.get("reward_terms") or {}
        for k, v in rt.items():
            terms[k] = terms.get(k, 0.0) + float(v)
        total_return += float(reward)
        stats = next_info.get("stats")
        if stats is not None:
            cooling_j += float(stats.cooling_energy)
            it_j += float(stats.it_energy)
        temps = next_info.get("rack_temps")
        if temps is not None and len(temps) > 0:
            peak_temp = max(peak_temp, float(np.max(temps)))
            mean_temps.append(float(np.mean(temps)))
        steps += 1
        obs, info = next_obs, next_info
        if terminated or truncated:
            break

    return _episode_metrics(
        env,
        info,
        total_return,
        steps,
        terms,
        cooling_j,
        it_j,
        peak_temp,
        mean_temps,
    )


def _rollout_baseline(
    env: ThermalGPUEnv,
    agent,
    *,
    seed: int,
) -> dict[str, Any]:
    obs, info = env.reset(seed=seed)
    total_return = 0.0
    steps = 0
    terms: dict[str, float] = {}
    cooling_j = 0.0
    it_j = 0.0
    peak_temp = 0.0
    mean_temps: list[float] = []

    while True:
        action = agent.select_action(obs, info=info, explore=False)
        next_obs, reward, terminated, truncated, next_info = env.step(action)
        rt = next_info.get("reward_terms") or {}
        for k, v in rt.items():
            terms[k] = terms.get(k, 0.0) + float(v)
        total_return += float(reward)
        stats = next_info.get("stats")
        if stats is not None:
            cooling_j += float(stats.cooling_energy)
            it_j += float(stats.it_energy)
        temps = next_info.get("rack_temps")
        if temps is not None and len(temps) > 0:
            peak_temp = max(peak_temp, float(np.max(temps)))
            mean_temps.append(float(np.mean(temps)))
        steps += 1
        obs, info = next_obs, next_info
        if terminated or truncated:
            break

    return _episode_metrics(
        env,
        info,
        total_return,
        steps,
        terms,
        cooling_j,
        it_j,
        peak_temp,
        mean_temps,
    )


def _aggregate(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in METRIC_KEYS:
        vals = [float(run[key]) for run in runs]
        out[key] = float(np.mean(vals))
        out[f"{key}_std"] = float(np.std(vals))
    out["sla_ok"] = bool(out["sla_job_completion"] >= SLA_TARGET)
    out["n_seeds"] = len(runs)
    return out


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    cols = ["agent", "seed"] + METRIC_KEYS
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in cols})


def _plot_results(
    summary: Mapping[str, Mapping[str, Any]],
    curves: Mapping[str, Sequence[Sequence[float]]],
    out: Path,
    name: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # 1. Learning curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for agent_name, seed_curves in curves.items():
        if not seed_curves:
            continue
        arr = np.asarray(seed_curves, dtype=float)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        x = np.arange(1, len(mean) + 1)
        ax.plot(x, mean, label=agent_name)
        ax.fill_between(x, mean - std, mean + std, alpha=0.15)
    ax.set_title("MARL Learning Curves")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Return")
    ax.grid(alpha=0.3)
    if curves:
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / f"{name}_learning_curves.png", dpi=150)
    plt.close(fig)

    agents = list(summary.keys())
    x_pos = np.arange(len(agents))

    def _bar(metric: str, title: str, ylabel: str, suffix: str) -> None:
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        means = [float(summary[a][metric]) for a in agents]
        stds = [float(summary[a][f"{metric}_std"]) for a in agents]
        ax.bar(x_pos, means, yerr=stds, capsize=4, alpha=0.85)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(agents, rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / f"{name}_{suffix}.png", dpi=150)
        plt.close(fig)

    _bar("cooling_energy_kwh", "Cooling Energy Comparison", "Cooling Energy (kWh)", "cooling_energy")
    _bar("peak_rack_temp", "Peak Rack Temperature Comparison", "Peak Temp (C)", "peak_temp")
    _bar("return", "Episode Return Comparison", "Mean Return", "return")


def run_marl_benchmark(
    config: str | Path | dict,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    episodes: int = 20,
    out_dir: str | Path = "results",
    name: str = "f3_marl_benchmark",
    team_reward_weight: float = 0.7,
    hyper: Optional[Mapping[str, Any]] = None,
    plot: bool = True,
) -> dict[str, Any]:
    """Train and evaluate cooperative MARL against single-agent baselines."""
    raw_env, _ = make_env(config)
    env_cfg = raw_env.unwrapped.cfg
    env_cfg.per_rack_cooling = True

    hp = dict(DEFAULT_HYPER, **(hyper or {}))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    curves: dict[str, list[list[float]]] = {
        "marl_cooperative": [],
        "single_agent_reactive_hvac": [],
        "single_agent_balanced_hvac": [],
    }

    for seed in seeds:
        s = int(seed)
        train_seed_base = TRAIN_SEED_BASE + s * 1000
        eval_seed = EVAL_SEED_BASE + s

        # 1. Cooperative MARL (scheduler + learned cooling agent)
        env_marl = ThermalGPUEnv(env_cfg)
        parallel_env = ThermalParallelEnv(env=env_marl, team_reward_weight=team_reward_weight)
        trainer_cfg = MARLTrainerConfig(
            episodes=episodes,
            seed=s,
            team_reward_weight=team_reward_weight,
            alpha=hp["alpha"],
            gamma=hp["gamma"],
            epsilon=hp["epsilon"],
            epsilon_min=hp["epsilon_min"],
            epsilon_decay=hp["epsilon_decay"],
            queue_potential=hp["queue_potential"],
            n_step=hp["n_step"],
        )
        trainer = MARLTrainer(env=parallel_env, config=trainer_cfg)
        marl_curve: list[float] = []
        for ep in range(int(episodes)):
            res = _rollout_parallel(
                parallel_env, trainer.scheduler, trainer.cooling, seed=train_seed_base + ep, learn=True
            )
            marl_curve.append(res["return"])
        curves["marl_cooperative"].append(marl_curve)
        marl_eval = _rollout_parallel(
            parallel_env, trainer.scheduler, trainer.cooling, seed=eval_seed, learn=False
        )
        rows.append({"agent": "marl_cooperative", "seed": s, **marl_eval})

        # 2 & 3. Fixed-HVAC single-agent baselines
        for agent_name, hvac_mode in (
            ("single_agent_reactive_hvac", "reactive"),
            ("single_agent_balanced_hvac", "balanced"),
        ):
            env_sa = ThermalGPUEnv(env_cfg)
            discretizer = SchedulerStateDiscretizer(env_cfg.n_racks)
            sched = SchedulerMARLAgent(
                n_states=discretizer.n_states,
                n_actions=env_sa.n_targets + 1,
                alpha=hp["alpha"],
                gamma=hp["gamma"],
                epsilon=hp["epsilon"],
                epsilon_min=hp["epsilon_min"],
                epsilon_decay=hp["epsilon_decay"],
                queue_potential=hp["queue_potential"],
                n_step=hp["n_step"],
                seed=s,
                sparse=True,
                env=env_sa,
            )
            controller = FixedCoolingController(
                env_cfg.n_racks,
                len(env_cfg.cooling_levels),
                per_rack_cooling=env_cfg.per_rack_cooling,
                mode=hvac_mode,
            )
            sa_curve: list[float] = []
            for ep in range(int(episodes)):
                res = _rollout_fixed_hvac(
                    env_sa, sched, controller, discretizer, seed=train_seed_base + ep, learn=True
                )
                sa_curve.append(res["return"])
            curves[agent_name].append(sa_curve)
            sa_eval = _rollout_fixed_hvac(
                env_sa, sched, controller, discretizer, seed=eval_seed, learn=False
            )
            rows.append({"agent": agent_name, "seed": s, **sa_eval})

        # 4 & 5. Rule-based baselines
        env_base = ThermalGPUEnv(env_cfg)
        for baseline_cls in (GreedyBestFit, CoolestRack):
            agent = baseline_cls.from_env(env_base, cooling="reactive")
            base_eval = _rollout_baseline(env_base, agent, seed=eval_seed)
            rows.append({"agent": agent.name, "seed": s, **base_eval})

    order = [
        "marl_cooperative",
        "single_agent_reactive_hvac",
        "single_agent_balanced_hvac",
        "greedy_best_fit",
        "coolest_rack",
    ]
    summary: dict[str, dict[str, Any]] = {}
    for agent_name in order:
        runs = [r for r in rows if r["agent"] == agent_name]
        if runs:
            summary[agent_name] = _aggregate(runs)

    _write_csv(out / f"{name}_metrics.csv", rows)
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    (out / f"{name}_learning_curves.json").write_text(json.dumps(curves))

    if plot:
        try:
            _plot_results(summary, curves, out, name)
        except Exception as exc:
            print(f"[marl_benchmark] plots skipped: {exc}")

    return {"rows": rows, "summary": summary, "curves": curves, "out_dir": str(out)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run F3 MARL vs single-agent benchmark.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--name", default="f3_marl_benchmark")
    parser.add_argument("--team-weight", type=float, default=0.7)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)

    result = run_marl_benchmark(
        args.config,
        seeds=args.seeds,
        episodes=args.episodes,
        out_dir=args.out_dir,
        name=args.name,
        team_reward_weight=args.team_weight,
        plot=not args.no_plots,
    )
    print(f"[marl_benchmark] wrote results to {result['out_dir']}")
    for agent_name, stats in result["summary"].items():
        print(
            f"  {agent_name:28s} return={stats['return']:8.2f} "
            f"cool_kwh={stats['cooling_energy_kwh']:6.2f} "
            f"peak_temp={stats['peak_rack_temp']:5.1f}C "
            f"pue={stats['pue']:.3f} sla={stats['sla_job_completion']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_HYPER",
    "METRIC_KEYS",
    "main",
    "run_marl_benchmark",
]
