"""Generate informative ``docs/f2_benchmark_success_rate_curves.png`` (Core Item 14).

Plots a 2-panel figure showing genuine learning progression across seeds:
  - Left panel:  Throttle-Free Step Rate (%) under default conditions
  - Right panel: SLA / Job Completion Rate (%) under a heavier Adaptive stress regime
    (``AdaptiveConfig(day_night_amplitude=6.0, random_events=True, difficulty=0.7)``
    with a higher ``arrival_rate`` so early exploration drops jobs).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env import AdaptiveConfig, EnvConfig, ThermalGPUEnv
from src.env.workload import SyntheticWorkload
from src.eval.benchmark_runner import build_agents
from src.eval.metrics_plotter import _smooth

SEEDS = [0, 1, 2]
N_EPISODES = 50
MAX_STEPS = 200
WINDOW = 10
AGENT_KEYS = ("q_learning", "sarsa", "expected_sarsa")


def _run_suite(cfg: EnvConfig) -> tuple[dict[str, list[list[float]]], dict[str, list[list[float]]]]:
    sla_histories: dict[str, list[list[float]]] = {k: [] for k in AGENT_KEYS}
    tf_histories: dict[str, list[list[float]]] = {k: [] for k in AGENT_KEYS}

    for key in AGENT_KEYS:
        for seed in SEEDS:
            env = ThermalGPUEnv(cfg)
            agent = build_agents(env, seed=seed)[key]
            ep_sla: list[float] = []
            ep_tf: list[float] = []
            for ep in range(N_EPISODES):
                obs, info = env.reset(seed=seed * 100 + ep)
                done = False
                steps = 0
                throttle_free = 0
                while not done:
                    action = agent.select_action(obs, info, explore=True)
                    next_obs, reward, terminated, truncated, next_info = env.step(action)
                    agent.update(obs, action, reward, next_obs, terminated, truncated, next_info)
                    obs, info = next_obs, next_info
                    steps += 1
                    if not any(g.throttled and not g.offline for g in env.dc.gpus):
                        throttle_free += 1
                    done = bool(terminated or truncated)
                completed = len(env.completed)
                dropped = int(env.jobs_dropped)
                finished = completed + dropped
                ep_sla.append(float(completed / finished) if finished > 0 else 1.0)
                ep_tf.append(float(throttle_free / steps) if steps > 0 else 1.0)
            sla_histories[key].append(ep_sla)
            tf_histories[key].append(ep_tf)

    return sla_histories, tf_histories


def _plot_panel(ax, histories: dict[str, list[list[float]]], title: str, ylabel: str) -> None:
    for name, runs in histories.items():
        if not runs:
            continue
        stacked = np.vstack([_smooth(run, WINDOW) * 100.0 for run in runs])
        mean = stacked.mean(axis=0)
        x = np.arange(mean.size)
        if stacked.shape[0] > 1:
            std = stacked.std(axis=0, ddof=1)
            ax.fill_between(x, np.clip(mean - std, 0.0, 100.0), np.clip(mean + std, 0.0, 100.0), alpha=0.18)
        ax.plot(x, mean, label=f"{name} (n={stacked.shape[0]})", linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel(f"Episode (moving average, window={WINDOW})")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-2.0, 105.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")


def main() -> None:
    default_cfg = EnvConfig(max_steps=MAX_STEPS)
    stress_cfg = EnvConfig(
        max_steps=MAX_STEPS,
        workload=SyntheticWorkload(arrival_rate=2.2),
        adaptive=AdaptiveConfig(
            day_night_amplitude=6.0,
            random_events=True,
            difficulty=0.7,
            base_event_rate=0.015,
        ),
    )

    _, default_tf = _run_suite(default_cfg)
    stress_sla, _ = _run_suite(stress_cfg)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=140)
    _plot_panel(
        ax1,
        default_tf,
        "Throttle-Free Step Rate (Default Env)",
        "Throttle-Free Steps (%)",
    )
    _plot_panel(
        ax2,
        stress_sla,
        "SLA / Job Completion Rate (Adaptive Stress Regime)",
        "SLA Completion Rate (%)",
    )
    fig.suptitle("F2 Success & Thermal-Safety Learning Curves", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    out_path = ROOT / "docs" / "f2_benchmark_success_rate_curves.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
