"""Paired benchmark: 2-level Hierarchical RL vs. flat F2 agents (Bonus 5).

Evaluates the following agents on the exact same environment
(``ThermalGPUEnv(EnvConfig())``) and exact same 20 seeds (``range(100, 120)``):
  - ``hrl_agent`` (``HRLAgent`` with ``models/hrl_manager.npy`` & ``hrl_executor.npy``)
  - ``flat_q_learning`` (``models/f2_q_learning.pkl``)
  - ``flat_sarsa`` (``models/f2_sarsa.pkl``)
  - ``flat_expected_sarsa`` (``models/f2_expected_sarsa.pkl``)
  - ``flat_q_averaging`` (ensemble built over the loaded F2 tabular agents)

Saves:
  - ``results/f4_hrl_vs_flat_summary.json``
  - ``results/f4_hrl_vs_flat_comparison.png``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.env import EnvConfig, ThermalGPUEnv
from src.eval.benchmark_runner import build_agents
from src.gui.agent_bridge import HRLAgent, load_f2_checkpoints
from src.hrl.high_level_manager import HighLevelManager, OperatingMode
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper

SEEDS = list(range(100, 120))
MAX_STEPS = 240
MAX_OPTION_DURATION = 20
OPTION_NAMES = ("ECO_POWER_CAP", "BALANCED_SLA", "MAX_THROUGHPUT")


def _build_eval_agents(env: ThermalGPUEnv, seed: int) -> dict[str, object]:
    f2_agents = build_agents(env, seed=seed)
    load_f2_checkpoints(f2_agents, ROOT / "models")
    for ag in f2_agents.values():
        if hasattr(ag, "epsilon"):
            ag.epsilon = 0.0

    hrl = HRLAgent(env, model_dir=ROOT / "models", explore=False, seed=seed)

    selected: dict[str, object] = {
        "hrl_agent": hrl,
        "flat_q_learning": f2_agents["q_learning"],
        "flat_sarsa": f2_agents["sarsa"],
        "flat_expected_sarsa": f2_agents["expected_sarsa"],
    }
    if "ensemble_q_averaging" in f2_agents:
        selected["flat_q_averaging"] = f2_agents["ensemble_q_averaging"]
    elif "q_averaging" in f2_agents:
        selected["flat_q_averaging"] = f2_agents["q_averaging"]
    return selected


def _evaluate_agent(agent_key: str) -> dict:
    rewards, sla_rates, success_rates = [], [], []
    throttled_list, violations_list, energy_list, pue_list = [], [], [], []
    option_counts = {name: 0 for name in OPTION_NAMES}
    option_taus: list[int] = []

    for seed in SEEDS:
        env = ThermalGPUEnv(EnvConfig(max_steps=MAX_STEPS))
        if agent_key == "hrl_agent":
            manager = HighLevelManager(gamma=0.99, option_horizon=MAX_OPTION_DURATION, seed=seed)
            executor = LowLevelExecutor(gamma=0.99, seed=seed)
            manager.load(ROOT / "models" / "hrl_manager.npy")
            executor.load(ROOT / "models" / "hrl_executor.npy")
            wrapper = SemiMDPWrapper(env, gamma=0.99)
            _, info = wrapper.reset(seed=seed)
            macro_state = manager.discretize_macro_state(info)
            throttled_steps = 0
            done = False

            while not done:
                option = manager.select_option(macro_state, explore=False)
                opt_name = OperatingMode(option).name
                option_counts[opt_name] = option_counts.get(opt_name, 0) + 1
                _, _, tau, terminated, truncated, next_info = wrapper.step_option(
                    option=option,
                    executor=executor,
                    max_duration=MAX_OPTION_DURATION,
                    explore=False,
                )
                option_taus.append(int(tau))
                throttled_steps += int(next_info.get("option_throttled_racks", 0))
                macro_state = manager.discretize_macro_state(next_info)
                info = next_info
                done = bool(terminated or truncated)

            total_reward = float(info.get("hrl_total_reward", 0.0))
        else:
            agent = _build_eval_agents(env, seed=seed)[agent_key]
            if hasattr(agent, "reset"):
                agent.reset(seed=seed)

            obs, info = env.reset(seed=seed)
            total_reward = 0.0
            throttled_steps = 0
            done = False

            while not done:
                action = agent.select_action(obs, info, explore=False)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                throttled_steps += int(sum(g.throttled and not g.offline for g in env.dc.gpus))
                done = bool(terminated or truncated)

        completed = len(env.completed)
        dropped = int(env.jobs_dropped)
        finished = completed + dropped
        sla = float(completed / finished) if finished > 0 else 1.0

        rewards.append(total_reward)
        sla_rates.append(sla)
        success_rates.append(1.0 if dropped == 0 else 0.0)
        throttled_list.append(float(throttled_steps))
        violations_list.append(float(env.dc.total_violations))
        energy_list.append(float(info.get("total_energy_kwh", env.dc.total_energy / 3.6e6)))
        pue_list.append(float(env.dc.pue))

    out: dict = {
        "episode_reward_mean": float(np.mean(rewards)),
        "episode_reward_std": float(np.std(rewards)),
        "sla_rate_mean": float(np.mean(sla_rates)),
        "sla_rate_std": float(np.std(sla_rates)),
        "success_rate_mean": float(np.mean(success_rates)),
        "success_rate_std": float(np.std(success_rates)),
        "throttled_gpu_steps_mean": float(np.mean(throttled_list)),
        "throttled_gpu_steps_std": float(np.std(throttled_list)),
        "thermal_violations_mean": float(np.mean(violations_list)),
        "thermal_violations_std": float(np.std(violations_list)),
        "total_energy_kwh_mean": float(np.mean(energy_list)),
        "total_energy_kwh_std": float(np.std(energy_list)),
        "pue_mean": float(np.mean(pue_list)),
        "pue_std": float(np.std(pue_list)),
    }
    if agent_key == "hrl_agent":
        out["option_selection_counts"] = option_counts
        out["mean_option_duration_tau"] = float(np.mean(option_taus)) if option_taus else 0.0
    return out


def _save_plot(agents_summary: dict, out_path: Path) -> None:
    keys = list(agents_summary.keys())
    labels = [k.replace("flat_", "").replace("_agent", "").replace("_", "\n") for k in keys]
    colors = ["#2ca02c" if k == "hrl_agent" else "#1f77b4" for k in keys]

    rew_means = [agents_summary[k]["episode_reward_mean"] for k in keys]
    rew_stds = [agents_summary[k]["episode_reward_std"] for k in keys]
    thr_means = [agents_summary[k]["throttled_gpu_steps_mean"] for k in keys]
    thr_stds = [agents_summary[k]["throttled_gpu_steps_std"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    x = np.arange(len(keys))

    ax1.bar(x, rew_means, yerr=rew_stds, capsize=4, color=colors, alpha=0.88)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("Mean Episode Return (+/- std), seeds 100..119")
    ax1.set_ylabel("Episode Return")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(x, thr_means, yerr=thr_stds, capsize=4, color=colors, alpha=0.88)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_title("Mean Throttled GPU-Steps (+/- std), seeds 100..119")
    ax2.set_ylabel("Throttled GPU-Steps")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    probe_env = ThermalGPUEnv(EnvConfig(max_steps=MAX_STEPS))
    agent_keys = list(_build_eval_agents(probe_env, seed=100).keys())

    agents_summary = {k: _evaluate_agent(k) for k in agent_keys}
    hrl = agents_summary["hrl_agent"]
    fq = agents_summary["flat_q_learning"]
    delta = {
        "episode_reward_delta": float(hrl["episode_reward_mean"] - fq["episode_reward_mean"]),
        "sla_rate_delta": float(hrl["sla_rate_mean"] - fq["sla_rate_mean"]),
        "success_rate_delta": float(hrl["success_rate_mean"] - fq["success_rate_mean"]),
        "throttled_gpu_steps_delta": float(hrl["throttled_gpu_steps_mean"] - fq["throttled_gpu_steps_mean"]),
        "thermal_violations_delta": float(hrl["thermal_violations_mean"] - fq["thermal_violations_mean"]),
        "total_energy_kwh_delta": float(hrl["total_energy_kwh_mean"] - fq["total_energy_kwh_mean"]),
        "pue_delta": float(hrl["pue_mean"] - fq["pue_mean"]),
    }

    summary = {
        "seeds": SEEDS,
        "max_steps": MAX_STEPS,
        "agents": agents_summary,
        "delta_vs_flat_q_learning": delta,
    }

    json_path = results_dir / "f4_hrl_vs_flat_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    png_path = results_dir / "f4_hrl_vs_flat_comparison.png"
    _save_plot(agents_summary, png_path)

    print(f"Wrote {json_path} and {png_path}")
    for k, v in agents_summary.items():
        print(
            f"{k}: reward={v['episode_reward_mean']:.2f} +/- {v['episode_reward_std']:.2f}, "
            f"sla={v['sla_rate_mean']:.3f}, throttled={v['throttled_gpu_steps_mean']:.1f}, "
            f"pue={v['pue_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
