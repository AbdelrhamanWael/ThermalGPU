"""Benchmark fixed-difficulty vs. automatic difficulty controller (Bonus 4).

Evaluates the trained F2 Q-Learning agent across 3 seeds and 20 episodes per
seed under two regimes:
  1. ``fixed_difficulty`` -- ``AdaptiveConfig(difficulty=0.5)`` held constant.
  2. ``adaptive_auto_difficulty`` -- ``AutoDifficultyController`` adjusts
     ``difficulty`` after each episode from rolling Average Reward and Success Rate.

Saves:
  - ``results/b4_adaptive_vs_fixed_summary.json``
  - ``results/b4_adaptive_vs_fixed.png``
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

from src.env import AdaptiveConfig, EnvConfig, ThermalGPUEnv
from src.env.auto_difficulty import AutoDifficultyConfig, AutoDifficultyController
from src.eval.benchmark_runner import build_agents
from src.gui.agent_bridge import load_f2_checkpoints

SEEDS = [42, 43, 44]
N_EPISODES = 20
FIXED_DIFFICULTY = 0.5
MAX_STEPS = 240


def _make_q_agent(env: ThermalGPUEnv, seed: int):
    agents = build_agents(env, seed=seed)
    load_f2_checkpoints(agents, ROOT / "models")
    agent = agents["q_learning"]
    if hasattr(agent, "epsilon"):
        agent.epsilon = 0.0
    return agent


def _run_episode(env: ThermalGPUEnv, agent, ep_seed: int) -> dict:
    obs, info = env.reset(seed=ep_seed)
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
    if dropped == 0:
        success_rate = 1.0
    else:
        success_rate = float(completed / (completed + dropped)) if (completed + dropped) > 0 else 0.0

    return {
        "episode_reward": total_reward,
        "success_rate": success_rate,
        "throttled_gpu_steps": throttled_steps,
    }


def _evaluate_arm(arm: str) -> dict:
    all_rewards = np.zeros((len(SEEDS), N_EPISODES), dtype=float)
    all_success = np.zeros((len(SEEDS), N_EPISODES), dtype=float)
    all_throttled = np.zeros((len(SEEDS), N_EPISODES), dtype=float)
    all_diff = np.zeros((len(SEEDS), N_EPISODES), dtype=float)
    diff_trajectories: dict[str, list[float]] = {}

    base_adaptive = AdaptiveConfig(
        day_night_amplitude=4.0,
        random_events=True,
        difficulty=FIXED_DIFFICULTY,
        base_event_rate=0.01,
    )

    for s_idx, seed in enumerate(SEEDS):
        ctrl = AutoDifficultyController(AutoDifficultyConfig()) if arm == "adaptive_auto_difficulty" else None
        cur_adaptive = ctrl.build_adaptive_config(base_adaptive) if ctrl is not None else base_adaptive
        seed_diffs: list[float] = []

        for ep in range(N_EPISODES):
            cfg = EnvConfig(max_steps=MAX_STEPS, adaptive=cur_adaptive)
            env = ThermalGPUEnv(cfg)
            agent = _make_q_agent(env, seed=seed)
            metrics = _run_episode(env, agent, ep_seed=seed * 1000 + ep)

            all_rewards[s_idx, ep] = metrics["episode_reward"]
            all_success[s_idx, ep] = metrics["success_rate"]
            all_throttled[s_idx, ep] = metrics["throttled_gpu_steps"]
            all_diff[s_idx, ep] = float(cur_adaptive.difficulty)
            seed_diffs.append(float(cur_adaptive.difficulty))

            if ctrl is not None:
                ctrl.record_episode(metrics["episode_reward"], metrics["success_rate"])
                cur_adaptive = ctrl.build_adaptive_config(base_adaptive)

        diff_trajectories[str(seed)] = seed_diffs

    return {
        "episode_reward_mean": float(all_rewards.mean()),
        "episode_reward_std": float(all_rewards.std()),
        "success_rate_mean": float(all_success.mean()),
        "success_rate_std": float(all_success.std()),
        "throttled_gpu_steps_mean": float(all_throttled.mean()),
        "throttled_gpu_steps_std": float(all_throttled.std()),
        "final_difficulty_mean": float(all_diff[:, -1].mean()),
        "difficulty_trajectory": diff_trajectories,
        "per_episode_reward_mean": all_rewards.mean(axis=0).tolist(),
        "per_episode_reward_std": all_rewards.std(axis=0).tolist(),
        "per_episode_success_mean": all_success.mean(axis=0).tolist(),
        "per_episode_difficulty_mean": all_diff.mean(axis=0).tolist(),
    }


def _save_plot(summary: dict, out_path: Path) -> None:
    episodes = np.arange(1, N_EPISODES + 1)
    fixed = summary["fixed_difficulty"]
    adapt = summary["adaptive_auto_difficulty"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    # Left panel: Episode Return (mean +/- std)
    for label, data, color in [
        ("Fixed Difficulty (0.5)", fixed, "#1f77b4"),
        ("Adaptive Auto-Difficulty", adapt, "#ff7f0e"),
    ]:
        mean = np.array(data["per_episode_reward_mean"])
        std = np.array(data["per_episode_reward_std"])
        ax1.plot(episodes, mean, label=label, color=color, linewidth=2)
        ax1.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.2)

    ax1.set_title("Episode Return: Fixed vs. Adaptive Difficulty")
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Episode Return")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    # Right panel: Difficulty trajectory and rolling success rate
    ax2.plot(
        episodes,
        adapt["per_episode_difficulty_mean"],
        label="Adaptive Difficulty",
        color="#ff7f0e",
        linewidth=2,
    )
    ax2.axhline(
        FIXED_DIFFICULTY,
        label="Fixed Difficulty (0.5)",
        color="#1f77b4",
        linestyle="--",
        linewidth=1.5,
    )
    ax2.plot(
        episodes,
        adapt["per_episode_success_mean"],
        label="Adaptive Success Rate",
        color="#2ca02c",
        linewidth=2,
        linestyle="-.",
    )
    ax2.set_title("Difficulty Trajectory & Success Rate")
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Value (0.0 to 1.0)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "seeds": SEEDS,
        "n_episodes": N_EPISODES,
        "max_steps": MAX_STEPS,
        "fixed_difficulty": _evaluate_arm("fixed_difficulty"),
        "adaptive_auto_difficulty": _evaluate_arm("adaptive_auto_difficulty"),
    }

    json_path = results_dir / "b4_adaptive_vs_fixed_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    png_path = results_dir / "b4_adaptive_vs_fixed.png"
    _save_plot(summary, png_path)

    print(f"Wrote {json_path} and {png_path}")
    for arm in ("fixed_difficulty", "adaptive_auto_difficulty"):
        d = summary[arm]
        print(
            f"{arm}: reward={d['episode_reward_mean']:.2f} +/- {d['episode_reward_std']:.2f}, "
            f"success={d['success_rate_mean']:.3f}, "
            f"throttled={d['throttled_gpu_steps_mean']:.1f}, "
            f"final_diff={d['final_difficulty_mean']:.2f}"
        )


if __name__ == "__main__":
    main()
