"""One-shot F4 HRL training + evaluation pipeline.

Trains HighLevelManager / LowLevelExecutor on the official ThermalGPUEnv
for TRAIN_EPISODES episodes with epsilon annealed smoothly from 1.0 to 0.05,
saves checkpoints to models/, then evaluates greedily on TEST_EPISODES
held-out episodes and writes results/hrl_eval.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.env import EnvConfig, ThermalGPUEnv
from src.hrl.high_level_manager import HighLevelManager, OperatingMode
from src.hrl.hrl_trainer import HRLTrainer
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper

TRAIN_EPISODES = 1000
TEST_EPISODES = 20
TRAIN_SEED = 42
EVAL_SEED = 100
EPSILON_START = 1.0
EPSILON_END = 0.05
MAX_OPTION_DURATION = 20
MODEL_DIR = Path("models")
RESULTS_DIR = Path("results")


def build_env() -> ThermalGPUEnv:
    return ThermalGPUEnv(EnvConfig())


def build_trainer(episodes: int) -> HRLTrainer:
    env = build_env()
    max_steps = env.cfg.max_steps
    # Manager epsilon decays once per episode -> span the full run.
    manager_decay = EPSILON_END ** (1.0 / episodes)
    # Executor epsilon decays once per primitive-step update -> ~max_steps/ep.
    executor_decay = EPSILON_END ** (1.0 / (episodes * max_steps))
    manager = HighLevelManager(
        gamma=0.99, option_horizon=MAX_OPTION_DURATION, seed=TRAIN_SEED,
        epsilon=EPSILON_START, epsilon_min=EPSILON_END, epsilon_decay=manager_decay,
    )
    executor = LowLevelExecutor(
        gamma=0.99, seed=TRAIN_SEED,
        epsilon=EPSILON_START, epsilon_min=EPSILON_END, epsilon_decay=executor_decay,
    )
    return HRLTrainer(
        env=env, manager=manager, executor=executor,
        gamma=0.99, max_option_duration=MAX_OPTION_DURATION, seed=TRAIN_SEED,
    )


def evaluate_checkpoints(env: ThermalGPUEnv, episodes: int, seed: int) -> dict:
    """Greedy eval mirroring evaluate_hrl, with per-episode SLA accounting."""
    manager = HighLevelManager(gamma=0.99, option_horizon=MAX_OPTION_DURATION, seed=seed)
    executor = LowLevelExecutor(gamma=0.99, seed=seed)
    manager.load(MODEL_DIR / "hrl_manager.npy")
    executor.load(MODEL_DIR / "hrl_executor.npy")

    wrapper = SemiMDPWrapper(env, gamma=0.99)
    rows = []
    mode_counts = {m.name: 0 for m in OperatingMode}

    for ep in range(episodes):
        _, info = wrapper.reset(seed=seed + ep)
        macro_state = manager.discretize_macro_state(info)
        done = False
        ep_throttles = 0
        while not done:
            option = manager.select_option(macro_state, explore=False)
            mode_counts[OperatingMode(option).name] += 1
            _, _, _, terminated, truncated, next_info = wrapper.step_option(
                option=option, executor=executor,
                max_duration=MAX_OPTION_DURATION, explore=False,
            )
            done = terminated or truncated
            ep_throttles += int(next_info.get("option_throttled_racks", 0))
            macro_state = manager.discretize_macro_state(next_info)
            info = next_info

        jobs_completed = int(info.get("jobs_completed", 0))
        jobs_dropped = int(info.get("jobs_dropped", 0))
        total_jobs = jobs_completed + jobs_dropped
        sla_success = (jobs_completed / total_jobs) if total_jobs > 0 else 1.0
        rows.append({
            "episode": ep,
            "seed": seed + ep,
            "reward": float(info.get("hrl_total_reward", 0.0)),
            "jobs_completed": jobs_completed,
            "jobs_dropped": jobs_dropped,
            "sla_success_rate": float(sla_success),
            "throttling_count": ep_throttles,
            "total_violations": int(info.get("total_violations", 0)),
        })

    total_options = max(1, sum(mode_counts.values()))
    return {
        "episodes": episodes,
        "seed": seed,
        "max_option_duration": MAX_OPTION_DURATION,
        "avg_reward": float(np.mean([r["reward"] for r in rows])),
        "avg_jobs_completed": float(np.mean([r["jobs_completed"] for r in rows])),
        "sla_success_rate": float(np.mean([r["sla_success_rate"] for r in rows])) * 100.0,
        "throttling_count": int(sum(r["throttling_count"] for r in rows)),
        "total_violations": int(sum(r["total_violations"] for r in rows)),
        "mode_usage_distribution": {k: v / total_options for k, v in mode_counts.items()},
        "per_episode": rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[train] {TRAIN_EPISODES} episodes, seed={TRAIN_SEED}, "
          f"epsilon {EPSILON_START}->{EPSILON_END}, max_option_duration={MAX_OPTION_DURATION}")
    t0 = time.time()
    trainer = build_trainer(TRAIN_EPISODES)
    train_summary = trainer.train(
        episodes=TRAIN_EPISODES, max_option_duration=MAX_OPTION_DURATION,
        seed=TRAIN_SEED, save_dir=MODEL_DIR,
    )
    train_elapsed = time.time() - t0
    print(f"[train] done in {train_elapsed:.1f}s "
          f"(avg_reward={train_summary['avg_reward']:.2f}, "
          f"throttles={train_summary['total_throttling_count']})")

    print(f"[eval] {TEST_EPISODES} greedy episodes, seed={EVAL_SEED}")
    t1 = time.time()
    eval_summary = evaluate_checkpoints(build_env(), TEST_EPISODES, EVAL_SEED)
    eval_elapsed = time.time() - t1
    print(f"[eval] done in {eval_elapsed:.1f}s "
          f"(avg_reward={eval_summary['avg_reward']:.2f}, "
          f"sla={eval_summary['sla_success_rate']:.1f}%)")

    payload = {
        "config": {
            "env": "ThermalGPUEnv(EnvConfig()) official defaults",
            "train_episodes": TRAIN_EPISODES,
            "test_episodes": TEST_EPISODES,
            "train_seed": TRAIN_SEED,
            "eval_seed": EVAL_SEED,
            "epsilon_start": EPSILON_START,
            "epsilon_end": EPSILON_END,
            "max_option_duration": MAX_OPTION_DURATION,
            "gamma": 0.99,
        },
        "training": {
            "elapsed_seconds": train_elapsed,
            "avg_reward": train_summary["avg_reward"],
            "avg_jobs_completed": train_summary["avg_jobs_completed"],
            "total_throttling_count": train_summary["total_throttling_count"],
            "mode_usage_distribution": train_summary["mode_usage_distribution"],
            "final_manager_epsilon": float(trainer.manager.epsilon),
            "final_executor_epsilon": float(trainer.executor.epsilon),
        },
        "evaluation": {k: v for k, v in eval_summary.items() if k != "per_episode"},
        "per_episode": eval_summary["per_episode"],
        "checkpoints": {
            "manager": str(MODEL_DIR / "hrl_manager.npy"),
            "executor": str(MODEL_DIR / "hrl_executor.npy"),
        },
    }
    out = RESULTS_DIR / "hrl_eval.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"[done] wrote {out}")


if __name__ == "__main__":
    main()
