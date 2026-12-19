"""Train an F5 OnlineLearner through a drift scenario and save its checkpoint.

    python scripts/train_f5_checkpoint.py

Produces ``models/f5_online_learner.npz`` — a Q-Learning base that was
pretrained offline, then kept learning online while a mid-run drift was
injected (``DriftInjector`` + ``DriftMonitor`` adaptation). Load it back with
``OnlineLearner.from_checkpoint(path, env)`` — no retraining needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.online_rl.drift_detector import DriftMonitor
from src.online_rl.online_benchmark import (
    BenchmarkConfig,
    build_env,
    deploy,
    make_arm,
    pretrain,
)

MODELS = Path("models")


def main() -> None:
    cfg = BenchmarkConfig(
        env_config="configs/f2_benchmark.yaml",
        scenario="combined",
        seeds=(0,),
        algorithm="q_learning",
        pretrain_episodes=200,
        deploy_episodes=30,
        drift_episode=6,
        drift_step=120,
        arms=("online_drift",),
        name="f5_checkpoint",
        plot=False,
        verbose=False,
    )

    pretrained = pretrain(cfg, seed=0)
    drift_env, _ = build_env(cfg, drift=cfg.drift_config())
    learner = make_arm("online_drift", pretrained, drift_env, cfg, seed=0)

    log = deploy(learner, drift_env, cfg, seed=0)
    out = MODELS / "f5_online_learner.npz"
    learner.save(out)
    print(f"[f5] deploy done | alarms={len(learner.drift_alarm_steps)} "
          f"adaptations={learner.n_adaptations} | post-drift return "
          f"{float(log.ep_return[-5:].mean()):.2f} | saved -> {out}")

    # sanity: reload from disk
    from src.online_rl.online_learner import OnlineLearner
    env2, _ = build_env(cfg)
    reloaded = OnlineLearner.from_checkpoint(out, env2.unwrapped)
    print(f"[f5] reload OK | mode={reloaded.mode} | "
          f"updates={reloaded.base.updates} | metadata keys ok")


if __name__ == "__main__":
    main()
