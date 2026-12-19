"""Train F2 tabular agents on the default env and save ``models/`` checkpoints.

    python scripts/train_f2_checkpoints.py --agent q_learning --episodes 800
    python scripts/train_f2_checkpoints.py --agent all --episodes 800

Checkpoints: ``models/f2_<agent>.pkl`` (sparse Q table, loads without retraining).
The GUI registry auto-loads these files when present.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.agents.baselines import CoolestRack, GreedyBestFit
from src.agents.ensemble import MajorityVotingEnsemble, QAverageEnsemble
from src.agents.tabular import ExpectedSarsaAgent, QLearningAgent, SarsaAgent
from src.config import make_env
from src.eval.benchmark_runner import HYPERPARAMS, evaluate, rollout, train

AGENTS = {
    "q_learning": QLearningAgent,
    "sarsa": SarsaAgent,
    "expected_sarsa": ExpectedSarsaAgent,
}
MODELS = Path("models")
CONFIG = "configs/default.yaml"


def train_one(name: str, episodes: int, seed: int) -> Path:
    env, _ = make_env(CONFIG)
    agent = AGENTS[name].from_env(env, seed=seed, **HYPERPARAMS)
    curve = train(env, agent, episodes, seed=1000 + seed * 1000)
    path = MODELS / f"f2_{name}.pkl"
    agent.save(path)
    tail = float(np.mean(curve[-20:])) if curve else float("nan")
    print(f"[{name}] trained {episodes} eps | last20 return={tail:.2f} "
          f"| updates={agent.updates} | saved -> {path}")
    env.close()
    return path


def build_and_save_ensembles() -> None:
    """Load the three trained checkpoints into fresh agents, wrap them in the
    two ensembles and save JSON manifests + member checkpoints."""
    env, _ = make_env(CONFIG)
    members = []
    for name in AGENTS:
        agent = AGENTS[name].from_env(env, seed=0, **HYPERPARAMS)
        agent.load(MODELS / f"f2_{name}.pkl")
        members.append(agent)
    for cls, key in ((QAverageEnsemble, "q_averaging"),
                     (MajorityVotingEnsemble, "majority_voting")):
        ens = cls(members, env=env)
        ens.save(MODELS / f"f2_ensemble_{key}.json")
        print(f"[ensemble] saved -> models/f2_ensemble_{key}.json (+ members)")
    env.close()


def evaluate_all() -> None:
    env, _ = make_env(CONFIG)
    eval_seeds = (10000, 10001, 10002)
    rows = []

    def add(label, agent):
        m = evaluate(env, agent, seeds=eval_seeds)
        rows.append((label, m))
        print(f"{label:22s} return={m['return']:9.2f}  SLA={m['sla_job_completion']:.3f}  "
              f"throttle={m['throttle_gpu_steps']:8.1f}  kWh={m['energy_kwh']:7.2f}  "
              f"PUE={m['pue']:.3f}  steps={m['steps']:.0f}")

    rng = np.random.default_rng(0)

    class _Random:
        @staticmethod
        def select_action(obs, info=None, explore=True):
            return env.flat_to_action(int(rng.integers(env.n_flat_actions)))

    add("random", _Random())
    for name, cls in AGENTS.items():
        agent = cls.from_env(env, seed=0, **HYPERPARAMS)
        agent.load(MODELS / f"f2_{name}.pkl")
        add(name, agent)
    for cls, key in ((QAverageEnsemble, "q_averaging"),
                     (MajorityVotingEnsemble, "majority_voting")):
        ens = cls.__new__(cls)
        ens.load(MODELS / f"f2_ensemble_{key}.json")
        ens.env = env
        for m in ens.agents:
            m.env = env
        add(f"ensemble_{key}", ens)
    add("greedy_best_fit", GreedyBestFit.from_env(env))
    add("coolest_rack", CoolestRack.from_env(env))
    env.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--agent", default="all",
                   choices=[*AGENTS, "all", "ensembles", "eval"])
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    MODELS.mkdir(exist_ok=True)
    if args.agent in AGENTS:
        train_one(args.agent, args.episodes, args.seed)
    elif args.agent == "all":
        for i, name in enumerate(AGENTS):
            train_one(name, args.episodes, args.seed + i)
    if args.agent in ("all", "ensembles"):
        build_and_save_ensembles()
    if args.agent in ("all", "eval"):
        evaluate_all()


if __name__ == "__main__":
    main()
