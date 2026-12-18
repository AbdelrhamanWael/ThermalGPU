"""Cooperative MARL training loop, scheduler sub-agent, and joint wrapper (F3).

Provides:
- ``SchedulerMARLAgent``: sparse tabular Q-Learning sub-agent with strict
  action masking via ``info["action_mask"]`` or ``target_mask(self.env)``.
- ``JointMARLAgent``: wraps a trained ``(scheduler, cooling)`` pair as a single
  ``AgentContract``-compliant agent for raw ``ThermalGPUEnv`` rollouts and GUI
  integration (Feature F6).
- ``MARLTrainerConfig`` / ``MARLTrainer``: trains both agents simultaneously
  inside ``ThermalParallelEnv`` and saves checkpoints to ``models/``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from ..agents.masking import target_mask
from ..agents.tabular.q_learning import QLearningAgent
from ..config import make_env
from ..env.thermal_env import EnvConfig, ThermalGPUEnv
from ..eval.benchmark_runner import EVAL_SEED_BASE, SLA_TARGET, TRAIN_SEED_BASE
from ..interfaces.agent_contract import BaseAgent, PathLike
from .cooling_agent import CoolingAgent, CoolingStateDiscretizer, zone_cooling_indices
from .pettingzoo_env import SchedulerStateDiscretizer, ThermalParallelEnv


class SchedulerMARLAgent(QLearningAgent):
    """Sparse tabular Q-Learning sub-agent for masked job placement."""

    name = "marl_scheduler"
    agent_type = "marl"

    def __init__(
        self,
        n_states: int = 3072,
        n_actions: int = 5,
        *,
        alpha: float = 0.2,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        initial_value: float = 0.0,
        queue_potential: float = 0.0,
        n_step: int = 1,
        seed: int = 0,
        sparse: bool = True,
        auto_decay: bool = True,
        env=None,
    ) -> None:
        super().__init__(
            n_states=int(n_states),
            n_actions=int(n_actions),
            action_nvec=(int(n_actions),),
            state_sizes=None,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            initial_value=initial_value,
            queue_potential=queue_potential,
            n_step=n_step,
            seed=seed,
            sparse=sparse,
            auto_decay=auto_decay,
            env=env,
        )

    def action_mask(self, obs=None, info: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        if info is not None and info.get("action_mask") is not None:
            return np.asarray(info["action_mask"], dtype=bool)
        if self.env is not None:
            return target_mask(self.env)
        return np.ones(self.n_actions, dtype=bool)

    def select_action(
        self,
        obs: Any,
        info: Optional[Mapping[str, Any]] = None,
        explore: bool = True,
    ) -> int:
        action = super().select_action(obs, info=info, explore=explore)
        return int(action[0])


def _mask_from_info(info: Optional[Mapping[str, Any]], n_targets: int) -> np.ndarray:
    mask = np.zeros(n_targets + 1, dtype=bool)
    mask[n_targets] = True
    data = info or {}
    if int(data.get("queue_length", data.get("queue_len", 0))) == 0:
        mask[:] = True
        return mask
    racks = data.get("racks") or []
    if racks:
        for i, rack in enumerate(racks[:n_targets]):
            mask[i] = int(rack.get("free_gpus", 0)) > 0
        return mask
    mask[:] = True
    return mask


class JointMARLAgent(BaseAgent):
    """Wraps a ``(scheduler, cooling)`` pair for raw ``ThermalGPUEnv``."""

    name = "marl_cooperative"
    agent_type = "marl"

    def __init__(
        self,
        scheduler: SchedulerMARLAgent,
        cooling: CoolingAgent,
        *,
        n_racks: int = 4,
        n_levels: int = 4,
        per_rack_cooling: bool = True,
        env: Optional[ThermalGPUEnv] = None,
    ) -> None:
        self.scheduler = scheduler
        self.cooling = cooling
        self.n_racks = int(env.cfg.n_racks) if env is not None else int(n_racks)
        self.n_levels = len(env.cfg.cooling_levels) if env is not None else int(n_levels)
        self.per_rack_cooling = (
            bool(env.cfg.per_rack_cooling) if env is not None else bool(per_rack_cooling)
        )
        self.env = env
        self.scheduler_discretizer = SchedulerStateDiscretizer(self.n_racks)
        self.cooling_discretizer = CoolingStateDiscretizer(self.n_racks)
        self._last_sched_info: Optional[dict[str, Any]] = None
        self._last_cool_info: Optional[dict[str, Any]] = None

    def bind_env(self, env: ThermalGPUEnv) -> "JointMARLAgent":
        self.env = env
        self.n_racks = int(env.cfg.n_racks)
        self.n_levels = len(env.cfg.cooling_levels)
        self.per_rack_cooling = bool(env.cfg.per_rack_cooling)
        self.scheduler_discretizer = SchedulerStateDiscretizer(self.n_racks)
        self.cooling_discretizer = CoolingStateDiscretizer(self.n_racks)
        return self

    def _sub_infos(
        self, info: Optional[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        sched_info = dict(info or {})
        cool_info = dict(info or {})
        sched_info["discrete_state"] = self.scheduler_discretizer.encode(info)
        cool_info["discrete_state"] = self.cooling_discretizer.encode(info)
        if self.env is not None:
            sched_info["action_mask"] = target_mask(self.env)
        elif "action_mask" not in sched_info:
            sched_info["action_mask"] = _mask_from_info(info, self.scheduler.n_actions - 1)
        return sched_info, cool_info

    def select_action(
        self,
        obs: np.ndarray,
        info: Optional[Mapping[str, Any]] = None,
        explore: bool = True,
    ) -> np.ndarray:
        sched_info, cool_info = self._sub_infos(info)
        self._last_sched_info = sched_info
        self._last_cool_info = cool_info
        sched_action = self.scheduler.select_action(obs, info=sched_info, explore=explore)
        cool_mode = self.cooling.select_action(obs, info=cool_info, explore=explore)
        cool_indices = zone_cooling_indices(
            cool_mode,
            self.n_racks,
            self.n_levels,
            per_rack_cooling=self.per_rack_cooling,
        )
        return np.array([int(sched_action)] + cool_indices, dtype=np.int64)

    def update(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        next_obs: np.ndarray,
        terminated: bool,
        truncated: bool,
        info: Optional[Mapping[str, Any]] = None,
    ) -> dict:
        sched_info, cool_info = self._sub_infos(info)
        arr = np.asarray(action, dtype=np.int64).reshape(-1)
        sched_action = int(arr[0])
        m_s = self.scheduler.update(
            obs, sched_action, reward, next_obs, terminated, truncated, info=sched_info
        )
        m_c = self.cooling.update(
            obs, None, reward, next_obs, terminated, truncated, info=cool_info
        )
        return {"scheduler": m_s, "cooling": m_c}

    def save(self, path: PathLike) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        sched_path = p.with_name(f"{p.stem}_scheduler{p.suffix or '.pkl'}")
        cool_path = p.with_name(f"{p.stem}_cooling{p.suffix or '.pkl'}")
        self.scheduler.save(sched_path)
        self.cooling.save(cool_path)

    def load(self, path: PathLike) -> None:
        p = Path(path)
        sched_path = p.with_name(f"{p.stem}_scheduler{p.suffix or '.pkl'}")
        cool_path = p.with_name(f"{p.stem}_cooling{p.suffix or '.pkl'}")
        self.scheduler.load(sched_path)
        self.cooling.load(cool_path)

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "scheduler": self.scheduler.get_metadata(),
            "cooling": self.cooling.get_metadata(),
            "n_racks": self.n_racks,
            "n_levels": self.n_levels,
            "per_rack_cooling": self.per_rack_cooling,
        }


@dataclass
class MARLTrainerConfig:
    """Configuration for cooperative PettingZoo MARL training."""

    episodes: int = 200
    seed: int = 0
    team_reward_weight: float = 0.7
    alpha: float = 0.2
    gamma: float = 0.9
    epsilon: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    queue_potential: float = 0.0
    n_step: int = 1
    save_dir: str = "models"
    prefix: str = "f3_marl"
    emergency_temp_override: Optional[float] = None


class MARLTrainer:
    """Simultaneous trainer for ``SchedulerMARLAgent`` and ``CoolingAgent``."""

    def __init__(
        self,
        env: Optional[ThermalParallelEnv] = None,
        config: Optional[MARLTrainerConfig] = None,
        *,
        env_config: Optional[EnvConfig] = None,
    ) -> None:
        self.cfg = config or MARLTrainerConfig()
        if env is not None:
            self.parallel_env = env
        else:
            self.parallel_env = ThermalParallelEnv(
                config=env_config,
                team_reward_weight=self.cfg.team_reward_weight,
            )

        n_sched_actions = int(self.parallel_env.action_space("scheduler").n)
        self.scheduler = SchedulerMARLAgent(
            n_states=self.parallel_env.scheduler_discretizer.n_states,
            n_actions=n_sched_actions,
            alpha=self.cfg.alpha,
            gamma=self.cfg.gamma,
            epsilon=self.cfg.epsilon,
            epsilon_min=self.cfg.epsilon_min,
            epsilon_decay=self.cfg.epsilon_decay,
            queue_potential=self.cfg.queue_potential,
            n_step=self.cfg.n_step,
            seed=self.cfg.seed,
            sparse=True,
        )
        self.cooling = CoolingAgent(
            n_states=self.parallel_env.cooling_discretizer.n_states,
            emergency_temp_override=self.cfg.emergency_temp_override,
            alpha=self.cfg.alpha,
            gamma=self.cfg.gamma,
            epsilon=self.cfg.epsilon,
            epsilon_min=self.cfg.epsilon_min,
            epsilon_decay=self.cfg.epsilon_decay,
            queue_potential=0.0,
            n_step=self.cfg.n_step,
            seed=self.cfg.seed + 17,
            sparse=True,
        )

    def as_joint_agent(self) -> JointMARLAgent:
        return JointMARLAgent(
            self.scheduler,
            self.cooling,
            env=self.parallel_env.env,
        )

    def checkpoint_paths(self, seed: Optional[int] = None) -> tuple[Path, Path]:
        s = self.cfg.seed if seed is None else int(seed)
        save_dir = Path(self.cfg.save_dir)
        return (
            save_dir / f"{self.cfg.prefix}_scheduler_seed{s}.pkl",
            save_dir / f"{self.cfg.prefix}_cooling_seed{s}.pkl",
        )

    def train(
        self,
        episodes: Optional[int] = None,
        seed: Optional[int] = None,
        save_checkpoints: bool = True,
    ) -> dict[str, Any]:
        n_ep = int(self.cfg.episodes if episodes is None else episodes)
        base_seed = int(self.cfg.seed if seed is None else seed)
        team_returns: list[float] = []
        scheduler_returns: list[float] = []
        cooling_returns: list[float] = []

        for ep in range(n_ep):
            obs, infos = self.parallel_env.reset(seed=TRAIN_SEED_BASE + base_seed * 1000 + ep)
            ep_sched = 0.0
            ep_cool = 0.0
            ep_team = 0.0

            while self.parallel_env.agents:
                a_sched = self.scheduler.select_action(
                    obs["scheduler"], info=infos["scheduler"], explore=True
                )
                a_cool = self.cooling.select_action(
                    obs["cooling"], info=infos["cooling"], explore=True
                )
                next_obs, rewards, terms, truncs, next_infos = self.parallel_env.step(
                    {"scheduler": a_sched, "cooling": a_cool}
                )
                self.scheduler.update(
                    obs["scheduler"],
                    a_sched,
                    rewards["scheduler"],
                    next_obs["scheduler"],
                    terms["scheduler"],
                    truncs["scheduler"],
                    info=next_infos["scheduler"],
                )
                self.cooling.update(
                    obs["cooling"],
                    a_cool,
                    rewards["cooling"],
                    next_obs["cooling"],
                    terms["cooling"],
                    truncs["cooling"],
                    info=next_infos["cooling"],
                )
                ep_sched += float(rewards["scheduler"])
                ep_cool += float(rewards["cooling"])
                ep_team += float(sum((next_infos["scheduler"].get("reward_terms") or {}).values()))
                obs, infos = next_obs, next_infos

            scheduler_returns.append(ep_sched)
            cooling_returns.append(ep_cool)
            team_returns.append(ep_team)
            self.scheduler.train_returns.append(ep_team)
            self.cooling.train_returns.append(ep_team)

        paths: Optional[tuple[str, str]] = None
        if save_checkpoints:
            sched_path, cool_path = self.checkpoint_paths(base_seed)
            self.scheduler.save(sched_path)
            self.cooling.save(cool_path)
            paths = (str(sched_path), str(cool_path))

        return {
            "episodes": n_ep,
            "seed": base_seed,
            "team_returns": team_returns,
            "scheduler_returns": scheduler_returns,
            "cooling_returns": cooling_returns,
            "checkpoints": paths,
        }

    def evaluate(self, episodes: int = 5, seed: int = EVAL_SEED_BASE) -> dict[str, Any]:
        returns: list[float] = []
        energy_list: list[float] = []
        pue_list: list[float] = []
        peak_temps: list[float] = []
        violations_list: list[int] = []
        sla_list: list[float] = []

        for ep in range(int(episodes)):
            obs, infos = self.parallel_env.reset(seed=int(seed) + ep)
            ep_team = 0.0
            peak_temp = 0.0
            last_info = infos["scheduler"]

            while self.parallel_env.agents:
                a_sched = self.scheduler.select_action(
                    obs["scheduler"], info=infos["scheduler"], explore=False
                )
                a_cool = self.cooling.select_action(
                    obs["cooling"], info=infos["cooling"], explore=False
                )
                next_obs, _, _, _, next_infos = self.parallel_env.step(
                    {"scheduler": a_sched, "cooling": a_cool}
                )
                last_info = next_infos["scheduler"]
                ep_team += float(sum((last_info.get("reward_terms") or {}).values()))
                temps = last_info.get("rack_temps")
                if temps is not None and len(temps) > 0:
                    peak_temp = max(peak_temp, float(np.max(temps)))
                obs, infos = next_obs, next_infos

            completed = int(last_info.get("jobs_completed", 0))
            dropped = int(last_info.get("jobs_dropped", 0))
            finished = completed + dropped
            returns.append(ep_team)
            energy_list.append(float(last_info.get("total_energy_kwh", 0.0)))
            pue_list.append(float(last_info.get("pue", 0.0)))
            peak_temps.append(peak_temp)
            violations_list.append(int(last_info.get("total_violations", 0)))
            sla_list.append(float(completed / finished) if finished else 1.0)

        mean_sla = float(np.mean(sla_list)) if sla_list else 1.0
        return {
            "episodes": int(episodes),
            "return_mean": float(np.mean(returns)) if returns else 0.0,
            "return_std": float(np.std(returns)) if returns else 0.0,
            "energy_kwh_mean": float(np.mean(energy_list)) if energy_list else 0.0,
            "pue_mean": float(np.mean(pue_list)) if pue_list else 0.0,
            "peak_rack_temp_mean": float(np.mean(peak_temps)) if peak_temps else 0.0,
            "violations_mean": float(np.mean(violations_list)) if violations_list else 0.0,
            "sla_job_completion_mean": mean_sla,
            "sla_ok": bool(mean_sla >= SLA_TARGET),
        }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train cooperative F3 MARL agents.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-dir", default="models")
    parser.add_argument("--prefix", default="f3_marl")
    parser.add_argument("--team-weight", type=float, default=0.7)
    args = parser.parse_args(argv)

    raw_env, _ = make_env(args.config)
    raw_env.unwrapped.cfg.per_rack_cooling = True
    env = ThermalGPUEnv(raw_env.unwrapped.cfg)
    parallel_env = ThermalParallelEnv(env=env, team_reward_weight=args.team_weight)

    cfg = MARLTrainerConfig(
        episodes=args.episodes,
        seed=args.seed,
        team_reward_weight=args.team_weight,
        save_dir=args.save_dir,
        prefix=args.prefix,
    )
    trainer = MARLTrainer(env=parallel_env, config=cfg)
    train_res = trainer.train(episodes=args.episodes, seed=args.seed, save_checkpoints=True)
    eval_res = trainer.evaluate(episodes=3, seed=EVAL_SEED_BASE + args.seed)
    print(
        f"[marl_trainer] trained {train_res['episodes']} episodes (seed={args.seed}) | "
        f"eval return={eval_res['return_mean']:.2f} | "
        f"peak_temp={eval_res['peak_rack_temp_mean']:.1f} C | "
        f"pue={eval_res['pue_mean']:.3f} | "
        f"checkpoints={train_res['checkpoints']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "JointMARLAgent",
    "MARLTrainer",
    "MARLTrainerConfig",
    "SchedulerMARLAgent",
    "main",
]
