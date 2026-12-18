"""Non-learning baseline policies + evaluation helper (Task 1.8).

Every policy is a callable ``policy(env) -> action`` with a ``reset(seed)``
method, so Feature 2 can benchmark RL agents against the same interface.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .env.thermal_env import ThermalGPUEnv


def _cooling_part(env: ThermalGPUEnv, idx: int | list[int]) -> list[int]:
    n = len(env.cooling_idx)
    return list(idx) if isinstance(idx, list) else [int(idx)] * n


class RandomPolicy:
    name = "random"

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def __call__(self, env: ThermalGPUEnv) -> np.ndarray:
        return self.rng.integers(env.action_space.nvec)


class _FixedOrReactiveCooling:
    """Cooling index either fixed, or 'reactive': pick by current max temp."""

    def __init__(self, cooling: int | str = "reactive",
                 thresholds: tuple[float, ...] = (50.0, 65.0, 75.0)) -> None:
        self.cooling = cooling
        self.thresholds = thresholds

    def cooling_for(self, env: ThermalGPUEnv) -> list[int]:
        n_levels = len(env.cfg.cooling_levels)
        if self.cooling != "reactive":
            return _cooling_part(env, int(self.cooling) % n_levels)  # -1 = highest

        def pick(temps):
            lvl = int(np.searchsorted(self.thresholds, max(temps), side="right"))
            return min(lvl, n_levels - 1)

        if env.cfg.per_rack_cooling:
            return [pick([g.temp for g in r.gpus]) for r in env.dc.racks]
        return [pick(env.dc.temperatures())]


class RoundRobinPolicy(_FixedOrReactiveCooling):
    """Cycle through targets, skipping full ones."""

    name = "round_robin"

    def __init__(self, cooling: int | str = "reactive", **kw) -> None:
        super().__init__(cooling, **kw)
        self._next = 0

    def reset(self, seed: Optional[int] = None) -> None:
        self._next = 0

    def _has_room(self, env: ThermalGPUEnv, target: int) -> bool:
        if env.cfg.placement == "rack":
            return any(g.available for g in env.dc.racks[target].gpus)
        return env.dc.gpu(target).available

    def __call__(self, env: ThermalGPUEnv) -> list[int]:
        target = env.defer_action
        if env.queue:
            for k in range(env.n_targets):
                cand = (self._next + k) % env.n_targets
                if self._has_room(env, cand):
                    target = cand
                    self._next = (cand + 1) % env.n_targets
                    break
        return [target] + self.cooling_for(env)


class CoolestFirstPolicy(_FixedOrReactiveCooling):
    """Place on the coolest free GPU (or the rack containing it)."""

    name = "coolest_first"

    def reset(self, seed: Optional[int] = None) -> None:
        pass

    def __call__(self, env: ThermalGPUEnv) -> list[int]:
        target = env.defer_action
        free = [g for g in env.dc.gpus if g.available]
        if env.queue and free:
            g = min(free, key=lambda g: (g.temp, g.gpu_id))
            target = g.gpu_id // env.cfg.gpus_per_rack if env.cfg.placement == "rack" else g.gpu_id
        return [target] + self.cooling_for(env)


def run_episode(env: ThermalGPUEnv, policy, seed: Optional[int] = None) -> dict:
    policy.reset(seed)
    env.reset(seed=seed)
    total, terms = 0.0, {}
    info: dict = {}
    while True:
        _, r, term, trunc, info = env.step(policy(env))
        total += r
        for k, v in info["reward_terms"].items():
            terms[k] = terms.get(k, 0.0) + v
        if term or trunc:
            break
    return {
        "return": total,
        "steps": info["t"],
        "jobs_completed": info["jobs_completed"],
        "jobs_dropped": info["jobs_dropped"],
        "violations": info["total_violations"],
        "throttle_gpu_steps": -terms.get("throttle", 0.0) / max(env.cfg.reward.throttle, 1e-12),
        "energy_kwh": info["total_energy_kwh"],
        "pue": info["pue"],
        "mean_wait": info["mean_wait"],
        "final_queue": info["queue_len"],
        "reward_terms": terms,
    }


def evaluate(env: ThermalGPUEnv, policy, seeds=(0, 1, 2)) -> dict:
    """Mean of run_episode metrics over seeds (reward_terms averaged too)."""
    runs = [run_episode(env, policy, s) for s in seeds]
    out = {k: float(np.mean([r[k] for r in runs])) for k in runs[0] if k != "reward_terms"}
    out["reward_terms"] = {k: float(np.mean([r["reward_terms"][k] for r in runs]))
                           for k in runs[0]["reward_terms"]}
    return out


BASELINES = {
    "random": lambda: RandomPolicy(),
    "round_robin": lambda: RoundRobinPolicy(),
    "coolest_first": lambda: CoolestFirstPolicy(),
    "coolest_first_max_cooling": lambda: CoolestFirstPolicy(cooling=-1),
}
