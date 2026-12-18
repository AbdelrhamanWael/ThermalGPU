"""PettingZoo ParallelEnv wrapper for cooperative ThermalGPU MARL (Feature F3).

Two cooperative agents share the underlying ``ThermalGPUEnv``:
- ``"scheduler"``: places the head-of-queue job on a rack/GPU (or defers).
- ``"cooling"``: selects one of 5 discrete zone-level ``CoolingMode`` actions.

Each ``step()`` applies cooling, then places the job, then advances the
physics model once so both agents act on the same simultaneous decision epoch.
"""

from __future__ import annotations

import functools
import math
from typing import Any, Mapping, Optional

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from ..agents.masking import target_mask
from ..env.thermal_env import EnvConfig, ThermalGPUEnv
from ..interfaces.env_contract import REQUIRED_INFO_KEYS
from .cooling_agent import (
    CoolingMode,
    CoolingStateDiscretizer,
    extract_fault_bin,
    extract_tariff_bin,
    zone_cooling_indices,
)

SCHEDULER_TEMP_EDGES: tuple[float, ...] = (65.0, 80.0)
SCHEDULER_QUEUE_EDGES: tuple[int, ...] = (1, 4)


class SchedulerStateDiscretizer:
    """Compact state encoder for the cooperative job-scheduler agent.

    State tuple: ``(rack_status_0, ..., rack_status_{R-1}, queue_bin, tariff_bin, fault_bin)``
    Per-rack status:
        - ``0``: free capacity available, peak temp < 65 C
        - ``1``: free capacity available, 65 C <= peak temp < 80 C
        - ``2``: free capacity available, peak temp >= 80 C
        - ``3``: rack full (``free_gpus == 0``)
    Queue bin:
        - ``0``: 0 queued jobs
        - ``1``: 1..3 queued jobs
        - ``2``: >= 4 queued jobs

    Dimension sizes: ``(4,) * n_racks + (3, 2, 2)`` (3,072 states on 4 racks).
    """

    def __init__(
        self,
        n_racks: int = 4,
        temp_edges: tuple[float, ...] = SCHEDULER_TEMP_EDGES,
        queue_edges: tuple[int, ...] = SCHEDULER_QUEUE_EDGES,
    ) -> None:
        if int(n_racks) < 1:
            raise ValueError(f"n_racks must be >= 1, got {n_racks}")
        self.n_racks = int(n_racks)
        self.temp_edges = tuple(float(e) for e in temp_edges)
        self.queue_edges = tuple(int(e) for e in queue_edges)
        self.sizes: tuple[int, ...] = (
            (len(self.temp_edges) + 2,) * self.n_racks
            + (len(self.queue_edges) + 1, 2, 2)
        )
        self._n_states = int(np.prod(self.sizes))

    @property
    def n_states(self) -> int:
        return self._n_states

    def _rack_status(self, max_temp: float, free_gpus: int) -> int:
        if int(free_gpus) <= 0:
            return len(self.temp_edges) + 1
        return int(np.searchsorted(self.temp_edges, float(max_temp), side="right"))

    def _queue_bin(self, queue_len: int) -> int:
        return int(np.searchsorted(self.queue_edges, int(queue_len), side="right"))

    def components(self, info: Optional[Mapping[str, Any]]) -> tuple[int, ...]:
        """Extract discrete state tuple from an environment ``info`` dictionary."""
        data = info or {}
        racks = data.get("racks") or []
        statuses: list[int] = []

        if racks:
            for rack in racks[: self.n_racks]:
                temps = rack.get("temps") or [0.0]
                statuses.append(self._rack_status(max(temps), int(rack.get("free_gpus", 0))))
        else:
            rack_temps = data.get("rack_temps")
            rack_utils = data.get("rack_utils")
            for i in range(self.n_racks):
                temp = float(rack_temps[i]) if rack_temps is not None and i < len(rack_temps) else 0.0
                util = float(rack_utils[i]) if rack_utils is not None and i < len(rack_utils) else 0.0
                free_gpus = 0 if util >= 1.0 - 1e-9 else 1
                statuses.append(self._rack_status(temp, free_gpus))

        while len(statuses) < self.n_racks:
            statuses.append(0)

        queue_len = int(data.get("queue_length", data.get("queue_len", 0)))
        queue_bin = self._queue_bin(queue_len)
        tariff_bin = extract_tariff_bin(data)
        fault_bin = extract_fault_bin(data)
        return tuple(statuses) + (queue_bin, tariff_bin, fault_bin)

    def encode(self, info: Optional[Mapping[str, Any]]) -> int:
        """Encode an ``info`` dictionary into a flat integer state index."""
        parts = self.components(info)
        return int(np.ravel_multi_index(parts, self.sizes))

    def decode(self, index: int) -> tuple[int, ...]:
        """Decode a flat integer state index back into its component tuple."""
        idx = int(index)
        if not 0 <= idx < self._n_states:
            raise ValueError(f"state index {idx} out of range [0, {self._n_states})")
        return tuple(int(x) for x in np.unravel_index(idx, self.sizes))


class ThermalParallelEnv(ParallelEnv):
    """PettingZoo ``ParallelEnv`` wrapping ``ThermalGPUEnv`` for two agents."""

    metadata = {"render_modes": ["human", "rgb_array"], "name": "thermal_gpu_marl_v0"}

    def __init__(
        self,
        config: Optional[EnvConfig] = None,
        *,
        env: Optional[ThermalGPUEnv] = None,
        team_reward_weight: float = 0.7,
        render_mode: Optional[str] = None,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(team_reward_weight) <= 1.0:
            raise ValueError("team_reward_weight must be in [0, 1]")
        self.env: ThermalGPUEnv = env if env is not None else ThermalGPUEnv(config)
        self.n_racks: int = int(self.env.cfg.n_racks)
        self.team_reward_weight: float = float(team_reward_weight)
        self.render_mode = render_mode
        self.possible_agents: list[str] = ["scheduler", "cooling"]
        self.agents: list[str] = []

        self.scheduler_discretizer = SchedulerStateDiscretizer(self.n_racks)
        self.cooling_discretizer = CoolingStateDiscretizer(self.n_racks)
        self._last_info: dict[str, Any] = {}

    @functools.lru_cache(maxsize=None)
    def observation_space(self, agent: str) -> spaces.Space:
        if agent == "scheduler":
            return spaces.Box(0.0, 1.0, (3 * self.n_racks + 5,), dtype=np.float32)
        if agent == "cooling":
            return spaces.Box(0.0, 1.0, (3 * self.n_racks + 4,), dtype=np.float32)
        raise ValueError(f"unknown agent {agent!r}")

    @functools.lru_cache(maxsize=None)
    def action_space(self, agent: str) -> spaces.Space:
        if agent == "scheduler":
            return spaces.Discrete(int(self.env.n_targets) + 1)
        if agent == "cooling":
            return spaces.Discrete(len(CoolingMode))
        raise ValueError(f"unknown agent {agent!r}")

    def _build_observations(self, raw_info: Mapping[str, Any]) -> dict[str, np.ndarray]:
        p = self.env.dc.params
        cfg = self.env.cfg
        denom = max(1e-6, p.t_max - p.ambient_temp)

        rack_temps = np.asarray(raw_info["rack_temps"], dtype=np.float64)
        temps_norm = (rack_temps - p.ambient_temp) / denom
        rack_utils = np.asarray(raw_info["rack_utils"], dtype=np.float64)

        free_frac = np.array(
            [
                sum(g.available for g in r.gpus) / max(1, len(r.gpus))
                for r in self.env.dc.racks
            ],
            dtype=np.float64,
        )
        cooling_levels = np.array(
            [float(r.cooling_level) for r in self.env.dc.racks], dtype=np.float64
        )

        queue_norm = len(self.env.queue) / max(1, cfg.max_queue_obs)
        head_dur_norm = (
            self.env.queue[0].duration / max(1, cfg.max_duration_obs)
            if self.env.queue
            else 0.0
        )
        head_util = float(self.env.queue[0].utilization) if self.env.queue else 0.0
        ambient_norm = float(self.env.dc.ambient_temp) / max(1e-6, cfg.ambient_obs_max)
        tariff_flag = float(extract_tariff_bin(raw_info))
        pue_norm = (float(raw_info.get("pue", 1.0)) - 1.0) / 2.0
        fault_flag = float(extract_fault_bin(raw_info))

        sched_obs = np.concatenate(
            [
                temps_norm,
                rack_utils,
                free_frac,
                np.array([queue_norm, head_dur_norm, head_util, ambient_norm, tariff_flag]),
            ]
        )
        cool_obs = np.concatenate(
            [
                temps_norm,
                rack_utils,
                cooling_levels,
                np.array([ambient_norm, pue_norm, fault_flag, tariff_flag]),
            ]
        )

        sched_obs = np.nan_to_num(sched_obs, nan=0.0, posinf=1.0, neginf=0.0)
        cool_obs = np.nan_to_num(cool_obs, nan=0.0, posinf=1.0, neginf=0.0)
        return {
            "scheduler": np.clip(sched_obs, 0.0, 1.0).astype(np.float32),
            "cooling": np.clip(cool_obs, 0.0, 1.0).astype(np.float32),
        }

    def _build_infos(self, raw_info: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        base: dict[str, Any] = {key: raw_info[key] for key in REQUIRED_INFO_KEYS}
        base["reward_terms"] = dict(raw_info.get("reward_terms") or {})
        base["stats"] = raw_info.get("stats")
        base["conditions"] = dict(raw_info.get("conditions") or {})
        base["racks"] = raw_info.get("racks")
        base["tariff_is_peak"] = bool(raw_info.get("tariff_is_peak", False))
        base["total_energy_kwh"] = float(raw_info.get("total_energy_kwh", 0.0))
        base["total_violations"] = int(raw_info.get("total_violations", 0))
        base["jobs_completed"] = int(raw_info.get("jobs_completed", 0))
        base["jobs_dropped"] = int(raw_info.get("jobs_dropped", 0))
        base["jobs_preempted"] = int(raw_info.get("jobs_preempted", 0))
        base["queue_len"] = int(raw_info.get("queue_len", raw_info.get("queue_length", 0)))
        base["invalid_action"] = bool(raw_info.get("invalid_action", False))

        sched_info = dict(base)
        sched_info["discrete_state"] = self.scheduler_discretizer.encode(raw_info)
        sched_info["action_mask"] = target_mask(self.env).astype(np.int8)

        cool_info = dict(base)
        cool_info["discrete_state"] = self.cooling_discretizer.encode(raw_info)
        return {"scheduler": sched_info, "cooling": cool_info}

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        _, raw_info = self.env.reset(seed=seed, options=options)
        self._last_info = dict(raw_info)
        self.agents = list(self.possible_agents)
        obs = self._build_observations(raw_info)
        infos = self._build_infos(raw_info)
        return obs, infos

    def step(
        self,
        actions: Mapping[str, Any],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        sched_action = int(actions.get("scheduler", self.env.defer_action))
        cool_mode = int(actions.get("cooling", int(CoolingMode.BALANCED_UNIFORM)))
        cooling_indices = zone_cooling_indices(
            cool_mode,
            self.n_racks,
            len(self.env.cfg.cooling_levels),
            per_rack_cooling=self.env.cfg.per_rack_cooling,
        )

        self.env.apply_cooling(cooling_indices)
        valid = self.env.place_job(sched_action)
        _, team_reward, terminated, truncated, raw_info = self.env.advance(invalid=not valid)
        self._last_info = dict(raw_info)

        terms = raw_info.get("reward_terms") or {}
        r_team = float(team_reward)
        r_sched_local = float(
            terms.get("wait", 0.0)
            + terms.get("drop", 0.0)
            + terms.get("invalid", 0.0)
            + terms.get("complete", 0.0)
        )
        r_cool_local = float(
            terms.get("energy", 0.0)
            + terms.get("throttle", 0.0)
            + terms.get("violation", 0.0)
        )

        lam = self.team_reward_weight
        r_sched = lam * r_team + (1.0 - lam) * r_sched_local
        r_cool = lam * r_team + (1.0 - lam) * r_cool_local

        if not (math.isfinite(r_sched) and math.isfinite(r_cool)):
            raise ValueError(f"non-finite MARL reward: scheduler={r_sched}, cooling={r_cool}")

        active = list(self.agents)
        observations = self._build_observations(raw_info)
        infos = self._build_infos(raw_info)
        rewards = {"scheduler": r_sched, "cooling": r_cool}
        terminations = {agent: bool(terminated) for agent in active}
        truncations = {agent: bool(truncated) for agent in active}

        if terminated or truncated:
            self.agents = []

        return observations, rewards, terminations, truncations, infos

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            return np.zeros((64, 64, 3), dtype=np.uint8)
        return None

    def close(self) -> None:
        self.env.close()


__all__ = [
    "SCHEDULER_QUEUE_EDGES",
    "SCHEDULER_TEMP_EDGES",
    "SchedulerStateDiscretizer",
    "ThermalParallelEnv",
]
