"""Gymnasium environment around the thermal core (Feature 1, Task 1.2).

API (frozen for Features 2-6; change only with a heads-up to the team)
---------------------------------------------------------------------
    env = ThermalGPUEnv(EnvConfig())
    obs, info = env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(action)

Action  ``MultiDiscrete([n_targets + 1, n_cooling (, n_cooling per rack...)])``
    a[0]   where to put the job at the head of the queue.
           placement="rack": 0..n_racks-1 -> coolest free GPU in that rack
           placement="gpu" : 0..n_gpus-1  -> that GPU
           last index (n_targets) = defer (leave the job queued)
    a[1:]  cooling level index into ``cfg.cooling_levels``; one global value,
           or one per rack when ``per_rack_cooling=True``.
    Flat (Discrete) form for tabular agents: ``flat_to_action`` /
    ``action_to_flat`` / ``n_flat_actions``.

Observation  ``Box(0, 1, (obs_dim,), float32)``; see ``env.obs_layout``:
    per GPU   temp (normalized ambient..t_max), utilization, status
              (0 ok, 0.5 throttled, 1 offline)
    per rack  cooling level
    global    queue length, head job duration, head job util, ambient, time

Tabular state  ``env.discrete_state()`` -> tuple of ints, sizes in
    ``env.discrete_state_sizes``; ``env.discrete_state_index()`` -> int.
    Per rack: max-temp bin, load bin. Then queue bin, cooling index(es).

Reward  = -(energy + throttle + violation + wait + drop + invalid) + complete,
    each term weighted by ``RewardWeights``; the terms are in
    ``info["reward_terms"]``.

Hooks for the other features
    MARL (F3): ``rack_view(rack_id)``, per-rack cooling, ``info["racks"]``.
    HRL  (F4): ``apply_cooling(levels)`` and ``place_job(target)`` can be
               called separately; ``step`` is just both + ``advance``.
    Online (F5) / adaptive (1.6): ``set_ambient``, ``info["conditions"]``,
               ``EnvConfig.adaptive`` (see ``events.py``). Cooling efficiency
               is deliberately NOT in the observation: agents must infer a
               cooling failure from temperatures (drift detection).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..interfaces.env_contract import StateSnapshot
from .adaptive_controller import AdaptiveConfig, EventScheduler
from .physics_model import DataCenter, ThermalParams
from .workload import Job, SyntheticWorkload, Workload

SPIKE_JOB_ID_BASE = 1_000_000_000   # ids of jobs injected by load_spike events


def _as_float(value, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None


@dataclass(frozen=True)
class RewardWeights:
    energy: float = 1.0       # per kWh (IT + cooling)
    throttle: float = 0.05    # per throttled GPU per step
    violation: float = 5.0    # per GPU that hit t_max
    wait: float = 0.01        # per queued job per step
    drop: float = 2.0         # per job killed by a thermal trip
    invalid: float = 0.1      # per placement on a busy/offline target
    complete: float = 0.1     # bonus per finished job


@dataclass(frozen=True)
class TariffConfig:
    """Time-of-use electricity price, applied to the energy term of the reward.

    Peak when ``t % cycle_steps < peak_steps``. Off by default: with
    ``peak_multiplier == 1.0`` there is no peak and the reward is unchanged.
    """

    peak_multiplier: float = 1.0   # energy cost multiplier on peak steps (>= 1)
    peak_steps: int = 40
    cycle_steps: int = 80

    def __post_init__(self) -> None:
        if not (math.isfinite(self.peak_multiplier) and self.peak_multiplier >= 1.0):
            raise ValueError("tariff peak_multiplier must be >= 1.0")
        if self.cycle_steps < 1:
            raise ValueError("tariff cycle_steps must be >= 1")
        if not 0 <= self.peak_steps <= self.cycle_steps:
            raise ValueError("tariff peak_steps must be in [0, cycle_steps]")

    @property
    def enabled(self) -> bool:
        return self.peak_multiplier > 1.0

    def is_peak(self, t: int) -> bool:
        return self.enabled and t % self.cycle_steps < self.peak_steps

    def multiplier(self, t: int) -> float:
        return self.peak_multiplier if self.is_peak(t) else 1.0


@dataclass
class EnvConfig:
    n_racks: int = 4
    gpus_per_rack: int = 8
    thermal: ThermalParams = field(default_factory=ThermalParams)
    cooling_levels: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    per_rack_cooling: bool = False
    placement: str = "rack"                 # "rack" or "gpu"
    max_steps: int = 1440                   # one day at dt = 60 s
    reward: RewardWeights = field(default_factory=RewardWeights)
    workload: Optional[Workload] = None     # default: SyntheticWorkload()
    adaptive: Optional[AdaptiveConfig] = None   # Task 1.6; None = static env
    # observation normalization caps
    max_queue_obs: int = 50
    max_duration_obs: int = 240
    ambient_obs_max: float = 50.0
    # tabular discretization (bin edges)
    temp_bin_edges: tuple[float, ...] = (60.0, 75.0, 83.0)
    load_bin_edges: tuple[float, ...] = (1e-9, 0.5, 1.0 - 1e-9)
    queue_bin_edges: tuple[int, ...] = (1, 3, 6)
    tariff: TariffConfig = field(default_factory=TariffConfig)   # off by default

    def __post_init__(self) -> None:
        if isinstance(self.tariff, dict):
            self.tariff = TariffConfig(**self.tariff)
        if not isinstance(self.tariff, TariffConfig):
            raise ValueError("tariff must be a TariffConfig")
        if self.placement not in ("rack", "gpu"):
            raise ValueError("placement must be 'rack' or 'gpu'")
        if not self.cooling_levels or any(not 0.0 <= c <= 1.0 for c in self.cooling_levels):
            raise ValueError("cooling_levels must be non-empty and in [0, 1]")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        for name in ("temp_bin_edges", "load_bin_edges", "queue_bin_edges"):
            edges = getattr(self, name)
            if list(edges) != sorted(edges):
                raise ValueError(f"{name} must be sorted")


class ThermalGPUEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: Optional[EnvConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg = config or EnvConfig()
        self.workload: Workload = cfg.workload or SyntheticWorkload()
        self.dc = DataCenter(cfg.n_racks, cfg.gpus_per_rack, cfg.thermal)
        self.n_gpus = cfg.n_racks * cfg.gpus_per_rack
        self.base_ambient = cfg.thermal.ambient_temp
        self.scheduler: Optional[EventScheduler] = None
        if cfg.adaptive is not None and cfg.adaptive.enabled:
            self.scheduler = EventScheduler(cfg.adaptive, cfg.n_racks, self.n_gpus, cfg.max_steps)
        self.n_targets = cfg.n_racks if cfg.placement == "rack" else self.n_gpus
        self.defer_action = self.n_targets
        n_cool = len(cfg.cooling_levels)
        n_cool_dims = cfg.n_racks if cfg.per_rack_cooling else 1
        self.action_space = spaces.MultiDiscrete([self.n_targets + 1] + [n_cool] * n_cool_dims)

        g, r = self.n_gpus, cfg.n_racks
        self.obs_layout = {
            "gpu_temp": slice(0, g),
            "gpu_util": slice(g, 2 * g),
            "gpu_status": slice(2 * g, 3 * g),
            "rack_cooling": slice(3 * g, 3 * g + r),
            "queue_len": 3 * g + r,
            "head_duration": 3 * g + r + 1,
            "head_util": 3 * g + r + 2,
            "ambient": 3 * g + r + 3,
            "time": 3 * g + r + 4,
        }
        self.obs_dim = 3 * g + r + 5
        self.observation_space = spaces.Box(0.0, 1.0, (self.obs_dim,), np.float32)

        self.discrete_state_sizes: tuple[int, ...] = (
            (len(cfg.temp_bin_edges) + 1, len(cfg.load_bin_edges) + 1) * cfg.n_racks
            + (len(cfg.queue_bin_edges) + 1,)
            + (n_cool,) * n_cool_dims
        )
        self._init_episode_state()

    # ------------------------------------------------------------------ setup
    def _init_episode_state(self) -> None:
        self.t = 0
        self.queue: deque[Job] = deque()
        self.running: dict[int, Job] = {}       # gpu_id -> job
        self.completed: list[Job] = []
        self.jobs_dropped = 0
        self.jobs_preempted = 0
        self._spike_rate = 0.0
        self._next_spike_id = SPIKE_JOB_ID_BASE
        # Drift set by inject_drift(); empty = no effect. Cleared on reset().
        self._drift_efficiency: dict[int, float] = {}
        self._drift_spike_rate = 0.0
        self._drift_ambient_offset = 0.0
        self.conditions: dict = {}
        self._last_tariff = (1.0, False)        # (multiplier, peak) of the last step billed
        self.cooling_idx = [len(self.cfg.cooling_levels) - 1] * (
            self.cfg.n_racks if self.cfg.per_rack_cooling else 1
        )

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.dc.reset()
        self.base_ambient = self.cfg.thermal.ambient_temp
        self._init_episode_state()
        self.workload.reset(self.np_random)
        if self.scheduler is not None:
            self.scheduler.reset(self.np_random)
        self.apply_cooling(self.cooling_idx)
        self._apply_conditions()
        self._enqueue_arrivals()
        return self._obs(), self._info(reward_terms={}, invalid=False, stats=None)

    # ---------------------------------------------------------------- actions
    def apply_cooling(self, cooling_idx: Sequence[int] | int) -> None:
        """Set cooling by index into cfg.cooling_levels (one, or one per rack)."""
        idx = [int(cooling_idx)] if np.isscalar(cooling_idx) else [int(i) for i in cooling_idx]
        if len(idx) != len(self.cooling_idx):
            raise ValueError(f"expected {len(self.cooling_idx)} cooling indices, got {len(idx)}")
        n = len(self.cfg.cooling_levels)
        if any(not 0 <= i < n for i in idx):
            raise ValueError(f"cooling index out of range [0, {n})")
        self.cooling_idx = idx
        levels = [self.cfg.cooling_levels[i] for i in idx]
        self.dc.set_cooling(levels if len(levels) > 1 else levels[0])

    def place_job(self, target: int) -> bool:
        """Place the head-of-queue job. Returns False if the placement was invalid.

        Deferring, or any target when the queue is empty, is a valid no-op.
        """
        target = int(target)
        if not 0 <= target <= self.n_targets:
            raise ValueError(f"placement target {target} out of range [0, {self.n_targets}]")
        if target == self.defer_action or not self.queue:
            return True
        if self.cfg.placement == "rack":
            free = [g for g in self.dc.racks[target].gpus if g.available]
            if not free:
                return False
            gpu = min(free, key=lambda g: (g.temp, g.gpu_id))
        else:
            gpu = self.dc.gpu(target)
            if not gpu.available:
                return False
        job = self.queue.popleft()
        gpu.assign_job(job.job_id, job.utilization)
        job.gpu_id = gpu.gpu_id
        if job.start_step is None:
            job.start_step = self.t
        self.running[gpu.gpu_id] = job
        return True

    def step(self, action):
        action = np.asarray(action, dtype=np.int64).reshape(-1)
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action.tolist()} for {self.action_space}")
        self.apply_cooling(action[1:].tolist())
        valid = self.place_job(int(action[0]))
        return self.advance(invalid=not valid)

    def advance(self, invalid: bool = False):
        """Run physics + job progress for one step and build the transition."""
        if self.t >= self.cfg.max_steps:
            raise RuntimeError("episode is over; call reset()")
        # Progress rate during this interval: 1.0 at full speed, lower when throttled.
        rates = {
            gid: self.dc.gpu(gid).effective_utilization / job.utilization
            for gid, job in self.running.items()
        }
        stats = self.dc.step()

        finished, dropped = 0, 0
        for gid in list(self.running):
            job, gpu = self.running[gid], self.dc.gpu(gid)
            if gpu.job_id != job.job_id:            # tripped offline -> job killed
                self._requeue(gid)
                dropped += 1
                continue
            job.remaining -= rates[gid]
            if job.remaining <= 1e-9:
                gpu.release_job()
                del self.running[gid]
                job.finish_step = self.t + 1
                self.completed.append(job)
                finished += 1
        self.jobs_dropped += dropped
        # Bill this step at the price in force when its action was taken (time t).
        tariff = self.cfg.tariff.multiplier(self.t)
        self._last_tariff = (tariff, self.cfg.tariff.is_peak(self.t))

        self.t += 1
        self._apply_conditions()
        self._enqueue_arrivals()

        w = self.cfg.reward
        terms = {
            "energy": -w.energy * (stats.it_energy + stats.cooling_energy) / 3.6e6 * tariff,
            "throttle": -w.throttle * stats.throttled_gpus,
            "violation": -w.violation * stats.violations,
            "wait": -w.wait * len(self.queue),
            "drop": -w.drop * dropped,
            "invalid": -w.invalid * float(invalid),
            "complete": w.complete * finished,
        }
        reward = float(sum(terms.values()))
        terminated = bool(
            self.workload.exhausted(self.t) and not self.queue and not self.running
        )
        truncated = self.t >= self.cfg.max_steps
        info = self._info(reward_terms=terms, invalid=invalid, stats=stats)
        return self._obs(), reward, terminated, truncated, info

    # ---------------------------------------------------- flat action helpers
    @property
    def n_flat_actions(self) -> int:
        return int(np.prod(self.action_space.nvec))

    def flat_to_action(self, a: int) -> np.ndarray:
        if not 0 <= a < self.n_flat_actions:
            raise ValueError(f"flat action {a} out of range")
        return np.array(np.unravel_index(int(a), tuple(self.action_space.nvec)), dtype=np.int64)

    def action_to_flat(self, action) -> int:
        return int(np.ravel_multi_index(tuple(np.asarray(action, dtype=np.int64)),
                                        tuple(self.action_space.nvec)))

    # ------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        p, cfg, L = self.dc.params, self.cfg, self.obs_layout
        o = np.zeros(self.obs_dim, dtype=np.float64)
        gpus = self.dc.gpus
        o[L["gpu_temp"]] = [(g.temp - p.ambient_temp) / (p.t_max - p.ambient_temp) for g in gpus]
        o[L["gpu_util"]] = [g.utilization for g in gpus]
        o[L["gpu_status"]] = [1.0 if g.offline else 0.5 if g.throttled else 0.0 for g in gpus]
        o[L["rack_cooling"]] = [r.cooling_level for r in self.dc.racks]
        o[L["queue_len"]] = len(self.queue) / cfg.max_queue_obs
        if self.queue:
            o[L["head_duration"]] = self.queue[0].duration / cfg.max_duration_obs
            o[L["head_util"]] = self.queue[0].utilization
        o[L["ambient"]] = self.dc.ambient_temp / cfg.ambient_obs_max
        o[L["time"]] = self.t / cfg.max_steps
        return np.clip(o, 0.0, 1.0).astype(np.float32)

    def discrete_state(self) -> tuple[int, ...]:
        cfg = self.cfg
        parts: list[int] = []
        for rack in self.dc.racks:
            max_t = max(g.temp for g in rack.gpus)
            load = sum(not g.available for g in rack.gpus) / len(rack.gpus)
            parts.append(int(np.searchsorted(cfg.temp_bin_edges, max_t, side="right")))
            parts.append(int(np.searchsorted(cfg.load_bin_edges, load, side="right")))
        parts.append(int(np.searchsorted(cfg.queue_bin_edges, len(self.queue), side="right")))
        parts.extend(self.cooling_idx)
        return tuple(parts)

    def discrete_state_index(self) -> int:
        return int(np.ravel_multi_index(self.discrete_state(), self.discrete_state_sizes))

    @property
    def n_discrete_states(self) -> int:
        return int(np.prod(self.discrete_state_sizes))

    # ------------------------------------------------------------------ hooks
    def rack_view(self, rack_id: int) -> dict:
        """Local view of one rack (for per-rack MARL agents)."""
        rack = self.dc.racks[rack_id]
        return {
            "temps": [g.temp for g in rack.gpus],
            "utils": [g.utilization for g in rack.gpus],
            "free_gpus": sum(g.available for g in rack.gpus),
            "throttled": sum(g.throttled for g in rack.gpus),
            "offline": sum(g.offline for g in rack.gpus),
            "cooling_level": rack.cooling_level,
            "inlet_temp": rack.inlet_temp,
            "queue_len": len(self.queue),
        }

    def set_ambient(self, temp: float) -> None:
        """Change the base room temperature mid-episode (drift experiments).
        With adaptive events on, the day/night cycle and ambient shifts are
        added on top of this base."""
        if not math.isfinite(temp):
            raise ValueError("ambient temperature must be finite")
        self.base_ambient = float(temp)
        self._apply_conditions()

    def get_state_snapshot(self) -> StateSnapshot:
        """Full continuous state, read from the live env (GUI, MARL, drift).

        Keys are listed in ``src.interfaces.env_contract.StateSnapshot``. Every
        key that is also in ``info`` holds the same value as the ``info`` of the
        last ``reset()``/``step()`` (power is that step's average; compute power
        is 0.0 right after ``reset()``). Nothing is modified.
        """
        racks, gpus = self.dc.racks, self.dc.gpus
        stats = getattr(self, "_last_stats", None)
        return {
            "step_index": self.t,
            "t": self.t,
            "max_steps": self.cfg.max_steps,
            "ambient_temp": float(self.dc.ambient_temp),
            "rack_temps": np.array([max(g.temp for g in r.gpus) for r in racks]),
            "rack_inlet_temps": np.array([r.inlet_temp for r in racks], dtype=np.float64),
            "rack_cooling_levels": np.array([r.cooling_level for r in racks], dtype=np.float64),
            "rack_utils": np.array([sum(g.utilization for g in r.gpus) / len(r.gpus)
                                    for r in racks]),
            "free_gpus": int(sum(g.available for g in gpus)),
            "throttled_gpus": int(sum(g.throttled for g in gpus)),
            "offline_gpus": int(sum(g.offline for g in gpus)),
            "cooling_power_kw": (stats.cooling_power if stats is not None
                                 else sum(r.cooling_power for r in racks)) / 1000.0,
            "compute_power_kw": (stats.it_power if stats is not None else 0.0) / 1000.0,
            "pue": self.dc.pue,
            "queue_length": len(self.queue),
            "running_jobs": len(self.running),
            "jobs_completed": len(self.completed),
            "total_violations": self.dc.total_violations,
            "sla_violations": stats.violations if stats is not None else 0,
            "conditions": dict(self.conditions),
            "discrete_state": self.discrete_state(),
            "tariff_multiplier": self._last_tariff[0],
            "tariff_is_peak": self._last_tariff[1],
            "next_tariff_multiplier": self.cfg.tariff.multiplier(self.t),
        }

    def get_render_state(self) -> dict:
        """``get_state_snapshot()`` plus extras for the GUI (F6). Read-only.

        Extra keys: ``rack_gpu_grid`` (per rack, 1 = GPU free / 0 = busy or
        out of service), ``rack_faults`` (rack has every GPU tripped
        offline), ``zone_airflow`` (mean cooling level x efficiency of the
        first and second half of the racks), ``tariff_is_peak``,
        ``sla_success_rate`` (completed / arrived so far, 0.0 when none),
        ``throttled_racks`` (racks with >= 1 throttled GPU),
        ``active_hrl_mode`` (always None; set by an HRL wrapper) and
        ``drift_active`` (an adaptive event is active at ``env.t``, or drift
        injected with ``inject_drift`` is in force).

        ``sla_success_rate`` is only a proxy: jobs finished / jobs arrived,
        so queued and running jobs count against it. There are no deadlines.
        """
        state: dict = dict(self.get_state_snapshot())
        racks = self.dc.racks
        half = (len(racks) + 1) // 2
        zones = (racks[:half], racks[half:])
        arrived = len(self.completed) + len(self.queue) + len(self.running)
        state.update({
            "rack_gpu_grid": [[int(g.available) for g in r.gpus] for r in racks],
            "rack_faults": [all(g.offline for g in r.gpus) for r in racks],
            "zone_airflow": [
                float(np.mean([r.cooling_level * r.cooling_efficiency for r in z])) if z else 0.0
                for z in zones
            ],
            "sla_success_rate": len(self.completed) / arrived if arrived else 0.0,
            "throttled_racks": sum(any(g.throttled for g in r.gpus) for r in racks),
            "active_hrl_mode": None,
            "drift_active": self.drift_injected or bool(
                self.scheduler is not None and self.conditions.get("active_events")),
        })
        state.setdefault("tariff_is_peak", False)   # filled by the snapshot once a tariff exists
        return state

    @property
    def drift_injected(self) -> bool:
        """Drift from ``inject_drift`` is in force (non-neutral values only)."""
        return (self._drift_ambient_offset != 0.0 or self._drift_spike_rate > 0.0
                or any(e != 1.0 for e in self._drift_efficiency.values()))

    DRIFT_KEYS = ("ambient_offset", "ambient_heatwave", "rack_fault",
                  "cooling_efficiency", "load_spike_rate")
    RACK_FAULT_EFFICIENCY = 0.45

    def inject_drift(self, config: dict) -> None:
        """Apply drift now (F5 experiments). Lasts until the next ``reset()``.

        ``ambient_offset`` / ``ambient_heatwave``: room = configured ambient +
        delta (via ``set_ambient``; not cumulative). ``rack_fault``: rack index
        whose cooling efficiency becomes 0.45. ``cooling_efficiency``: float
        for every rack, or one per rack. ``load_spike_rate``: extra jobs per
        step, added to any adaptive load spike; spike jobs last 20 steps on
        average (``AdaptiveConfig.spike_mean_duration``, its default when
        ``cfg.adaptive`` is None). Efficiency values replace the
        adaptive scheduler's for that rack. Unknown keys or bad values raise
        ``ValueError`` and nothing is applied.
        """
        unknown = sorted(set(config) - set(self.DRIFT_KEYS))
        if unknown:
            raise ValueError(f"unknown drift key(s) {unknown}; allowed: {list(self.DRIFT_KEYS)}")
        if "ambient_offset" in config and "ambient_heatwave" in config:
            raise ValueError("give ambient_offset or ambient_heatwave, not both")
        n = self.cfg.n_racks

        delta = config.get("ambient_offset", config.get("ambient_heatwave"))
        if delta is not None:
            delta = _as_float(delta, "ambient offset")
            if not math.isfinite(delta):
                raise ValueError("ambient offset must be finite")

        eff: dict[int, float] = {}
        if "cooling_efficiency" in config:
            ce = config["cooling_efficiency"]
            vals = ([_as_float(ce, "cooling_efficiency")] * n if np.isscalar(ce)
                    else [_as_float(v, "cooling_efficiency") for v in ce])
            if len(vals) != n:
                raise ValueError(f"cooling_efficiency needs 1 or {n} values, got {len(vals)}")
            if any(not 0.0 <= v <= 1.0 for v in vals):
                raise ValueError("cooling_efficiency values must be in [0, 1]")
            eff.update(enumerate(vals))
        if "rack_fault" in config:
            rack = config["rack_fault"]
            if isinstance(rack, bool) or not isinstance(rack, (int, np.integer)) \
                    or not 0 <= rack < n:
                raise ValueError(f"rack_fault must be a rack index in [0, {n})")
            eff[int(rack)] = self.RACK_FAULT_EFFICIENCY

        spike = None
        if "load_spike_rate" in config:
            spike = _as_float(config["load_spike_rate"], "load_spike_rate")
            if not (math.isfinite(spike) and spike >= 0):
                raise ValueError("load_spike_rate must be finite and >= 0")

        self._drift_efficiency.update(eff)
        if spike is not None:
            self._drift_spike_rate = spike
        if delta is not None:
            self._drift_ambient_offset = delta
            self.set_ambient(self.cfg.thermal.ambient_temp + delta)  # re-applies conditions
        else:
            self._apply_conditions()

    # -------------------------------------------------------- adaptive events
    def _requeue(self, gid: int) -> Job:
        job = self.running.pop(gid)
        job.remaining, job.gpu_id = float(job.duration), None
        job.restarts += 1
        self.queue.appendleft(job)
        return job

    def _apply_conditions(self) -> None:
        if self.scheduler is None:
            self.dc.ambient_temp = self.base_ambient
            for r, eff in self._drift_efficiency.items():
                self.dc.racks[r].cooling_efficiency = eff
            self._spike_rate = self._drift_spike_rate
            self.conditions = {
                "ambient_temp": self.dc.ambient_temp,
                "cooling_efficiency": [r.cooling_efficiency for r in self.dc.racks],
                "maintenance_gpus": [],
                "load_spike_rate": self._spike_rate,
                "active_events": [],
            }
            return
        c = self.scheduler.conditions(self.t, self.base_ambient)
        if self._drift_efficiency or self._drift_spike_rate:
            for r, eff in self._drift_efficiency.items():
                c.cooling_efficiency[r] = eff
            c.load_spike_rate += self._drift_spike_rate
        self.dc.ambient_temp = c.ambient_temp
        for rack, eff in zip(self.dc.racks, c.cooling_efficiency):
            rack.cooling_efficiency = eff
        for gpu in self.dc.gpus:
            want = gpu.gpu_id in c.maintenance_gpus
            if want and not gpu.maintenance:
                if gpu.gpu_id in self.running:
                    self._requeue(gpu.gpu_id)
                    self.jobs_preempted += 1
                gpu.set_maintenance(True)
            elif not want and gpu.maintenance:
                gpu.set_maintenance(False)
        self._spike_rate = c.load_spike_rate
        self.conditions = c.as_dict()

    def _enqueue_arrivals(self) -> None:
        self.queue.extend(self.workload.arrivals(self.t))
        if self._spike_rate > 0:
            rng = self.np_random
            mean = (self.cfg.adaptive or AdaptiveConfig()).spike_mean_duration
            for _ in range(int(rng.poisson(self._spike_rate))):
                dur = max(1, int(rng.geometric(1.0 / max(1.0, mean))))
                self.queue.append(Job(self._next_spike_id, self.t, dur,
                                      float(rng.uniform(0.6, 1.0)), source_id="spike"))
                self._next_spike_id += 1

    def _info(self, reward_terms: dict, invalid: bool, stats) -> dict:
        self._last_stats = stats      # for get_state_snapshot()
        waits = [j.start_step - j.submit_step for j in self.completed]
        return {
            "t": self.t,
            "reward_terms": reward_terms,
            "invalid_action": invalid,
            "queue_len": len(self.queue),
            "running": len(self.running),
            "jobs_completed": len(self.completed),
            "jobs_dropped": self.jobs_dropped,
            "jobs_preempted": self.jobs_preempted,
            "mean_wait": float(np.mean(waits)) if waits else 0.0,
            "total_energy_kwh": self.dc.total_energy / 3.6e6,
            "pue": self.dc.pue,
            "total_violations": self.dc.total_violations,
            "stats": stats,
            "conditions": self.conditions,
            "racks": [self.rack_view(i) for i in range(self.cfg.n_racks)],
            "discrete_state": self.discrete_state(),
            # --- team contract keys, see INTEGRATION.md section 1.1 ---
            "rack_temps": np.array([max(g.temp for g in r.gpus) for r in self.dc.racks]),
            "rack_utils": np.array([sum(g.utilization for g in r.gpus) / len(r.gpus)
                                    for r in self.dc.racks]),
            "cooling_power_kw": (stats.cooling_power if stats is not None
                                 else sum(r.cooling_power for r in self.dc.racks)) / 1000.0,
            "compute_power_kw": (stats.it_power if stats is not None else 0.0) / 1000.0,
            "queue_length": len(self.queue),
            "sla_violations": stats.violations if stats is not None else 0,
            "step_index": self.t,
            # --- optional tariff (EnvConfig.tariff) ---
            # rate this step's energy was billed at (1.0 / False after reset)
            "tariff_multiplier": self._last_tariff[0],
            "tariff_is_peak": self._last_tariff[1],
            # rate at the new t: what the next action will pay
            "next_tariff_multiplier": self.cfg.tariff.multiplier(self.t),
        }
