"""Thermal simulation core for a GPU data center (Feature 1, Task 1.1).

Model
-----
Each GPU is a lumped thermal mass (an RC model):

    C * dT/dt = P(util) - k(cooling) * (T - T_inlet)

    P(util)    = P_idle + (P_max - P_idle) * util_effective          [W]
    k(cooling) = k_passive + k_cooling * cooling_level               [W/K]

The ODE is integrated with its exact solution over one step ``dt``:

    T_eq   = T_inlet + P / k
    T_next = T_eq + (T - T_eq) * exp(-k * dt / C)

Unlike forward Euler, this stays stable and bounded for any ``dt``, and a
GPU never cools below its inlet temperature.

Rack inlet temperature = ambient + recirculation * (mean GPU excess over
ambient at the previous step), a simple stand-in for hot-air recirculation.

Cooling power per rack grows with the cube of the cooling level (fan law):

    P_cool = cooling_max_power * cooling_level ** 3                  [W]

Thermal limits
--------------
* ``t_throttle``: the GPU throttles (effective util scaled by
  ``throttle_factor``) until it cools below ``t_throttle - hysteresis``.
* ``t_max``: hard limit. The GPU trips offline, its job is dropped and a
  violation is counted. It comes back online once it is below
  ``t_throttle - hysteresis``.

Adaptive-environment hooks (Task 1.6)
-------------------------------------
* ``Rack.cooling_efficiency`` in [0, 1]: a partial cooling failure. Heat
  removal uses ``cooling_level * cooling_efficiency``; cooling power is still
  drawn for the full ``cooling_level`` (broken units waste energy).
* ``GPU.set_maintenance(True)``: take a GPU out of service (no power, no
  jobs, not a thermal violation) until ``set_maintenance(False)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence


@dataclass(frozen=True)
class ThermalParams:
    """Physical constants. Defaults are rough values for a datacenter GPU."""

    dt: float = 60.0                  # simulation step [s]
    ambient_temp: float = 25.0        # room / supply air temperature [°C]
    heat_capacity: float = 1500.0     # GPU + heatsink thermal mass [J/K]
    idle_power: float = 60.0          # [W]
    max_power: float = 400.0          # [W] at 100% utilization
    k_passive: float = 2.0            # heat transfer with no active cooling [W/K]
    k_cooling: float = 8.0            # extra transfer at cooling_level=1 [W/K]
    cooling_max_power: float = 1500.0  # per-rack cooling power at level 1 [W]
    recirculation: float = 0.05       # fraction of rack excess heat fed back to inlet
    t_throttle: float = 83.0          # [°C]
    t_max: float = 95.0               # [°C]
    hysteresis: float = 5.0           # [°C]
    throttle_factor: float = 0.5      # effective util multiplier when throttled

    def __post_init__(self) -> None:
        positive = ("dt", "heat_capacity", "max_power", "k_passive")
        for name in positive:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0, got {getattr(self, name)}")
        non_negative = ("idle_power", "k_cooling", "cooling_max_power", "hysteresis")
        for name in non_negative:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0, got {getattr(self, name)}")
        if self.idle_power > self.max_power:
            raise ValueError("idle_power must be <= max_power")
        if not 0.0 <= self.recirculation < 1.0:
            raise ValueError("recirculation must be in [0, 1)")
        if not 0.0 < self.throttle_factor <= 1.0:
            raise ValueError("throttle_factor must be in (0, 1]")
        if not self.ambient_temp < self.t_throttle < self.t_max:
            raise ValueError("need ambient_temp < t_throttle < t_max")
        if self.t_throttle - self.hysteresis <= self.ambient_temp:
            raise ValueError("t_throttle - hysteresis must be above ambient_temp")


def _clip01(x: float, name: str) -> float:
    if math.isnan(x):
        raise ValueError(f"{name} is NaN")
    return min(1.0, max(0.0, float(x)))


@dataclass
class GPU:
    gpu_id: int
    params: ThermalParams
    temp: float = field(init=False)
    utilization: float = field(init=False, default=0.0)   # requested, in [0, 1]
    job_id: Optional[int] = field(init=False, default=None)
    throttled: bool = field(init=False, default=False)
    offline: bool = field(init=False, default=False)
    maintenance: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.temp = self.params.ambient_temp
        self.utilization = 0.0
        self.job_id = None
        self.throttled = False
        self.offline = False
        self.maintenance = False

    # --- job / load handling ---------------------------------------------
    @property
    def available(self) -> bool:
        return not self.offline and not self.maintenance and self.job_id is None

    def assign_job(self, job_id: int, utilization: float = 1.0) -> None:
        if self.offline or self.maintenance:
            raise RuntimeError(f"GPU {self.gpu_id} is offline")
        if self.job_id is not None:
            raise RuntimeError(f"GPU {self.gpu_id} is busy with job {self.job_id}")
        self.job_id = job_id
        self.utilization = _clip01(utilization, "utilization")

    def release_job(self) -> Optional[int]:
        job, self.job_id, self.utilization = self.job_id, None, 0.0
        return job

    def set_utilization(self, utilization: float) -> None:
        self.utilization = _clip01(utilization, "utilization")

    def set_maintenance(self, on: bool) -> Optional[int]:
        """Take the GPU out of / back into service. Returns a preempted job id."""
        self.maintenance = bool(on)
        return self.release_job() if on else None

    # --- physics ----------------------------------------------------------
    @property
    def effective_utilization(self) -> float:
        if self.offline or self.maintenance:
            return 0.0
        return self.utilization * (self.params.throttle_factor if self.throttled else 1.0)

    @property
    def power(self) -> float:
        """Electrical (= heat) power in W. 0 when offline or in maintenance."""
        if self.offline or self.maintenance:
            return 0.0
        p = self.params
        return p.idle_power + (p.max_power - p.idle_power) * self.effective_utilization

    def step(self, inlet_temp: float, cooling_level: float) -> dict:
        """Advance one dt. Returns events: power used, throttle start, violation."""
        p = self.params
        power = self.power
        k = p.k_passive + p.k_cooling * cooling_level
        t_eq = inlet_temp + power / k
        self.temp = t_eq + (self.temp - t_eq) * math.exp(-k * p.dt / p.heat_capacity)

        started_throttle = violation = False
        release_below = p.t_throttle - p.hysteresis
        if self.maintenance:
            self.throttled = False
        elif self.offline:
            if self.temp < release_below:
                self.offline = False
                self.throttled = False
        elif self.temp >= p.t_max:
            self.offline = True
            self.release_job()
            violation = True
        elif self.temp >= p.t_throttle:
            if not self.throttled:
                started_throttle = True
            self.throttled = True
        elif self.throttled and self.temp < release_below:
            self.throttled = False

        return {"power": power, "throttle_start": started_throttle, "violation": violation}


@dataclass
class Rack:
    rack_id: int
    gpus: list[GPU]
    params: ThermalParams
    cooling_level: float = 0.5
    cooling_efficiency: float = 1.0
    inlet_temp: float = field(init=False)

    def __post_init__(self) -> None:
        self.inlet_temp = self.params.ambient_temp

    def reset(self, cooling_level: float = 0.5) -> None:
        for g in self.gpus:
            g.reset()
        self.cooling_level = _clip01(cooling_level, "cooling_level")
        self.cooling_efficiency = 1.0
        self.inlet_temp = self.params.ambient_temp

    @property
    def cooling_power(self) -> float:
        return self.params.cooling_max_power * self.cooling_level ** 3

    @property
    def mean_temp(self) -> float:
        return sum(g.temp for g in self.gpus) / len(self.gpus)


@dataclass
class StepStats:
    it_power: float          # W, average over the step
    cooling_power: float     # W
    it_energy: float         # J used this step
    cooling_energy: float    # J used this step
    throttle_events: int     # GPUs that started throttling this step
    violations: int          # GPUs that hit t_max this step
    throttled_gpus: int      # GPUs currently throttled (use for time-throttled penalty)
    offline_gpus: int        # GPUs currently tripped offline
    maintenance_gpus: int    # GPUs taken out of service by an event
    max_temp: float
    mean_temp: float


class DataCenter:
    """A set of racks sharing one room ambient temperature."""

    def __init__(
        self,
        n_racks: int = 4,
        gpus_per_rack: int = 8,
        params: Optional[ThermalParams] = None,
        initial_cooling: float = 0.5,
    ) -> None:
        if n_racks < 1 or gpus_per_rack < 1:
            raise ValueError("need at least 1 rack and 1 GPU per rack")
        self.params = params or ThermalParams()
        self.initial_cooling = _clip01(initial_cooling, "initial_cooling")
        self.racks: list[Rack] = []
        gid = 0
        for r in range(n_racks):
            gpus = [GPU(gid + i, self.params) for i in range(gpus_per_rack)]
            gid += gpus_per_rack
            self.racks.append(Rack(r, gpus, self.params, self.initial_cooling))
        self.reset()

    # --- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        self.ambient_temp = self.params.ambient_temp
        for rack in self.racks:
            rack.reset(self.initial_cooling)
        self.time = 0.0
        self.steps = 0
        self.it_energy = 0.0
        self.cooling_energy = 0.0
        self.total_throttle_events = 0
        self.total_violations = 0

    # --- accessors ---------------------------------------------------------
    @property
    def gpus(self) -> list[GPU]:
        return [g for rack in self.racks for g in rack.gpus]

    def gpu(self, gpu_id: int) -> GPU:
        n = len(self.racks[0].gpus)
        return self.racks[gpu_id // n].gpus[gpu_id % n]

    def temperatures(self) -> list[float]:
        return [g.temp for g in self.gpus]

    def utilizations(self) -> list[float]:
        return [g.utilization for g in self.gpus]

    @property
    def total_energy(self) -> float:
        return self.it_energy + self.cooling_energy

    @property
    def pue(self) -> float:
        """Power usage effectiveness = total / IT energy (1.0 before any step)."""
        if self.it_energy == 0.0:
            return 1.0 if self.cooling_energy == 0.0 else math.inf
        return self.total_energy / self.it_energy

    def set_cooling(self, levels: Sequence[float] | float) -> None:
        if isinstance(levels, (int, float)):
            levels = [levels] * len(self.racks)
        if len(levels) != len(self.racks):
            raise ValueError(f"expected {len(self.racks)} cooling levels, got {len(levels)}")
        for rack, lvl in zip(self.racks, levels):
            rack.cooling_level = _clip01(lvl, "cooling_level")

    # --- physics -----------------------------------------------------------
    def step(self, cooling_levels: Sequence[float] | float | None = None) -> StepStats:
        if cooling_levels is not None:
            self.set_cooling(cooling_levels)
        p = self.params
        it_power = cooling_power = 0.0
        throttles = violations = 0

        for rack in self.racks:
            excess = rack.mean_temp - self.ambient_temp
            rack.inlet_temp = self.ambient_temp + p.recirculation * max(0.0, excess)
            for g in rack.gpus:
                ev = g.step(rack.inlet_temp, rack.cooling_level * rack.cooling_efficiency)
                it_power += ev["power"]
                throttles += ev["throttle_start"]
                violations += ev["violation"]
            cooling_power += rack.cooling_power

        it_e, cool_e = it_power * p.dt, cooling_power * p.dt
        self.it_energy += it_e
        self.cooling_energy += cool_e
        self.total_throttle_events += throttles
        self.total_violations += violations
        self.time += p.dt
        self.steps += 1

        temps = self.temperatures()
        return StepStats(
            it_power=it_power,
            cooling_power=cooling_power,
            it_energy=it_e,
            cooling_energy=cool_e,
            throttle_events=throttles,
            violations=violations,
            throttled_gpus=sum(g.throttled and not g.offline and not g.maintenance for g in self.gpus),
            offline_gpus=sum(g.offline for g in self.gpus),
            maintenance_gpus=sum(g.maintenance for g in self.gpus),
            max_temp=max(temps),
            mean_temp=sum(temps) / len(temps),
        )
