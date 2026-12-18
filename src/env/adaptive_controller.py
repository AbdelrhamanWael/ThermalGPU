"""Adaptive environment: conditions that change during an episode (Task 1.6, Bonus 4).

Event types (``Event.type``)
    ambient_shift    room temperature += magnitude °C
    cooling_failure  rack ``target`` (None = every rack) loses ``magnitude``
                     (0..1) of its cooling effectiveness
    load_spike       ``magnitude`` extra jobs/step arrive (Poisson)
    gpu_offline      GPU ``target`` (None = random) goes into maintenance;
                     its job is preempted (re-queued, no drop penalty)

Plus a smooth day/night ambient cycle and, optionally, random events whose
rate and size scale with ``difficulty`` (0 = calm, 1 = harsh) for curricula.

The scheduler is stateless per step: conditions at step t are recomputed
from the full event list, so the same seed always gives the same story, and
with no events/cycle the environment is identical to the static one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

EVENT_TYPES = ("ambient_shift", "cooling_failure", "load_spike", "gpu_offline")


@dataclass(frozen=True)
class Event:
    type: str
    start: int                       # step at which it begins
    duration: Optional[int] = None   # steps; None = until the episode ends
    magnitude: float = 0.0
    target: Optional[int] = None     # rack id (cooling_failure) / GPU id (gpu_offline)

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {self.type!r}; expected one of {EVENT_TYPES}")
        if self.start < 0:
            raise ValueError("event start must be >= 0")
        if self.duration is not None and self.duration < 1:
            raise ValueError("event duration must be >= 1 (or None)")
        if self.type == "cooling_failure" and not 0.0 <= self.magnitude <= 1.0:
            raise ValueError("cooling_failure magnitude must be in [0, 1]")
        if self.type == "load_spike" and self.magnitude < 0:
            raise ValueError("load_spike magnitude must be >= 0")

    def active(self, t: int) -> bool:
        return self.start <= t and (self.duration is None or t < self.start + self.duration)

    def as_dict(self) -> dict:
        return {"type": self.type, "start": self.start, "duration": self.duration,
                "magnitude": self.magnitude, "target": self.target}


@dataclass(frozen=True)
class AdaptiveConfig:
    events: tuple[Event, ...] = ()
    day_night_amplitude: float = 0.0     # °C; ambient = base + A*sin(...)
    day_night_period: int = 1440         # steps (1 day at dt = 60 s)
    day_night_phase: int = 0             # steps; at phase 0 the minimum is at t = 0
    random_events: bool = False
    difficulty: float = 0.5              # 0..1, scales random event rate and size
    base_event_rate: float = 0.01        # random events per step at difficulty 1
    spike_mean_duration: float = 20.0    # job length (steps) of load-spike jobs

    def __post_init__(self) -> None:
        if not 0.0 <= self.difficulty <= 1.0:
            raise ValueError("difficulty must be in [0, 1]")
        if self.day_night_period < 1:
            raise ValueError("day_night_period must be >= 1")
        if self.base_event_rate < 0 or self.day_night_amplitude < 0:
            raise ValueError("base_event_rate and day_night_amplitude must be >= 0")
        object.__setattr__(self, "events", tuple(
            e if isinstance(e, Event) else Event(**e) for e in self.events
        ))

    @property
    def enabled(self) -> bool:
        return bool(self.events) or self.day_night_amplitude > 0 or (
            self.random_events and self.difficulty > 0 and self.base_event_rate > 0
        )

    @classmethod
    def curriculum(cls, difficulty: float, **kw) -> "AdaptiveConfig":
        """Preset: harder = bigger day/night swing + more and bigger random events."""
        return cls(day_night_amplitude=8.0 * difficulty, random_events=True,
                   difficulty=difficulty, **kw)


@dataclass
class Conditions:
    ambient_temp: float
    cooling_efficiency: list[float]
    maintenance_gpus: set[int]
    load_spike_rate: float
    active_events: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "ambient_temp": self.ambient_temp,
            "cooling_efficiency": list(self.cooling_efficiency),
            "maintenance_gpus": sorted(self.maintenance_gpus),
            "load_spike_rate": self.load_spike_rate,
            "active_events": list(self.active_events),
        }


class EventScheduler:
    def __init__(self, cfg: AdaptiveConfig, n_racks: int, n_gpus: int, max_steps: int) -> None:
        self.cfg = cfg
        self.n_racks, self.n_gpus, self.max_steps = n_racks, n_gpus, max_steps
        for e in cfg.events:
            if e.type == "cooling_failure" and e.target is not None and not 0 <= e.target < n_racks:
                raise ValueError(f"cooling_failure target rack {e.target} out of range")
            if e.type == "gpu_offline" and e.target is not None and not 0 <= e.target < n_gpus:
                raise ValueError(f"gpu_offline target GPU {e.target} out of range")
        self.events: list[Event] = list(cfg.events)

    def reset(self, rng: np.random.Generator) -> None:
        """Resolve random targets and draw random events for the whole episode."""
        resolved = []
        for e in self.cfg.events:
            if e.type == "gpu_offline" and e.target is None:
                e = Event(e.type, e.start, e.duration, e.magnitude, int(rng.integers(self.n_gpus)))
            resolved.append(e)
        if self.cfg.random_events:
            resolved.extend(self._random_events(rng))
        self.events = resolved

    def _random_events(self, rng: np.random.Generator) -> list[Event]:
        d = self.cfg.difficulty
        rate = self.cfg.base_event_rate * d
        out = []
        if rate <= 0:
            return out
        for t in np.flatnonzero(rng.random(self.max_steps) < rate):
            kind = EVENT_TYPES[int(rng.integers(len(EVENT_TYPES)))]
            dur = int(rng.integers(30, 181))
            if kind == "ambient_shift":
                e = Event(kind, int(t), dur, float(rng.uniform(2, 10) * d))
            elif kind == "cooling_failure":
                e = Event(kind, int(t), dur, float(min(1.0, rng.uniform(0.3, 1.0) * d)),
                          int(rng.integers(self.n_racks)))
            elif kind == "load_spike":
                e = Event(kind, int(t), dur, float(rng.uniform(0.5, 3.0) * d))
            else:
                e = Event(kind, int(t), dur, 0.0, int(rng.integers(self.n_gpus)))
            out.append(e)
        return out

    def conditions(self, t: int, base_ambient: float) -> Conditions:
        c = self.cfg
        ambient = base_ambient
        if c.day_night_amplitude > 0:
            phase = 2 * math.pi * (t + c.day_night_phase) / c.day_night_period
            ambient += c.day_night_amplitude * -math.cos(phase)
        eff = [1.0] * self.n_racks
        maint: set[int] = set()
        spike = 0.0
        active = []
        for e in self.events:
            if not e.active(t):
                continue
            active.append(e.as_dict())
            if e.type == "ambient_shift":
                ambient += e.magnitude
            elif e.type == "cooling_failure":
                for r in (range(self.n_racks) if e.target is None else [e.target]):
                    eff[r] *= 1.0 - e.magnitude
            elif e.type == "load_spike":
                spike += e.magnitude
            elif e.type == "gpu_offline":
                maint.add(int(e.target))
        return Conditions(ambient, eff, maint, spike, active)
