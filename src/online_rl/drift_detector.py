"""Online statistical drift detection for the ThermalGPU online learner (F5).

Two well-established streaming change detectors, one common API::

    det = PageHinkleyDetector(delta=0.5, threshold=15.0, cooldown=20)
    for x in stream:
        if det.update(x):          # True on the update that raises the alarm
            ...                    # react: boost exploration, log, ...
    det.reset()                    # forget everything (state, cooldown, counters)

* :class:`PageHinkleyDetector` -- Page (1954) / Hinkley (1971) cumulative
  deviation test. Sensitive to a sustained mean shift, cheap, one state
  variable per direction.
* :class:`RollingZScoreDetector` -- compares the mean of the last ``window``
  samples with a frozen reference distribution (a z-test on the window mean).

Both standardise against a **reference regime** learned from the first
``min_instances`` / ``reference_size`` samples, so thresholds are in units of
standard deviations and do not depend on the signal's scale.

:class:`DriftMonitor` feeds an F1 ``(reward, info)`` stream to one detector per
signal -- reward drops, rack-temperature spikes, throttling and SLA
(thermal-violation) events -- and raises a single alarm when any of them fires.
It aggregates steps into short blocks and ignores the cold-start ramp at the
beginning of every episode, otherwise the periodic warm-up of the racks would
look like drift.

Alarm semantics
---------------
On an alarm a detector restarts (its reference is re-learned from the *new*
regime) and stays silent for ``cooldown`` further updates, so one regime change
produces one alarm instead of a burst.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

DIRECTIONS = ("up", "down", "both")


def _check_direction(direction: str) -> str:
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    return direction


class _Reference:
    """Welford running mean / variance used to learn the reference regime."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n, self.mean, self.m2 = 0, 0.0, 0.0

    def add(self, x: float) -> None:
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.m2 += d * (x - self.mean)

    def std(self) -> float:
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else 0.0


# --------------------------------------------------------------------------- base
class DriftDetector(ABC):
    """Streaming detector: ``update(value) -> bool`` and ``reset()``."""

    def __init__(self, cooldown: int = 0) -> None:
        if int(cooldown) < 0:
            raise ValueError("cooldown must be >= 0")
        self.cooldown = int(cooldown)
        self.reset()

    # ----------------------------------------------------------------- API
    def update(self, value: float) -> bool:
        """Consume one sample; return ``True`` iff this sample raises an alarm.

        Non-finite samples raise ``ValueError`` (they would poison the state).
        During the cooldown that follows an alarm samples are counted but
        ignored and ``False`` is returned.
        """
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"detector input must be finite, got {value!r}")
        self.n_updates += 1
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
            return False
        if not self._update(x):
            return False
        self.n_alarms += 1
        self.last_alarm_index = self.n_updates
        self.last_severity = float(self.severity)
        self.restart()
        self._cooldown_left = self.cooldown
        return True

    def reset(self) -> None:
        """Full reset: detection state, cooldown and all counters."""
        self.n_updates = 0
        self.n_alarms = 0
        self.last_alarm_index: Optional[int] = None
        self.last_severity = 0.0
        self._cooldown_left = 0
        self.restart()

    def restart(self) -> None:
        """Forget the reference regime and statistic but keep counters/cooldown."""
        self._restart()

    # ------------------------------------------------------------ properties
    @property
    def in_cooldown(self) -> bool:
        return self._cooldown_left > 0

    @property
    def calibrated(self) -> bool:
        """The reference regime has been learned; the test is live."""
        return self._calibrated()

    @property
    @abstractmethod
    def statistic(self) -> float:
        """Current test statistic (0 when nothing is accumulated)."""

    @property
    @abstractmethod
    def severity(self) -> float:
        """``statistic / threshold``; >= 1 means alarm."""

    @abstractmethod
    def _update(self, x: float) -> bool: ...

    @abstractmethod
    def _restart(self) -> None: ...

    @abstractmethod
    def _calibrated(self) -> bool: ...

    def get_config(self) -> dict:
        return {"type": type(self).__name__, "cooldown": self.cooldown}


# ----------------------------------------------------------------- Page-Hinkley
class PageHinkleyDetector(DriftDetector):
    """Page-Hinkley test for a sustained shift of the stream mean.

    With reference mean ``mu`` (and std ``sigma`` when ``standardize``) the
    cumulative deviations are, for an upward shift::

        m_t = m_{t-1} + (z_t - delta)          z_t = (x_t - mu) / sigma
        PH_t = m_t - min_{i<=t} m_i            alarm when PH_t > threshold

    (the downward test uses ``-z_t``). ``delta`` is the magnitude of change
    tolerated as noise and ``threshold`` (``lambda`` in the literature) the
    alarm level, both in standard deviations when ``standardize=True``. A
    shift of ``s`` sigmas is detected after about ``threshold / (s - delta)``
    samples; a stationary stream gives false alarms only rarely (the average
    run length grows exponentially with ``threshold``). The reference is
    frozen after ``min_instances`` samples, so keep that reasonably large:
    the error of the reference mean acts like a small permanent shift.

    Args:
        delta: tolerated drift magnitude (noise allowance).
        threshold: alarm level for ``PH_t``.
        direction: ``"up"``, ``"down"`` or ``"both"``.
        min_instances: samples used to learn the reference mean/std (the test
            is silent until then).
        standardize: scale deviations by the reference std. If ``False`` the
            classic test is used: running mean, raw units, no calibration of
            sigma.
        min_std: lower bound for the reference std (flat signals).
        forgetting: ``<= 1``; multiplies ``m_t`` before each update to let old
            evidence fade (``1.0`` = classic PH).
        cooldown: updates ignored after an alarm.
    """

    def __init__(
        self,
        delta: float = 0.5,
        threshold: float = 15.0,
        *,
        direction: str = "up",
        min_instances: int = 100,
        standardize: bool = True,
        min_std: float = 1e-6,
        forgetting: float = 1.0,
        cooldown: int = 0,
    ) -> None:
        if delta < 0 or threshold <= 0:
            raise ValueError("delta must be >= 0 and threshold > 0")
        if min_instances < 2:
            raise ValueError("min_instances must be >= 2")
        if min_std <= 0:
            raise ValueError("min_std must be > 0")
        if not 0.0 < forgetting <= 1.0:
            raise ValueError("forgetting must be in (0, 1]")
        self.delta = float(delta)
        self.threshold = float(threshold)
        self.direction = _check_direction(direction)
        self.min_instances = int(min_instances)
        self.standardize = bool(standardize)
        self.min_std = float(min_std)
        self.forgetting = float(forgetting)
        super().__init__(cooldown)

    def _restart(self) -> None:
        self._ref = _Reference()
        self._mu = 0.0
        self._sigma = 1.0
        self._live = False
        # cumulative sums and their running minima, per direction
        self._m = {"up": 0.0, "down": 0.0}
        self._m_min = {"up": 0.0, "down": 0.0}

    def _calibrated(self) -> bool:
        return self._live

    def _update(self, x: float) -> bool:
        if self.standardize:
            if not self._live:
                self._ref.add(x)
                if self._ref.n >= self.min_instances:
                    self._mu = self._ref.mean
                    self._sigma = max(self._ref.std(), self.min_std)
                    self._live = True
                return False
            z = (x - self._mu) / self._sigma
        else:                                   # classic: running mean, raw units
            self._ref.add(x)
            if not self._live:
                self._live = self._ref.n >= self.min_instances
            if not self._live:
                return False
            z = x - self._ref.mean
        for d, sign in (("up", 1.0), ("down", -1.0)):
            if self.direction not in (d, "both"):
                continue
            self._m[d] = self.forgetting * self._m[d] + sign * z - self.delta
            self._m_min[d] = min(self._m_min[d], self._m[d])
        return self.statistic > self.threshold

    @property
    def statistic(self) -> float:
        stats = [self._m[d] - self._m_min[d] for d in ("up", "down")
                 if self.direction in (d, "both")]
        return max(stats) if self._live else 0.0

    @property
    def severity(self) -> float:
        return self.statistic / self.threshold

    def get_config(self) -> dict:
        return {**super().get_config(), "delta": self.delta, "threshold": self.threshold,
                "direction": self.direction, "min_instances": self.min_instances,
                "standardize": self.standardize, "min_std": self.min_std,
                "forgetting": self.forgetting}


# ------------------------------------------------------------- rolling z-score
class RollingZScoreDetector(DriftDetector):
    """z-test of the rolling window mean against a frozen reference regime.

    The first ``reference_size`` samples give ``mu`` and ``sigma``. Afterwards
    the mean of the last ``window`` samples is compared with ``mu``::

        z = (mean(window) - mu) / (sigma / sqrt(window))

    and an alarm is raised after ``patience`` consecutive updates with
    ``z`` beyond ``z_threshold`` in the monitored direction.
    """

    def __init__(
        self,
        window: int = 10,
        z_threshold: float = 6.0,
        *,
        direction: str = "up",
        reference_size: int = 100,
        patience: int = 2,
        min_std: float = 1e-6,
        cooldown: int = 0,
    ) -> None:
        if window < 2 or reference_size < 2 or patience < 1:
            raise ValueError("window, reference_size >= 2 and patience >= 1 required")
        if z_threshold <= 0 or min_std <= 0:
            raise ValueError("z_threshold and min_std must be > 0")
        self.window = int(window)
        self.z_threshold = float(z_threshold)
        self.direction = _check_direction(direction)
        self.reference_size = int(reference_size)
        self.patience = int(patience)
        self.min_std = float(min_std)
        super().__init__(cooldown)

    def _restart(self) -> None:
        self._ref = _Reference()
        self._mu, self._sigma = 0.0, 1.0
        self._live = False
        self._recent: deque = deque(maxlen=self.window)
        self._streak = 0

    def _calibrated(self) -> bool:
        return self._live

    def _signed_z(self) -> float:
        mean = float(np.mean(self._recent))
        return (mean - self._mu) / (self._sigma / math.sqrt(self.window))

    def _beyond(self, z: float) -> bool:
        if self.direction == "up":
            return z > self.z_threshold
        if self.direction == "down":
            return z < -self.z_threshold
        return abs(z) > self.z_threshold

    def _update(self, x: float) -> bool:
        if not self._live:
            self._ref.add(x)
            if self._ref.n >= self.reference_size:
                self._mu = self._ref.mean
                self._sigma = max(self._ref.std(), self.min_std)
                self._live = True
            return False
        self._recent.append(x)
        if len(self._recent) < self.window:
            return False
        self._streak = self._streak + 1 if self._beyond(self._signed_z()) else 0
        return self._streak >= self.patience

    @property
    def statistic(self) -> float:
        if not self._live or len(self._recent) < self.window:
            return 0.0
        z = self._signed_z()
        if self.direction == "up":
            return max(0.0, z)
        if self.direction == "down":
            return max(0.0, -z)
        return abs(z)

    @property
    def severity(self) -> float:
        return self.statistic / self.z_threshold

    def get_config(self) -> dict:
        return {**super().get_config(), "window": self.window,
                "z_threshold": self.z_threshold, "direction": self.direction,
                "reference_size": self.reference_size, "patience": self.patience,
                "min_std": self.min_std}


# ----------------------------------------------------------------------- monitor
@dataclass(frozen=True)
class SignalSpec:
    """One monitored signal: how to read it and which direction means 'worse'."""

    name: str
    direction: str                      # "up" (increase is bad) or "down"
    min_std: float                      # std floor, in the signal's unit
    extract: Callable[[float, Mapping[str, Any]], float] = field(compare=False, repr=False)

    def __post_init__(self) -> None:
        _check_direction(self.direction)


def _reward(reward: float, info: Mapping[str, Any]) -> float:
    return float(reward)


def _max_rack_temp(reward: float, info: Mapping[str, Any]) -> float:
    return float(np.max(np.asarray(info["rack_temps"], dtype=float)))


def _throttle_fraction(reward: float, info: Mapping[str, Any]) -> float:
    stats = info.get("stats")
    racks = info.get("racks") or []
    n_gpus = sum(len(r.get("temps") or []) for r in racks)
    if stats is None or not n_gpus:
        return 0.0
    return float(stats.throttled_gpus) / n_gpus


def _sla_violations(reward: float, info: Mapping[str, Any]) -> float:
    return float(info.get("sla_violations", 0.0))


#: reward drops, rack-temperature spikes, throttling and SLA (t_max) violations
DEFAULT_SIGNALS: tuple[SignalSpec, ...] = (
    SignalSpec("reward", "down", 0.05, _reward),
    SignalSpec("rack_temp", "up", 0.5, _max_rack_temp),
    SignalSpec("throttle", "up", 0.02, _throttle_fraction),
    SignalSpec("sla_violations", "up", 0.05, _sla_violations),
)


@dataclass(frozen=True)
class MonitorConfig:
    """Settings of :class:`DriftMonitor`.

    Attributes:
        detector: ``"page_hinkley"`` or ``"zscore"``.
        block_size: environment steps averaged into one detector sample.
        warmup_steps: steps at the start of each episode that are ignored (the
            racks start cold, so the first steps are not representative).
        reference_blocks: blocks used to learn the reference regime (90 blocks
            of 10 steps span several episodes, so ordinary episode-to-episode
            variation is part of the reference).
        delta, threshold: Page-Hinkley parameters (std units); for ``"zscore"``
            ``threshold`` is the z threshold.
        cooldown_steps: after an alarm the whole monitor stays silent and
            re-learns its reference for this many steps.
    """

    detector: str = "page_hinkley"
    block_size: int = 10
    warmup_steps: int = 30
    reference_blocks: int = 90
    delta: float = 2.0
    threshold: float = 20.0
    cooldown_steps: int = 1000

    def __post_init__(self) -> None:
        if self.detector not in ("page_hinkley", "zscore"):
            raise ValueError("detector must be 'page_hinkley' or 'zscore'")
        if self.block_size < 1 or self.warmup_steps < 0 or self.reference_blocks < 2:
            raise ValueError("block_size >= 1, warmup_steps >= 0, reference_blocks >= 2 required")
        if self.cooldown_steps < 0:
            raise ValueError("cooldown_steps must be >= 0")


class DriftMonitor:
    """Multi-signal drift monitor for an F1 ``(reward, info)`` stream.

    ``update(reward, info) -> bool`` is called once per environment step with
    the reward and the ``info`` of the transition just taken. Samples are
    averaged into blocks of ``block_size`` steps (never across an episode
    boundary) and each block mean is passed to one detector per signal.

    When any signal alarms, :attr:`last_alarm` records which one and how
    severe it was, every detector re-learns its reference from the new regime,
    and the monitor stays silent for ``cooldown_steps``.
    """

    def __init__(
        self,
        config: Optional[MonitorConfig] = None,
        signals: Sequence[SignalSpec] = DEFAULT_SIGNALS,
    ) -> None:
        if not signals:
            raise ValueError("at least one signal is required")
        self.config = config or MonitorConfig()
        self.signals = tuple(signals)
        self._detectors = {s.name: self._make_detector(s) for s in self.signals}
        self.reset()

    def _make_detector(self, spec: SignalSpec) -> DriftDetector:
        c = self.config
        if c.detector == "page_hinkley":
            return PageHinkleyDetector(c.delta, c.threshold, direction=spec.direction,
                                       min_instances=c.reference_blocks, min_std=spec.min_std)
        return RollingZScoreDetector(window=10, z_threshold=c.threshold,
                                     direction=spec.direction,
                                     reference_size=c.reference_blocks, min_std=spec.min_std)

    # ------------------------------------------------------------------ API
    def reset(self) -> None:
        """Forget everything: detectors, buffers, cooldown, alarm history."""
        for det in self._detectors.values():
            det.reset()
        self.n_steps = 0
        self.alarms: list[dict] = []
        self.last_alarm: Optional[dict] = None
        self._cooldown_left = 0
        self._prev_step_index: Optional[int] = None
        self._clear_block()

    def begin_episode(self) -> None:
        """Mark an episode boundary (drops a partial block)."""
        self._prev_step_index = None
        self._clear_block()

    def _clear_block(self) -> None:
        self._block_n = 0
        self._block_sum = {s.name: 0.0 for s in self.signals}

    @property
    def n_alarms(self) -> int:
        return len(self.alarms)

    @property
    def calibrated(self) -> bool:
        return all(d.calibrated for d in self._detectors.values())

    def severity(self) -> dict[str, float]:
        """Current ``statistic / threshold`` of every signal."""
        return {name: float(d.severity) for name, d in self._detectors.items()}

    def update(self, reward: float, info: Mapping[str, Any]) -> bool:
        """Feed one transition; ``True`` iff this step raises a drift alarm."""
        self.n_steps += 1
        if self._cooldown_left > 0:
            self._cooldown_left -= 1
        idx = info.get("step_index", info.get("t"))
        if idx is not None:
            idx = int(idx)
            if self._prev_step_index is not None and idx <= self._prev_step_index:
                self._clear_block()                 # a new episode started
            self._prev_step_index = idx
            if idx <= self.config.warmup_steps:
                return False
        for spec in self.signals:
            self._block_sum[spec.name] += spec.extract(reward, info)
        self._block_n += 1
        if self._block_n < self.config.block_size:
            return False
        means = {k: v / self._block_n for k, v in self._block_sum.items()}
        self._clear_block()
        if self._cooldown_left > 0:
            return False
        fired = [(name, det) for name, det in self._detectors.items()
                 if det.update(means[name])]
        if not fired:
            return False
        name, det = max(fired, key=lambda nd: nd[1].last_severity)
        self.last_alarm = {
            "step": self.n_steps,
            "episode_step": idx,
            "signal": name,
            "severity": float(det.last_severity),
            "signals": sorted(n for n, _ in fired),
        }
        self.alarms.append(self.last_alarm)
        for d in self._detectors.values():
            d.restart()
        self._cooldown_left = self.config.cooldown_steps
        return True

    def get_config(self) -> dict:
        return {"monitor": self.config.__dict__.copy(),
                "signals": [s.name for s in self.signals]}


__all__ = [
    "DEFAULT_SIGNALS",
    "DriftDetector",
    "DriftMonitor",
    "MonitorConfig",
    "PageHinkleyDetector",
    "RollingZScoreDetector",
    "SignalSpec",
]
