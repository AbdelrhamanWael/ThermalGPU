"""Jobs and workloads fed into the environment (Tasks 1.2 and 1.5).

Any object with ``reset(rng)``, ``arrivals(step) -> list[Job]`` and
``exhausted(step) -> bool`` can be used as a workload:

* ``SyntheticWorkload``: Poisson arrivals, for quick experiments and tests.
* ``TraceWorkload``: replays the preprocessed Alibaba trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Protocol

import numpy as np


@dataclass
class Job:
    job_id: int
    submit_step: int
    duration: int                 # work in steps at full speed
    utilization: float = 1.0      # GPU utilization while running, (0, 1]
    source_id: Optional[str] = None   # e.g. Alibaba job_name for trace jobs
    remaining: float = field(init=False)
    start_step: Optional[int] = field(default=None, init=False)
    finish_step: Optional[int] = field(default=None, init=False)
    gpu_id: Optional[int] = field(default=None, init=False)
    restarts: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.duration < 1:
            raise ValueError("duration must be >= 1 step")
        if not 0.0 < self.utilization <= 1.0:
            raise ValueError("utilization must be in (0, 1]")
        self.remaining = float(self.duration)


class Workload(Protocol):
    def reset(self, rng: np.random.Generator) -> None: ...
    def arrivals(self, step: int) -> list[Job]: ...
    def exhausted(self, step: int) -> bool: ...


class SyntheticWorkload:
    """Poisson arrivals (``arrival_rate`` jobs/step), geometric durations."""

    def __init__(
        self,
        arrival_rate: float = 0.5,        # mean jobs per step
        mean_duration: float = 30.0,      # steps
        util_range: tuple[float, float] = (0.6, 1.0),
    ) -> None:
        if arrival_rate < 0 or mean_duration < 1:
            raise ValueError("arrival_rate >= 0 and mean_duration >= 1 required")
        lo, hi = util_range
        if not 0.0 < lo <= hi <= 1.0:
            raise ValueError("util_range must satisfy 0 < lo <= hi <= 1")
        self.arrival_rate = arrival_rate
        self.mean_duration = mean_duration
        self.util_range = util_range
        self._rng = np.random.default_rng(0)
        self._next_id = 0

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._next_id = 0

    def arrivals(self, step: int) -> list[Job]:
        jobs = []
        for _ in range(int(self._rng.poisson(self.arrival_rate))):
            dur = int(self._rng.geometric(1.0 / self.mean_duration))
            util = float(self._rng.uniform(*self.util_range))
            jobs.append(Job(self._next_id, step, max(1, dur), util))
            self._next_id += 1
        return jobs

    def exhausted(self, step: int) -> bool:
        return False


class TraceWorkload:
    """Replay preprocessed trace jobs (output of ``src.data.load_jobs``).

    Mapping trace jobs to simulator jobs
    * ``gpu_request <= 1``: one job with utilization = gpu_request
      (Alibaba's fractional GPUs, e.g. 0.5 = half a GPU).
    * ``gpu_request > 1``: split into ceil(gpu_request) single-GPU jobs that
      share the request equally. Gang scheduling is not modelled.
    Parameters
    * ``keep_prob``: keep each trace job with this probability (thinning). The
      real cluster has ~6,500 GPUs; ours has tens, so use e.g. 0.005.
    * ``random_start``: begin each episode at a random step of the trace
      (seeded via ``reset(rng)``) so episodes see different days.
    * ``window``: number of trace steps an episode may use (for random_start
      offsets and for ``exhausted``); default = whole trace.
    * ``min_util``: floor for tiny fractional requests.
    """

    REQUIRED = ("job_id", "submit_step", "duration_steps", "gpu_request")

    def __init__(
        self,
        jobs,                                   # pandas DataFrame
        keep_prob: float = 1.0,
        random_start: bool = False,
        window: Optional[int] = None,
        min_util: float = 0.05,
    ) -> None:
        missing = [c for c in self.REQUIRED if c not in jobs.columns]
        if missing:
            raise ValueError(f"trace jobs missing columns: {missing}")
        if not 0.0 < keep_prob <= 1.0:
            raise ValueError("keep_prob must be in (0, 1]")
        if not 0.0 < min_util <= 1.0:
            raise ValueError("min_util must be in (0, 1]")
        df = jobs.sort_values(["submit_step", "job_id"], kind="stable")
        df = df[df["gpu_request"] > 0]
        self._rows = list(zip(
            df["submit_step"].astype(int), df["duration_steps"].astype(int),
            df["gpu_request"].astype(float), df["job_id"].astype(str),
        ))
        self._steps = np.array([r[0] for r in self._rows], dtype=np.int64)
        self.keep_prob = keep_prob
        self.random_start = random_start
        self.min_util = min_util
        last = int(self._steps[-1]) if len(self._steps) else 0
        self.window = window if window is not None else last + 1
        self._rng = np.random.default_rng(0)
        self.offset = 0
        self._ptr = 0
        self._next_id = 0

    @property
    def n_trace_jobs(self) -> int:
        return len(self._rows)

    def reset(self, rng: np.random.Generator) -> None:
        self._rng = rng
        self._next_id = 0
        last = int(self._steps[-1]) if len(self._steps) else 0
        if self.random_start and last + 1 > self.window:
            self.offset = int(rng.integers(0, last + 2 - self.window))
        else:
            self.offset = 0
        self._ptr = int(np.searchsorted(self._steps, self.offset, side="left"))

    def _expand(self, step: int, duration: int, gpu: float, source: str) -> list[Job]:
        k = max(1, math.ceil(gpu - 1e-9))
        util = max(self.min_util, min(1.0, gpu / k))
        jobs = []
        for _ in range(k):
            jobs.append(Job(self._next_id, step, duration, util, source_id=source))
            self._next_id += 1
        return jobs

    def arrivals(self, step: int) -> list[Job]:
        target = self.offset + step
        out: list[Job] = []
        n = len(self._rows)
        while self._ptr < n and self._steps[self._ptr] <= target:
            s, dur, gpu, src = self._rows[self._ptr]
            self._ptr += 1
            if s < target:       # only happens if arrivals() skipped steps
                continue
            if self.keep_prob < 1.0 and self._rng.random() >= self.keep_prob:
                continue
            out.extend(self._expand(step, dur, gpu, src))
        return out

    def exhausted(self, step: int) -> bool:
        return self._ptr >= len(self._rows) or step >= self.window
