"""Mid-run non-stationary drift for ``ThermalGPUEnv`` (Feature 5, Bonus 3).

:class:`DriftInjector` is a Gymnasium wrapper that, at a configured moment,
perturbs the running environment through F1's public ``inject_drift`` hook --
no F1 file is modified::

    env, _ = make_env("configs/f2_benchmark.yaml")
    env = DriftInjector(env, make_drift_config("combined", trigger_episode=8,
                                               trigger_step=120))
    obs, info = env.reset(seed=0)
    ...
    info["drift_triggered"], info["drift_step"], info["drift"]   # telemetry

Drift components (the Bonus 3 scenario is all three at once)
------------------------------------------------------------
``rack_fault``
    A *permanent* cooling fault: one rack's cooling efficiency drops from
    100 % to ``cooling_efficiency`` (0.45 by default, F1's rack-fault value).
``heatwave``
    A *sustained* ambient temperature increase of ``ambient_delta`` deg C,
    optionally ramped in over ``heatwave_ramp_steps`` steps.
``workload_shift``
    A heavier multi-GPU workload. F1 jobs occupy a single GPU, so a 4-GPU
    gang job is modelled as four co-arriving GPU-jobs: ``heavy_job_rate``
    extra 4-GPU-equivalent jobs per step are added through F1's
    ``load_spike_rate`` (``heavy_job_rate * gpus_per_heavy_job`` single-GPU
    jobs per step, durations as configured for F1 spike jobs).

``ThermalGPUEnv.reset()`` clears injected drift, so with
``persist_across_resets=True`` (default) the injector re-applies the drift
after every reset once it has triggered: the regime change is permanent for
the rest of the run, across episode boundaries.

Trigger time
------------
By ``(trigger_episode, trigger_step)`` (episodes are counted from 0 over the
wrapper's lifetime, steps from 0 within an episode), or by
``trigger_global_step`` (steps over all episodes). The drift is applied
*before* the action at the trigger step is executed, so that step is the first
one affected. ``drift_step`` is the global step count at injection
(``-1`` until triggered).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Optional

import gymnasium as gym
import numpy as np

SCENARIOS = ("rack_fault", "heatwave", "workload_shift", "combined")
NEUTRAL_DRIFT = {"ambient_offset": 0.0, "cooling_efficiency": 1.0, "load_spike_rate": 0.0}


@dataclass(frozen=True)
class DriftConfig:
    """What drifts and when. A component with its magnitude at the neutral
    value (``rack=None``, ``ambient_delta=0``, ``heavy_job_rate=0``) is off."""

    # --- when
    trigger_episode: int = 0
    trigger_step: int = 0
    trigger_global_step: Optional[int] = None
    # --- what
    rack: Optional[int] = 1                  # rack whose cooling degrades (None = off)
    cooling_efficiency: float = 0.45         # its new efficiency (was 1.0)
    ambient_delta: float = 8.0               # deg C added to the room (0 = off)
    heatwave_ramp_steps: int = 0             # 0 = sudden, else linear ramp length
    heavy_job_rate: float = 0.0              # extra 4-GPU-equivalent jobs per step
    gpus_per_heavy_job: int = 4
    # --- behaviour
    persist_across_resets: bool = True
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.trigger_episode < 0 or self.trigger_step < 0:
            raise ValueError("trigger_episode and trigger_step must be >= 0")
        if self.trigger_global_step is not None and self.trigger_global_step < 0:
            raise ValueError("trigger_global_step must be >= 0")
        if self.rack is not None and (isinstance(self.rack, bool) or self.rack < 0):
            raise ValueError("rack must be a non-negative rack index or None")
        if not 0.0 <= self.cooling_efficiency <= 1.0:
            raise ValueError("cooling_efficiency must be in [0, 1]")
        if not math.isfinite(self.ambient_delta):
            raise ValueError("ambient_delta must be finite")
        if self.heatwave_ramp_steps < 0:
            raise ValueError("heatwave_ramp_steps must be >= 0")
        if not (math.isfinite(self.heavy_job_rate) and self.heavy_job_rate >= 0):
            raise ValueError("heavy_job_rate must be finite and >= 0")
        if self.gpus_per_heavy_job < 1:
            raise ValueError("gpus_per_heavy_job must be >= 1")

    @property
    def components(self) -> tuple[str, ...]:
        out = []
        if self.rack is not None and self.cooling_efficiency < 1.0:
            out.append("rack_fault")
        if self.ambient_delta != 0.0:
            out.append("heatwave")
        if self.heavy_job_rate > 0.0:
            out.append("workload_shift")
        return tuple(out)

    @property
    def load_spike_rate(self) -> float:
        return self.heavy_job_rate * self.gpus_per_heavy_job


def make_drift_config(scenario: str = "combined", **overrides: Any) -> DriftConfig:
    """Preset drift scenarios; ``overrides`` replace any :class:`DriftConfig` field.

    ``rack_fault``     Rack 1 cooling 100 % -> 45 %.
    ``heatwave``       Room +8 deg C.
    ``workload_shift`` +0.05 4-GPU-equivalent jobs per step.
    ``combined``       All three (the Bonus 3 scenario).
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose from {SCENARIOS}")
    off = {"rack": None, "ambient_delta": 0.0, "heavy_job_rate": 0.0}
    presets = {
        "rack_fault": {**off, "rack": 1},
        "heatwave": {**off, "ambient_delta": 8.0},
        "workload_shift": {**off, "heavy_job_rate": 0.05},
        "combined": {"rack": 1, "ambient_delta": 8.0, "heavy_job_rate": 0.05},
    }
    return DriftConfig(**{**presets[scenario], "name": scenario, **overrides})


class DriftInjector(gym.Wrapper):
    """Wrap a ``ThermalGPUEnv`` and inject a :class:`DriftConfig` mid-run.

    The wrapper exposes the same surface as the wrapped env (attribute access
    is forwarded), so agents, the F2 masking helpers and the GUI can use it in
    place of the bare env. ``info`` gains ``drift_triggered`` (bool),
    ``drift_step`` (int, -1 before the trigger) and ``drift`` (metadata dict).

    Args:
        env: a ``ThermalGPUEnv`` (or a wrapper around one).
        config: the drift to inject (default: the combined scenario at episode 0,
            step 0).
        seed: used as the reset seed when ``reset()`` is first called without
            one, so a bare ``DriftInjector(env, seed=3)`` run is reproducible.
    """

    def __init__(self, env: gym.Env, config: Optional[DriftConfig] = None, *,
                 seed: Optional[int] = 0) -> None:
        super().__init__(env)
        self.config = config or make_drift_config("combined")
        self.seed = seed
        base = self.env.unwrapped
        if not hasattr(base, "inject_drift"):
            raise TypeError("DriftInjector needs an env with inject_drift() (ThermalGPUEnv)")
        self._base = base
        n = int(base.cfg.n_racks)
        if self.config.rack is not None and self.config.rack >= n:
            raise ValueError(f"drift rack {self.config.rack} out of range for {n} racks")
        self._first_reset = True
        self.rearm()

    # ----------------------------------------------------------- attribute proxy
    def __getattr__(self, name: str) -> Any:
        # Only called when normal lookup fails: forward public attributes
        # (n_targets, queue, cfg, discrete_state_sizes, ...) to the wrapped env.
        if name.startswith("_") or name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    # --------------------------------------------------------------- schedule
    def rearm(self) -> None:
        """Forget the schedule: counters back to zero, drift off, trigger re-armed.

        Also removes drift currently applied to the wrapped env, so the next
        episode (and the trigger) start from a clean slate.
        """
        self.drift_triggered: bool = False
        self.drift_step: int = -1                  # global step count at injection
        self.drift_episode: int = -1
        self.drift_step_in_episode: int = -1
        self.episode: int = -1                     # index of the current episode
        self.episode_step: int = 0
        self.global_step: int = 0
        self._applied: dict[str, Any] = {}
        self._ramp_done = False
        self.clear_drift()

    def clear_drift(self) -> None:
        """Remove injected drift from the wrapped env right now.

        Does not re-arm: if the drift had triggered it is applied again after
        the next ``reset()`` (``persist_across_resets``). Use :meth:`rearm` to
        start over.
        """
        self._base.inject_drift(dict(NEUTRAL_DRIFT))
        self._applied = {}

    def trigger_now(self) -> None:
        """Inject the drift immediately (GUI 'drift' toggle, manual experiments)."""
        if not self.drift_triggered:
            self._trigger()

    def _due(self) -> bool:
        c = self.config
        if c.trigger_global_step is not None:
            return self.global_step >= c.trigger_global_step
        return (self.episode, self.episode_step) >= (c.trigger_episode, c.trigger_step)

    def _ramp_fraction(self) -> float:
        ramp = self.config.heatwave_ramp_steps
        if ramp <= 0 or not self.drift_triggered:
            return 1.0
        return min(1.0, (self.global_step - self.drift_step + 1) / ramp)

    def _apply(self) -> None:
        """Push the current drift state into the wrapped env."""
        c = self.config
        spec: dict[str, Any] = {}
        if "rack_fault" in c.components:
            if abs(c.cooling_efficiency - self._base.RACK_FAULT_EFFICIENCY) < 1e-12:
                spec["rack_fault"] = int(c.rack)
            else:                                   # custom efficiency: one value per rack
                n = int(self._base.cfg.n_racks)
                vec = [1.0] * n
                vec[int(c.rack)] = float(c.cooling_efficiency)
                spec["cooling_efficiency"] = vec
        frac = self._ramp_fraction()
        self._ramp_done = frac >= 1.0
        if "heatwave" in c.components:
            spec["ambient_heatwave"] = float(c.ambient_delta) * frac
        if "workload_shift" in c.components:
            spec["load_spike_rate"] = float(c.load_spike_rate)
        if spec:
            self._base.inject_drift(spec)
        self._applied = spec

    def _trigger(self) -> None:
        self.drift_triggered = True
        self.drift_step = self.global_step
        self.drift_episode = self.episode
        self.drift_step_in_episode = self.episode_step
        self._apply()

    # --------------------------------------------------------------- telemetry
    def drift_metadata(self) -> dict:
        """Metadata describing the drift (also in every ``info['drift']``)."""
        c = self.config
        return {
            "scenario": c.name,
            "components": list(c.components),
            "triggered": self.drift_triggered,
            "drift_step": self.drift_step,
            "drift_episode": self.drift_episode,
            "drift_step_in_episode": self.drift_step_in_episode,
            "trigger_episode": c.trigger_episode,
            "trigger_step": c.trigger_step,
            "trigger_global_step": c.trigger_global_step,
            "rack": c.rack,
            "cooling_efficiency": c.cooling_efficiency,
            "ambient_delta": c.ambient_delta,
            "heatwave_ramp_steps": c.heatwave_ramp_steps,
            "heavy_job_rate": c.heavy_job_rate,
            "gpus_per_heavy_job": c.gpus_per_heavy_job,
            "applied": {k: (list(v) if isinstance(v, (list, tuple)) else v)
                        for k, v in self._applied.items()},
        }

    def _augment(self, info: dict) -> dict:
        info["drift_triggered"] = self.drift_triggered
        info["drift_step"] = self.drift_step
        info["drift"] = self.drift_metadata()
        return info

    # --------------------------------------------------------------- gym API
    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is None and self._first_reset and self.seed is not None:
            seed = int(self.seed)
        self._first_reset = False
        self.episode += 1
        self.episode_step = 0
        obs, info = self.env.reset(seed=seed, options=options)   # F1 clears its drift here
        if self.drift_triggered and self.config.persist_across_resets:
            self._apply()
        elif not self.drift_triggered and self._due():
            self._trigger()
        if self.drift_triggered:                                  # refresh stale telemetry
            info["conditions"] = dict(self._base.conditions)
        return obs, self._augment(info)

    def _before_step(self) -> None:
        if not self.drift_triggered and self._due():
            self._trigger()
        elif self.drift_triggered and not self._ramp_done:
            self._apply()                                         # advance the heatwave ramp

    def _after_step(self, result):
        obs, reward, terminated, truncated, info = result
        self.global_step += 1
        self.episode_step += 1
        return obs, reward, terminated, truncated, self._augment(info)

    def step(self, action):
        self._before_step()
        return self._after_step(self.env.step(action))

    # ------------------------------------------------- ThermalEnvContract members
    # Explicit (not only via __getattr__) so ``isinstance(env, ThermalEnvContract)``
    # holds: Python 3.12 checks protocol members statically.
    @property
    def discrete_state_sizes(self) -> tuple[int, ...]:
        return self._base.discrete_state_sizes

    @property
    def n_discrete_states(self) -> int:
        return self._base.n_discrete_states

    def discrete_state(self) -> tuple[int, ...]:
        return self._base.discrete_state()

    def discrete_state_index(self) -> int:
        return self._base.discrete_state_index()

    def apply_cooling(self, cooling_idx) -> None:
        self._base.apply_cooling(cooling_idx)

    def place_job(self, target: int) -> bool:
        return self._base.place_job(target)

    def advance(self, invalid: bool = False):
        """Physics step for HRL-style callers (``apply_cooling`` + ``place_job`` + ``advance``)."""
        self._before_step()
        return self._after_step(self._base.advance(invalid=invalid))

    def rack_view(self, rack_id: int) -> dict:
        return self._base.rack_view(rack_id)

    def set_ambient(self, temp: float) -> None:
        self._base.set_ambient(temp)

    def get_state_snapshot(self):
        return self._base.get_state_snapshot()

    def get_render_state(self) -> dict:
        """F1's render state plus the drift status (for the GUI)."""
        state = dict(self._base.get_render_state())
        state["drift_triggered"] = self.drift_triggered
        state["drift_step"] = self.drift_step
        return state

    def get_config_dict(self) -> dict:
        return asdict(self.config)


__all__ = [
    "NEUTRAL_DRIFT",
    "SCENARIOS",
    "DriftConfig",
    "DriftInjector",
    "make_drift_config",
]
