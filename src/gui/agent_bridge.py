"""Bridge between the official F1 ``ThermalGPUEnv``, the F2 agents, the F4
Semi-MDP HRL checkpoints and the F6 GUI.

Two pieces live here:

* :class:`EnvBridge` -- adapts ``ThermalGPUEnv`` to the flat snapshot/step
  contract the floorplan GUI was designed around, including the voice cooling
  override channel.
* :class:`HRLAgent` -- wraps ``HighLevelManager`` + ``LowLevelExecutor`` +
  ``SemiMDPWrapper`` into the shared ``AgentContract`` surface so the GUI can
  hot-swap it with the F2 agents. Trained checkpoints are loaded from
  ``models/hrl_manager.npy`` / ``models/hrl_executor.npy`` when present.
* :func:`build_agent_registry` -- collects every runnable agent: F1 baselines
  (via ``as_agent``), F2 tabular/ensemble agents (via ``build_agents``) and the
  F4 HRL agent.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from src.env import EnvConfig, ThermalGPUEnv
from src.hrl.high_level_manager import HighLevelManager, OperatingMode
from src.hrl.low_level_executor import LowLevelExecutor
from src.hrl.semi_mdp_wrapper import SemiMDPWrapper

# GPU occupancy codes used by the floorplan renderer.
GPU_FREE, GPU_RUNNING, GPU_THROTTLED, GPU_OFFLINE = 0, 1, 2, 3

# Voice cooling override lasts this many env steps (matches the prototype).
DEFAULT_OVERRIDE_STEPS = 20


class EnvBridge:
    """Thin adapter over the official ``ThermalGPUEnv`` for the GUI.

    ``step`` has the same signature as ``env.step``; the only addition is that
    a voice-requested cooling override (set via :meth:`start_cooling_override`)
    replaces the cooling dimensions of the action for a fixed number of steps.
    """

    def __init__(self, env: Optional[ThermalGPUEnv] = None,
                 config: Optional[EnvConfig] = None,
                 seed: Optional[int] = None) -> None:
        self.env = env if env is not None else ThermalGPUEnv(config or EnvConfig())
        self.last_info: dict[str, Any] = {}
        self.cooling_override: Optional[int] = None
        self.cooling_override_steps = 0
        self.total_reward = 0.0
        if seed is not None:
            self.reset(seed=seed)

    # ------------------------------------------------------------- episode
    def reset(self, seed: Optional[int] = None):
        obs, info = self.env.reset(seed=seed)
        self.last_info = dict(info)
        self.total_reward = 0.0
        self.cooling_override = None
        self.cooling_override_steps = 0
        return obs, info

    def step(self, action):
        """One official env step; returns ``(obs, reward, terminated,
        truncated, info)`` exactly like ``env.step``."""
        action = np.asarray(action, dtype=np.int64).copy()
        if self.cooling_override is not None and self.cooling_override_steps > 0:
            action[1:] = int(self.cooling_override)
            self.cooling_override_steps -= 1
            if self.cooling_override_steps <= 0:
                self.cooling_override = None
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.last_info = dict(info)
        self.total_reward += float(reward)
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------- voice override
    def start_cooling_override(self, level_index: int,
                               steps: int = DEFAULT_OVERRIDE_STEPS) -> None:
        """Force ``level_index`` (into ``env.cfg.cooling_levels``) for ``steps``
        primitive steps. ``None``-safe: callers may pass any valid index."""
        n_levels = len(self.env.cfg.cooling_levels)
        idx = int(level_index)
        if not 0 <= idx < n_levels:
            raise ValueError(f"cooling level index {idx} out of range [0, {n_levels})")
        self.cooling_override = idx
        self.cooling_override_steps = int(steps)

    # ------------------------------------------------------------- snapshot
    def snapshot(self) -> dict[str, Any]:
        """Flat dict the GUI renders: per-rack temps/occupancy/cooling, queue,
        SLA counters, energy and tariff-ish flags."""
        env, cfg, info = self.env, self.env.cfg, self.last_info
        racks = [env.rack_view(i) for i in range(cfg.n_racks)]
        gpu_occupancy = []
        for rack in env.dc.racks:
            row = []
            for g in rack.gpus:
                if g.offline:
                    row.append(GPU_OFFLINE)
                elif g.throttled:
                    row.append(GPU_THROTTLED)
                elif g.job_id is not None:
                    row.append(GPU_RUNNING)
                else:
                    row.append(GPU_FREE)
            gpu_occupancy.append(row)

        completed = len(env.completed)
        dropped = env.jobs_dropped
        finished = completed + dropped
        conditions = info.get("conditions", {}) or {}
        tariff = ("Peak" if conditions.get("tariff_is_peak")
                  else "Off-Peak" if "tariff_is_peak" in conditions else "n/a")
        return {
            "step": int(env.t),
            "max_steps": int(cfg.max_steps),
            "rack_temps": [float(max(g.temp for g in r.gpus)) for r in env.dc.racks],
            "rack_utils": [float(sum(g.utilization for g in r.gpus) / max(1, len(r.gpus)))
                           for r in env.dc.racks],
            "gpu_occupancy": gpu_occupancy,
            "cooling_levels": [float(r.cooling_level) for r in env.dc.racks],
            "cooling_efficiency": [float(r.cooling_efficiency) for r in env.dc.racks],
            "cooling_levels_cfg": list(cfg.cooling_levels),
            "queue_len": len(env.queue),
            "running": len(env.running),
            "jobs_completed": completed,
            "jobs_dropped": dropped,
            "sla_rate": float(completed / finished) if finished else 1.0,
            "total_reward": float(self.total_reward),
            "total_energy_kwh": float(info.get("total_energy_kwh", env.dc.total_energy / 3.6e6)),
            "pue": float(env.dc.pue),
            "total_violations": int(env.dc.total_violations),
            "throttled_gpus": int(sum(g.throttled and not g.offline for g in env.dc.gpus)),
            "offline_gpus": int(sum(g.offline for g in env.dc.gpus)),
            "tariff": tariff,
            "ambient_temp": float(env.dc.ambient_temp),
            "cooling_override": (None if self.cooling_override is None
                                 else int(self.cooling_override)),
        }


# --------------------------------------------------------------------- F4 HRL
class HRLAgent:
    """``AgentContract``-compatible wrapper around the trained F4 Semi-MDP HRL.

    Loads ``models/hrl_manager.npy`` and ``models/hrl_executor.npy`` when they
    exist; otherwise starts from scratch. ``explore=False`` makes both levels
    greedy, matching the evaluation protocol.

    The option loop mirrors ``SemiMDPWrapper.step_option`` but yields one
    primitive action per ``select_action`` call so the GUI (and the voice
    cooling override) can interleave between steps. ``update`` performs the
    per-step executor update, accumulates the discounted option reward and
    commits the Semi-MDP manager update when the option ends (duration cap,
    episode end, or the ECO thermal early-stop).
    """

    name = "hrl_f4_semi_mdp"
    agent_type = "hrl"

    def __init__(self, env: ThermalGPUEnv, model_dir: str | Path = "models",
                 max_option_duration: int = 20, gamma: float = 0.99,
                 explore: bool = False, seed: int = 100,
                 thermal_safety_threshold: float = 85.0) -> None:
        self.env = env
        self.gamma = float(gamma)
        self.max_option_duration = int(max_option_duration)
        self.explore = bool(explore)
        self.seed = int(seed)
        self.thermal_safety_threshold = float(thermal_safety_threshold)
        self.manager = HighLevelManager(gamma=gamma, option_horizon=max_option_duration,
                                        seed=seed)
        self.executor = LowLevelExecutor(gamma=gamma, seed=seed)
        self.wrapper = SemiMDPWrapper(env, gamma=gamma,
                                      thermal_safety_threshold=thermal_safety_threshold)
        self._load_checkpoints(Path(model_dir))
        self._reset_option()

    # ------------------------------------------------------------ checkpoints
    def _load_checkpoints(self, directory: Path) -> None:
        manager_path = directory / "hrl_manager.npy"
        executor_path = directory / "hrl_executor.npy"
        if manager_path.exists():
            self.manager.load(manager_path)
        if executor_path.exists():
            self.executor.load(executor_path)
            # trained tables may have a wider action axis; keep it
        self.checkpoints_loaded = manager_path.exists() and executor_path.exists()

    # ------------------------------------------------------------- option FSM
    def _reset_option(self) -> None:
        self._macro_state: Optional[int] = None
        self._option: Optional[OperatingMode] = None
        self._steps_left = 0
        self._tau = 0
        self._r_option = 0.0
        self._ll_state: Optional[int] = None
        self._pending: Optional[tuple] = None
        self.wrapper.active_mode = None
        self.wrapper.steps_remaining_in_option = 0

    def reset(self, seed: Optional[int] = None) -> None:
        """Episode-boundary hook; does not touch the env itself."""
        self._reset_option()

    def _encode_state(self) -> int:
        return SemiMDPWrapper.encode_discrete_state(
            self.env.discrete_state(), self.env.cfg.n_racks)

    def _begin_option(self, info: Mapping[str, Any]) -> None:
        if self._macro_state is None:
            self._macro_state = self.manager.discretize_macro_state(info)
        option = OperatingMode(self.manager.select_option(
            self._macro_state, explore=self.explore))
        self._option = option
        self.executor.set_mode(option)
        self._steps_left = self.max_option_duration
        self._tau = 0
        self._r_option = 0.0
        self._ll_state = self._encode_state()
        self.wrapper.active_mode = option
        self.wrapper.steps_remaining_in_option = self._steps_left

    def _cooling_list(self, cooling, n_dims: int) -> list[int]:
        vals = list(cooling) if isinstance(cooling, (list, tuple, np.ndarray)) else [cooling]
        vals = [int(v) for v in vals]
        if not vals:
            vals = [0]
        return (vals * n_dims)[:n_dims] if len(vals) == 1 else (vals + [vals[-1]] * n_dims)[:n_dims]

    # -------------------------------------------------------------- contract
    def select_action(self, obs: np.ndarray, info: Optional[Mapping[str, Any]] = None,
                      explore: Optional[bool] = None) -> np.ndarray:
        info = dict(info or {})
        if self._option is None or self._steps_left <= 0:
            self._begin_option(info)
        assert self._option is not None and self._ll_state is not None

        mask = self.wrapper.get_action_mask()
        ex = self.explore if explore is None else bool(explore)
        action = int(self.executor.select_action(
            self._ll_state, mask, explore=ex, mode=self._option))
        cooling = self.executor.select_cooling_action(info, mode=self._option, env=self.env)
        n_cool_dims = len(self.env.action_space.nvec) - 1
        cool = self._cooling_list(cooling, n_cool_dims)
        full = np.array([action, *cool], dtype=np.int64)
        self._pending = (self._ll_state, action, self._option,
                         int(np.max(cool)) if cool else 0)
        return full

    def update(self, obs: np.ndarray, action: np.ndarray, reward: float,
               next_obs: np.ndarray, terminated: bool, truncated: bool,
               info: Optional[Mapping[str, Any]] = None) -> dict:
        info = dict(info or {})
        if self._pending is None or self._option is None:
            return {}
        s, a, mode, cool_scalar = self._pending
        done = bool(terminated or truncated)
        next_ll = self._encode_state()
        next_mask = None if done else self.wrapper.get_action_mask()

        self.executor.update(
            state=s, action=a, reward=float(reward), next_state=next_ll,
            done=done, next_action_mask=next_mask, mode=mode, info=info,
            cooling_action=cool_scalar)

        # Semi-MDP bookkeeping: discounted option reward over tau primitive steps
        self._r_option += (self.gamma ** self._tau) * float(reward)
        self._tau += 1
        self._steps_left -= 1
        self.wrapper.steps_remaining_in_option = max(0, self._steps_left)

        temps = np.asarray(info.get("rack_temps", []), dtype=float)
        eco_hot = (mode == OperatingMode.ECO_POWER_CAP and temps.size
                   and float(np.max(temps)) >= self.thermal_safety_threshold)
        option_done = self._steps_left <= 0 or done or eco_hot
        metrics = {"hrl_option": mode.name, "hrl_tau": self._tau}
        if option_done:
            next_macro = self.manager.discretize_macro_state(info)
            self.manager.update(
                macro_state=self._macro_state, option=int(mode),
                r_option=self._r_option, next_macro_state=next_macro,
                tau=max(1, self._tau), done=done)
            self._macro_state = next_macro
            self._reset_option()
        return metrics

    def get_status_metadata(self) -> dict[str, Any]:
        """Same keys the F6 HUD expects, plus manager-side extras."""
        meta = dict(self.wrapper.get_status_metadata())
        meta.update({
            "agent": self.name,
            "checkpoints_loaded": bool(self.checkpoints_loaded),
            "manager_epsilon": float(self.manager.epsilon),
            "executor_epsilon": float(self.executor.epsilon),
            "total_manager_updates": int(self.manager.total_updates),
        })
        return meta


#: Saved F2 checkpoints (``scripts/train_f2_checkpoints.py``). Ensembles wrap
#: the same tabular instances, so loading these also trains both ensembles.
F2_CHECKPOINTS = {
    "q_learning": "f2_q_learning.pkl",
    "sarsa": "f2_sarsa.pkl",
    "expected_sarsa": "f2_expected_sarsa.pkl",
}


def load_f2_checkpoints(agents: dict, model_dir: str | Path = "models") -> list:
    """Load saved F2 tabular checkpoints into ``agents`` in place.

    Returns the names that were loaded. Missing files are skipped so the GUI
    still runs (untrained) before the checkpoints are produced.
    """
    directory = Path(model_dir)
    loaded = []
    for key, filename in F2_CHECKPOINTS.items():
        agent = agents.get(key)
        path = directory / filename
        if agent is not None and path.exists():
            agent.load(path)
            loaded.append(key)
    return loaded


# ------------------------------------------------------------------ registry
class MARLGuiAgent:
    """Thin ``AgentContract`` wrapper over the cooperative F3 MARL pair."""

    name = "f3_marl_cooperative"
    agent_type = "marl"

    def __init__(self, env: ThermalGPUEnv, *, model_dir: str | Path = "models",
                 seed: int = 0) -> None:
        import pickle
        self.env = env
        self.seed = int(seed)
        self.model_dir = Path(model_dir)
        self.last_scheduler_action = 0
        self.last_cooling_action: list[int] = [0] * env.cfg.n_racks
        self.checkpoints_loaded = False
        self.scheduler = None
        self.cooling = None
        sched_path = self.model_dir / "f3_marl_scheduler_seed0.pkl"
        cool_path = self.model_dir / "f3_marl_cooling_seed0.pkl"
        if not sched_path.exists():
            sched_path = self.model_dir / "f3_marl_scheduler.pkl"
        if not cool_path.exists():
            cool_path = self.model_dir / "f3_marl_cooling.pkl"
        try:
            if sched_path.exists():
                with open(sched_path, "rb") as f:
                    self.scheduler = pickle.load(f)
            if cool_path.exists():
                with open(cool_path, "rb") as f:
                    self.cooling = pickle.load(f)
            self.checkpoints_loaded = self.scheduler is not None and self.cooling is not None
        except Exception:
            self.scheduler = None
            self.cooling = None
            self.checkpoints_loaded = False

    def reset(self, seed: Optional[int] = None) -> None:
        self.last_scheduler_action = 0
        self.last_cooling_action = [0] * self.env.cfg.n_racks

    def select_action(self, obs: np.ndarray, info: Optional[Mapping[str, Any]] = None,
                      explore: Optional[bool] = None) -> np.ndarray:
        n_cool_dims = len(self.env.action_space.nvec) - 1
        n_cool_levels = int(self.env.action_space.nvec[1]) if n_cool_dims > 0 else len(self.env.cfg.cooling_levels)
        sched_a = 0
        cool_a = [min(1, n_cool_levels - 1)] * n_cool_dims
        try:
            if self.scheduler is not None and hasattr(self.scheduler, "select_action"):
                sa = self.scheduler.select_action(obs, info or {}, explore=False)
                sched_a = int(sa[0]) if isinstance(sa, (list, tuple, np.ndarray)) else int(sa)
        except Exception:
            sched_a = 0
        try:
            if self.cooling is not None and hasattr(self.cooling, "select_action"):
                ca = self.cooling.select_action(obs, info or {}, explore=False)
                if isinstance(ca, (list, tuple, np.ndarray)):
                    cool_a = [int(np.clip(v, 0, n_cool_levels - 1)) for v in ca[:n_cool_dims]]
                else:
                    cool_a = [int(np.clip(ca, 0, n_cool_levels - 1))] * n_cool_dims
        except Exception:
            pass
        if len(cool_a) < n_cool_dims:
            cool_a = cool_a + [cool_a[-1] if cool_a else 0] * (n_cool_dims - len(cool_a))
        self.last_scheduler_action = sched_a
        self.last_cooling_action = list(cool_a)
        return np.array([sched_a, *cool_a], dtype=np.int64)

    def update(self, *args, **kwargs) -> dict:
        return {}

    def get_status_metadata(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "checkpoints_loaded": self.checkpoints_loaded,
            "scheduler_action": self.last_scheduler_action,
            "cooling_action": list(self.last_cooling_action),
        }


class OnlineRLGuiAgent:
    """``AgentContract`` wrapper around ``OnlineLearner`` for the GUI."""

    name = "f5_online_rl_drift_aware"
    agent_type = "online_rl"

    def __init__(self, env: ThermalGPUEnv, *, model_dir: str | Path = "models",
                 seed: int = 0) -> None:
        from src.eval.benchmark_runner import build_agents
        from src.online_rl.online_learner import OnlineLearner

        self.env = env
        self.last_drift = False
        f2 = build_agents(env, seed=seed)
        load_f2_checkpoints(f2, model_dir)
        base_q = f2["q_learning"]
        self.learner = OnlineLearner.from_agent(base_q, mode="online", seed=seed)
        if hasattr(self.learner, "bind_env"):
            self.learner.bind_env(env)

    def reset(self, seed: Optional[int] = None) -> None:
        self.last_drift = False
        if hasattr(self.learner, "reset"):
            try:
                self.learner.reset(seed=seed)
            except TypeError:
                self.learner.reset()

    def select_action(self, obs: np.ndarray, info: Optional[Mapping[str, Any]] = None,
                      explore: Optional[bool] = None) -> np.ndarray:
        ex = True if explore is None else bool(explore)
        return np.asarray(self.learner.select_action(obs, info, explore=ex), dtype=np.int64)

    def update(self, obs: np.ndarray, action: np.ndarray, reward: float,
               next_obs: np.ndarray, terminated: bool, truncated: bool,
               info: Optional[Mapping[str, Any]] = None) -> dict:
        res = self.learner.update(obs, action, reward, next_obs, terminated, truncated, info)
        if isinstance(res, dict):
            self.last_drift = bool(res.get("drift_detected", res.get("alarm", False)))
        return res if isinstance(res, dict) else {}

    def get_status_metadata(self) -> dict[str, Any]:
        return {
            "agent": self.name,
            "epsilon": float(getattr(self.learner, "epsilon", 0.0)),
            "alpha": float(getattr(self.learner, "alpha", 0.0)),
            "drift_detected": self.last_drift,
        }


def build_agent_registry(env: ThermalGPUEnv, *, model_dir: str | Path = "models",
                         seed: int = 0, include_f1_baselines: bool = True,
                         include_f2: bool = True, include_f3: bool = True,
                         include_f4: bool = True, include_f5: bool = True
                         ) -> dict[str, Any]:
    """Collect every GUI-selectable agent, keyed by display name.

    Order: F1 rule baselines, F2 tabular/ensemble agents, F3 MARL, F4 HRL, F5 Online RL.
    """
    from src.baselines import BASELINES
    from src.eval.benchmark_runner import build_agents
    from src.interfaces.agent_contract import as_agent

    agents: dict[str, Any] = {}
    if include_f1_baselines:
        for name, policy_cls in BASELINES.items():
            agents[f"F1 {name}"] = as_agent(policy_cls(), env)
    if include_f2:
        f2_agents = build_agents(env, seed=seed)
        load_f2_checkpoints(f2_agents, model_dir)
        agents.update(f2_agents)
    if include_f3:
        agents["F3 MARL (Cooperative)"] = MARLGuiAgent(env, model_dir=model_dir, seed=seed)
    if include_f4:
        agents["F4 HRL (Semi-MDP)"] = HRLAgent(env, model_dir=model_dir, seed=seed + 1)
    if include_f5:
        agents["F5 Online RL (Drift-Aware)"] = OnlineRLGuiAgent(env, model_dir=model_dir, seed=seed)
    return agents
