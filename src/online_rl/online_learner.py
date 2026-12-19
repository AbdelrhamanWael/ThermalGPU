"""Continual online RL agent with drift-triggered adaptation (Feature 5, Bonus 3).

:class:`OnlineLearner` wraps one of the F2 tabular agents (Q-Learning,
SARSA, Expected SARSA) and a :class:`~src.online_rl.drift_detector.DriftMonitor`
and satisfies ``src.interfaces.agent_contract.AgentContract`` /
``BaseAgent``, so it drops into the benchmark runner and the GUI bridge::

    agent = OnlineLearner.from_agent(pretrained_q_agent, mode="online", seed=0)
    obs, info = env.reset(seed=0)
    while True:
        action = agent.select_action(obs, info, explore=True)
        obs2, r, term, trunc, info2 = env.step(action)
        agent.update(obs, action, r, obs2, term, trunc, info2)
        ...

Modes
-----
``"frozen"``
    The baseline: a fixed policy. ``select_action`` is always greedy and
    ``update`` never touches the Q table. (The drift monitor still watches the
    stream, so the detection delay of a frozen policy can be reported, but it
    has no effect on behaviour.)
``"online"``
    Continual learning: every transition updates the Q table with epsilon-greedy
    exploration at a small steady-state rate. With ``adapt_on_drift=True`` an
    alarm from the drift monitor *boosts* exploration and step size::

        boost <- 1                                  (on alarm)
        epsilon = eps_base   + boost * (eps_boost   - eps_base)
        alpha   = alpha_base + boost * (alpha_boost - alpha_base)
        boost  <- boost * 0.5 ** (1 / half_life)    (every step)

    i.e. a jump to the exploration/learning-rate boost that decays smoothly
    back to the steady-state values. With ``adapt_on_drift=False`` the agent
    learns continually but never reacts to the alarm (an ablation).

Action masking is inherited from the wrapped F2 agent: invalid placements are
never explored or selected. The learner must be bound to an env
(:meth:`bind_env` / :meth:`from_env`) for that.

Checkpoints are ``.npz`` (Q table as arrays + JSON metadata) or ``.json``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

from ..agents.tabular import AGENTS, TabularAgent, TabularHyperparams
from ..interfaces.agent_contract import BaseAgent, PathLike
from .drift_detector import DriftMonitor, MonitorConfig

MODES = ("frozen", "online")
CHECKPOINT_VERSION = 1


@dataclass(frozen=True)
class AdaptationConfig:
    """Exploration / learning-rate schedule of the online learner.

    Attributes:
        base_epsilon: steady-state exploration rate while learning online.
        boost_epsilon: exploration rate right after a drift alarm.
        base_alpha: steady-state step size while learning online.
        boost_alpha: step size right after a drift alarm.
        boost_half_life: steps for the boost to decay to half (smooth return
            to the base values).
        adapt_alpha: also boost ``alpha`` (otherwise only ``epsilon``).
    """

    base_epsilon: float = 0.05
    boost_epsilon: float = 0.30
    base_alpha: float = 0.10
    boost_alpha: float = 0.30
    boost_half_life: int = 1000
    adapt_alpha: bool = True

    def __post_init__(self) -> None:
        for name in ("base_epsilon", "boost_epsilon"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("base_alpha", "boost_alpha"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.boost_epsilon < self.base_epsilon or self.boost_alpha < self.base_alpha:
            raise ValueError("boost values must be >= the base values")
        if self.boost_half_life < 1:
            raise ValueError("boost_half_life must be >= 1")


class OnlineLearner(BaseAgent):
    """Frozen / continual tabular agent with drift-triggered exploration boost."""

    name = "online_learner"
    agent_type = "online"

    def __init__(
        self,
        base: TabularAgent,
        *,
        mode: str = "online",
        adapt_on_drift: bool = True,
        adaptation: Optional[AdaptationConfig] = None,
        monitor: Optional[DriftMonitor] = None,
        seed: Optional[int] = None,
    ) -> None:
        if not isinstance(base, TabularAgent):
            raise TypeError("base must be an F2 TabularAgent (q_learning, sarsa, expected_sarsa)")
        self.base = base
        self.base.auto_decay = False          # the schedule below owns epsilon
        self.adaptation = adaptation or AdaptationConfig()
        self.adapt_on_drift = bool(adapt_on_drift)
        self.monitor = monitor if monitor is not None else DriftMonitor()
        self.seed = int(base.seed if seed is None else seed)
        if seed is not None:
            self.base.rng = np.random.default_rng(self.seed)
        self._mode = "online"
        self.total_steps = 0
        self.episodes = 0
        self.boost = 0.0
        self.n_adaptations = 0
        self.drift_alarm_steps: list[int] = []     # total_steps at every alarm
        self.last_alarm: Optional[dict] = None
        self.set_mode(mode)

    # ------------------------------------------------------------ constructors
    @classmethod
    def from_env(cls, env, *, algorithm: str = "q_learning", mode: str = "online",
                 adapt_on_drift: bool = True, adaptation: Optional[AdaptationConfig] = None,
                 monitor: Optional[DriftMonitor] = None, seed: int = 0, **hyper) -> "OnlineLearner":
        """Untrained learner for ``env``; ``hyper`` go to the F2 agent (alpha, gamma, ...)."""
        if algorithm not in AGENTS:
            raise ValueError(f"unknown algorithm {algorithm!r}; choose from {sorted(AGENTS)}")
        target = getattr(env, "unwrapped", env)
        base = AGENTS[algorithm].from_env(target, seed=seed, **hyper)
        return cls(base, mode=mode, adapt_on_drift=adapt_on_drift, adaptation=adaptation,
                   monitor=monitor, seed=seed)

    @classmethod
    def from_agent(cls, agent: TabularAgent, *, env=None, seed: Optional[int] = None,
                   **kwargs) -> "OnlineLearner":
        """Continue learning from a (pre)trained F2 agent without modifying it.

        The Q table is copied, so the same pretrained agent can seed several
        independent learners (the benchmark does this for a paired comparison).
        """
        bound = agent.env
        agent.env = None                      # never deep-copy the environment
        try:
            clone = copy.deepcopy(agent)
        finally:
            agent.env = bound
        target = env if env is not None else bound
        clone.env = getattr(target, "unwrapped", target)
        return cls(clone, seed=seed, **kwargs)

    @classmethod
    def from_checkpoint(cls, path: PathLike, env, **kwargs) -> "OnlineLearner":
        """Rebuild a learner (algorithm included) from :meth:`save` output."""
        meta, _, _ = _read_checkpoint(Path(path))
        learner = cls.from_env(env, algorithm=meta["algorithm"], **kwargs)
        learner.load(path)
        return learner

    def bind_env(self, env) -> "OnlineLearner":
        """Attach the env used for action masking (wrappers are unwrapped)."""
        self.base.bind_env(getattr(env, "unwrapped", env))
        return self

    # ------------------------------------------------------------------ modes
    @property
    def mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str) -> None:
        """Switch between ``"frozen"`` and ``"online"`` (keeps the Q table)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self._mode = mode
        self._sync_base()

    def freeze(self) -> None:
        self.set_mode("frozen")

    def unfreeze(self) -> None:
        self.set_mode("online")

    @property
    def epsilon(self) -> float:
        """Exploration rate in force (0 when frozen)."""
        if self._mode == "frozen":
            return 0.0
        a = self.adaptation
        return a.base_epsilon + self.boost * (a.boost_epsilon - a.base_epsilon)

    @property
    def alpha(self) -> float:
        """Step size in force."""
        a = self.adaptation
        if self._mode == "frozen":
            return 0.0
        if not a.adapt_alpha:
            return a.base_alpha
        return a.base_alpha + self.boost * (a.boost_alpha - a.base_alpha)

    def _sync_base(self) -> None:
        self.base.epsilon = self.epsilon
        if self._mode == "online":
            self.base.hp = replace(self.base.hp, alpha=self.alpha)

    # ------------------------------------------------------------ agent contract
    def select_action(self, obs, info: Optional[Mapping] = None,
                      explore: bool = True) -> np.ndarray:
        """Masked epsilon-greedy action; greedy when frozen or ``explore=False``."""
        if self.base.env is None:
            raise RuntimeError("OnlineLearner needs an env for action masking: "
                               "use from_env(...) or bind_env(env)")
        self._sync_base()
        return self.base.select_action(obs, info, explore=explore and self._mode == "online")

    def update(self, obs, action, reward, next_obs, terminated, truncated,
               info: Optional[Mapping] = None) -> dict:
        """Feed the drift monitor and (online mode) learn from the transition."""
        self.total_steps += 1
        alarm = False
        if info is not None:
            alarm = self.monitor.update(float(reward), info)
        if alarm:
            self.last_alarm = dict(self.monitor.last_alarm or {}, total_step=self.total_steps)
            self.drift_alarm_steps.append(self.total_steps)
            if self._mode == "online" and self.adapt_on_drift:
                self._boost()
        metrics: dict = {}
        if self._mode == "online":
            self._sync_base()
            metrics = dict(self.base.update(obs, action, reward, next_obs,
                                            terminated, truncated, info))
            self.boost *= 0.5 ** (1.0 / self.adaptation.boost_half_life)
            if self.boost < 1e-4:
                self.boost = 0.0
        if terminated or truncated:
            self._end_episode()
        metrics.update(drift_alarm=bool(alarm), epsilon=self.epsilon, alpha=self.alpha,
                       boost=self.boost, mode=self._mode)
        return metrics

    def _boost(self) -> None:
        self.boost = 1.0
        self.n_adaptations += 1
        self._sync_base()

    def _end_episode(self) -> None:
        self.episodes += 1
        self.base.end_episode()                # counters + buffer; epsilon is ours
        self.monitor.begin_episode()
        self._sync_base()

    def reset(self, seed: Optional[int] = None) -> None:
        """Episode-boundary hook; ``seed`` re-seeds the exploration RNG."""
        if seed is not None:
            self.base.rng = np.random.default_rng(int(seed))
        self.base._buffer.clear()
        self.base._last_state = self.base._last_flat = None
        self.monitor.begin_episode()

    # ------------------------------------------------------------ checkpoints
    def _meta(self) -> dict:
        b = self.base
        return {
            "version": CHECKPOINT_VERSION,
            "algorithm": b.algorithm,
            "n_states": b.n_states,
            "n_actions": b.n_actions,
            "action_nvec": list(b.action_nvec),
            "state_sizes": list(b.state_sizes) if b.state_sizes else None,
            "hyperparameters": asdict(b.hp),
            "n_step": b.n_step,
            "seed": self.seed,
            "mode": self._mode,
            "adapt_on_drift": self.adapt_on_drift,
            "adaptation": asdict(self.adaptation),
            "monitor": self.monitor.get_config()["monitor"],
            "boost": self.boost,
            "total_steps": self.total_steps,
            "episodes": self.episodes,
            "base_episodes": b.episodes,
            "updates": b.updates,
            "n_adaptations": self.n_adaptations,
            "drift_alarm_steps": list(self.drift_alarm_steps),
        }

    def _table_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        table = self.base._table
        if self.base.sparse:
            states = np.array(sorted(table), dtype=np.int64)
            q = (np.stack([table[int(s)] for s in states]) if len(states)
                 else np.zeros((0, self.base.n_actions)))
        else:
            states = np.arange(self.base.n_states, dtype=np.int64)
            q = np.asarray(table, dtype=float)
        return states, q.astype(np.float64)

    def save(self, path: PathLike) -> None:
        """Write a ``.npz`` (default) or ``.json`` checkpoint of Q table + settings.

        A path without suffix gets ``.npz``. The drift monitor's running
        statistics are not stored: after :meth:`load` it re-learns its
        reference regime.
        """
        path = Path(path)
        if path.suffix == "":
            path = path.with_suffix(".npz")
        if path.suffix not in (".npz", ".json"):
            raise ValueError("checkpoint must be .npz or .json")
        path.parent.mkdir(parents=True, exist_ok=True)
        states, q = self._table_arrays()
        meta = self._meta()
        if path.suffix == ".npz":
            np.savez_compressed(path, states=states, q=q, meta=np.array(json.dumps(meta)))
        else:
            payload = {"meta": meta, "states": states.tolist(), "q": q.tolist()}
            path.write_text(json.dumps(payload))

    def load(self, path: PathLike) -> None:
        """Restore a checkpoint written by :meth:`save` (keeps the bound env)."""
        path = Path(path)
        if path.suffix == "" and not path.exists():
            path = path.with_suffix(".npz")
        meta, states, q = _read_checkpoint(path)
        b = self.base
        if tuple(meta["action_nvec"]) != tuple(b.action_nvec):
            raise ValueError(f"checkpoint action space {tuple(meta['action_nvec'])} "
                             f"does not fit this agent's {tuple(b.action_nvec)}")
        if meta["algorithm"] != b.algorithm:
            raise ValueError(f"checkpoint holds '{meta['algorithm']}', this learner wraps "
                             f"'{b.algorithm}'; use OnlineLearner.from_checkpoint()")
        if int(meta["n_states"]) != b.n_states:
            raise ValueError(f"checkpoint has {meta['n_states']} states, agent has {b.n_states}")
        b.sparse = True
        b._table = {int(s): np.array(row, dtype=float) for s, row in zip(states, q)}
        b.hp = TabularHyperparams(**meta["hyperparameters"])
        b.updates = int(meta["updates"])
        b.episodes = int(meta.get("base_episodes", meta["episodes"]))
        b._buffer.clear()
        b._last_state = b._last_flat = None
        self.adaptation = AdaptationConfig(**meta["adaptation"])
        self.adapt_on_drift = bool(meta["adapt_on_drift"])
        self.monitor = DriftMonitor(MonitorConfig(**meta["monitor"]), self.monitor.signals)
        self.seed = int(meta["seed"])
        self.boost = float(meta["boost"])
        self.total_steps = int(meta["total_steps"])
        self.episodes = int(meta["episodes"])
        self.n_adaptations = int(meta["n_adaptations"])
        self.drift_alarm_steps = [int(s) for s in meta["drift_alarm_steps"]]
        self.last_alarm = None
        self.set_mode(meta["mode"])

    # --------------------------------------------------------------- metadata
    def q_values(self, state: int) -> np.ndarray:
        """Copy of the Q row for ``state`` (zeros if unseen)."""
        return self.base.q_values(state)

    @property
    def q_table(self) -> dict:
        """Read-only view of the sparse Q table (state -> row)."""
        return self.base._table  # type: ignore[return-value]

    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "algorithm": self.base.algorithm,
            "mode": self._mode,
            "adapt_on_drift": self.adapt_on_drift,
            "epsilon": round(float(self.epsilon), 4),
            "alpha": round(float(self.alpha), 4),
            "boost": round(float(self.boost), 4),
            "drift_alarms": len(self.drift_alarm_steps),
            "drift_detected": self.boost > 0.0,
            "last_alarm": self.last_alarm,
            "training_episodes": self.base.episodes,
            "episodes": self.episodes,
            "steps": self.total_steps,
            "updates": self.base.updates,
            "states_visited": len(self.base._table) if self.base.sparse else self.base.n_states,
            "adaptation": asdict(self.adaptation),
            "monitor": self.monitor.get_config(),
        }


def _read_checkpoint(path: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            return meta, data["states"], data["q"]
    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        q = np.asarray(payload["q"], dtype=float)
        states = np.asarray(payload["states"], dtype=np.int64)
        return payload["meta"], states, q.reshape(len(states), -1)
    raise ValueError("checkpoint must be .npz or .json")


__all__ = ["MODES", "AdaptationConfig", "OnlineLearner"]
