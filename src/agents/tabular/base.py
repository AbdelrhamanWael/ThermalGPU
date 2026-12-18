"""Shared machinery for the F2 tabular agents (Q-Learning, SARSA, Expected SARSA).

State
    By default ``info["discrete_state"]`` from the F1 env, flattened with
    ``env.discrete_state_sizes``. Pass a :class:`StateSpec` instead to use the
    agent's own bins -- for example to drop the previous cooling level, which
    the env keeps in the state by default.
Action
    A flat index over ``env.action_space.nvec``; ``select_action`` returns the
    ``MultiDiscrete`` action the environment expects.
Masking
    Invalid placements are never explored or selected -- see
    :mod:`src.agents.masking`.
Table
    Sparse ``dict[state] -> np.ndarray[n_actions]`` by default: the default
    4 rack x 8 GPU env has ~1M discrete states, so a dense table would be
    168 MB. ``sparse=False`` keeps a dense array, which is convenient for small
    environments and for ``.npy`` checkpoints.
Returns
    ``n_step``-step TD returns (one step by default): transitions are buffered
    and updated when ``n_step`` of them are available, so a completion bonus is
    credited to the placement that caused it. Each agent only overrides
    ``_bootstrap`` (max, on-policy sample or epsilon-greedy expectation).
Checkpoints
    ``.pkl`` stores the whole table (any size); ``.npy`` stores a dense array
    and is therefore limited to small state spaces.
"""

from __future__ import annotations

import pickle
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np

from ..masking import epsilon_greedy_probs, flat_action_mask, masked_argmax, masked_random
from ...interfaces.agent_contract import BaseAgent, PathLike

MAX_DENSE_CHECKPOINT_BYTES = 64 * 1024 * 1024   # ~8M float64 values


@dataclass(frozen=True)
class TabularHyperparams:
    """Learning-rate / exploration schedule shared by the three agents."""

    alpha: float = 0.1          # step size
    gamma: float = 0.99         # discount factor
    epsilon: float = 1.0        # initial exploration rate
    epsilon_min: float = 0.05   # floor
    epsilon_decay: float = 0.995  # multiplied in at the end of every episode
    initial_value: float = 0.0  # optimistic initialisation, if > 0
    queue_potential: float = 0.0  # potential-based shaping on the queue length

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError("alpha must be in (0, 1]")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be in [0, 1]")
        if not 0.0 <= self.epsilon_min <= 1.0:
            raise ValueError("epsilon_min must be in [0, 1]")
        if not 0.0 <= self.epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        if not 0.0 < self.epsilon_decay <= 1.0:
            raise ValueError("epsilon_decay must be in (0, 1]")
        if self.queue_potential < 0.0:
            raise ValueError("queue_potential must be >= 0")

@dataclass(frozen=True)
class StateSpec:
    """Discretisation the tabular agents use instead of ``env.discrete_state()``.

    Same shape as the F1 discretizer -- per rack a max-temperature bin and a
    load bin, then the queue bin and, optionally, the current cooling index --
    but with bins of your choosing and the cooling index optional. Dropping the
    cooling index removes the agent's own previous action from the state, which
    shrinks the table by a factor of ``len(cooling_levels)`` and gives every
    remaining state that many more visits.

    ``StateSpec.from_env(env)`` copies the environment's bins, so ``index()``
    then returns exactly ``env.discrete_state_index()``.
    """

    temp_bin_edges: tuple = (60.0, 75.0, 83.0)
    load_bin_edges: tuple = (1e-9, 0.5, 1.0 - 1e-9)
    queue_bin_edges: tuple = (1, 3, 6)
    include_cooling: bool = True
    n_cooling: int = 4
    n_cooling_dims: int = 1

    def __post_init__(self) -> None:
        for name in ("temp_bin_edges", "load_bin_edges", "queue_bin_edges"):
            if list(getattr(self, name)) != sorted(getattr(self, name)):
                raise ValueError(f"{name} must be sorted")
        if self.n_cooling < 1 or self.n_cooling_dims < 1:
            raise ValueError("n_cooling and n_cooling_dims must be >= 1")

    @classmethod
    def from_env(cls, env, *, include_cooling: bool = True, **bins) -> "StateSpec":
        """Copy the env's bins, optionally overriding them through ``bins``."""
        cfg = env.cfg
        unknown = set(bins) - {"temp_bin_edges", "load_bin_edges", "queue_bin_edges"}
        if unknown:
            raise ValueError(f"unknown bin override(s): {sorted(unknown)}")
        return cls(
            temp_bin_edges=tuple(bins.get("temp_bin_edges", cfg.temp_bin_edges)),
            load_bin_edges=tuple(bins.get("load_bin_edges", cfg.load_bin_edges)),
            queue_bin_edges=tuple(bins.get("queue_bin_edges", cfg.queue_bin_edges)),
            include_cooling=include_cooling,
            n_cooling=len(cfg.cooling_levels),
            n_cooling_dims=cfg.n_racks if cfg.per_rack_cooling else 1,
        )

    def sizes(self, n_racks: int) -> tuple:
        """Per-dimension state sizes for ``n_racks`` racks."""
        sizes = ((len(self.temp_bin_edges) + 1, len(self.load_bin_edges) + 1) * n_racks
                 + (len(self.queue_bin_edges) + 1,))
        if self.include_cooling:
            sizes += (self.n_cooling,) * self.n_cooling_dims
        return sizes

    def index(self, info) -> int:
        """Flat state index for one F1 ``info`` dictionary."""
        racks = info.get("racks") or []
        if not racks:
            raise ValueError("StateSpec.index needs info['racks'] from the F1 env")
        parts = []
        for rack in racks:
            temps = rack.get("temps") or []
            max_temp = max(temps) if temps else 0.0
            load = 1.0 - float(rack.get("free_gpus", 0)) / max(1, len(temps))
            parts.append(int(np.searchsorted(self.temp_bin_edges, max_temp, side="right")))
            parts.append(int(np.searchsorted(self.load_bin_edges, load, side="right")))
        queue = int(info.get("queue_len", info.get("queue_length", 0)))
        parts.append(int(np.searchsorted(self.queue_bin_edges, queue, side="right")))
        if self.include_cooling:
            discrete = tuple(info.get("discrete_state") or ())
            cooling = discrete[-self.n_cooling_dims:] if discrete else (0,) * self.n_cooling_dims
            parts.extend(int(c) for c in cooling)
        return int(np.ravel_multi_index(tuple(parts), self.sizes(len(racks))))

class TabularAgent(BaseAgent):
    """Tabular TD agent on the F1 discrete state / flat action space."""

    agent_type = "tabular"
    algorithm = "tabular"

    def __init__(
        self,
        n_states: Optional[int],
        n_actions: int,
        *,
        action_nvec: Optional[Sequence[int]] = None,
        state_sizes: Optional[Sequence[int]] = None,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        initial_value: float = 0.0,
        queue_potential: float = 0.0,
        n_step: int = 1,
        seed: int = 0,
        sparse: bool = True,
        auto_decay: bool = True,
        state_spec: Optional[StateSpec] = None,
        env=None,
    ) -> None:
        if n_actions < 1:
            raise ValueError("n_actions must be >= 1")
        if state_spec is None and not n_states:
            raise ValueError("pass n_states or a state_spec")
        self.state_spec = state_spec
        if state_spec is not None:
            n_states = int(np.prod(state_spec.sizes(env.cfg.n_racks if env is not None else 1)))
        if int(n_states) < 1:
            raise ValueError("n_states must be >= 1")
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.action_nvec = tuple(int(n) for n in action_nvec) if action_nvec else (self.n_actions,)
        if int(np.prod(self.action_nvec)) != self.n_actions:
            raise ValueError(
                f"action_nvec {self.action_nvec} does not match n_actions={self.n_actions}")
        self.state_sizes = tuple(int(s) for s in state_sizes) if state_sizes else None
        self.hp = TabularHyperparams(
            alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay, initial_value=initial_value,
            queue_potential=queue_potential)
        if not 1 <= int(n_step) <= 20:
            raise ValueError("n_step must be in [1, 20]")
        self.n_step = int(n_step)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.sparse = bool(sparse)
        self.auto_decay = bool(auto_decay)
        self.env = env
        self.episodes = 0
        self.updates = 0
        self.train_returns: list = []
        self._last_state: Optional[int] = None
        self._last_flat: Optional[int] = None
        self._last_queue = 0
        self._buffer: deque = deque(maxlen=self.n_step)
        self._table: dict[int, np.ndarray] | np.ndarray = (
            {} if self.sparse else np.full((self.n_states, self.n_actions),
                                           float(initial_value), dtype=float)
        )

    # ------------------------------------------------------------- factories
    @classmethod
    def from_env(cls, env, *, state_spec: Optional[StateSpec] = None, **kwargs) -> "TabularAgent":
        """Build the agent for ``env`` and bind the env (for action masking)."""
        if state_spec is not None:
            return cls(
                None,
                env.n_flat_actions,
                action_nvec=tuple(int(n) for n in env.action_space.nvec),
                state_spec=state_spec,
                env=env,
                **kwargs,
            )
        return cls(
            env.n_discrete_states,
            env.n_flat_actions,
            action_nvec=tuple(int(n) for n in env.action_space.nvec),
            state_sizes=tuple(int(s) for s in env.discrete_state_sizes),
            env=env,
            **kwargs,
        )

    def bind_env(self, env) -> "TabularAgent":
        """Attach an env so ``select_action`` can mask invalid placements."""
        self.env = env
        return self

    # ----------------------------------------------------------- state/action
    def state_index(self, obs, info: Optional[Mapping] = None) -> int:
        """Flat discrete-state index for an observation."""
        discrete = None if info is None else info.get("discrete_state")
        if discrete is None:
            raise ValueError(
                "tabular agents need info['discrete_state'] from the F1 env "
                "(pass the info dict returned by reset()/step())")
        if self.state_spec is not None:
            if info is None:
                raise ValueError("a StateSpec needs the info dict from reset()/step()")
            return self.state_spec.index(info)
        if self.state_sizes is None:
            if np.isscalar(discrete):
                return int(discrete)
            raise ValueError(
                "got a tuple discrete_state but no state_sizes; build the agent with "
                "TabularAgent.from_env(env)")
        return int(np.ravel_multi_index(tuple(int(x) for x in discrete), self.state_sizes))

    def action_mask(self, obs=None, info: Optional[Mapping] = None) -> np.ndarray:
        """Mask over flat actions; all-valid when no env is bound."""
        if self.env is not None:
            return flat_action_mask(self.env)
        return np.ones(self.n_actions, dtype=bool)

    def flat_action(self, flat: int) -> np.ndarray:
        """Flat index -> the ``MultiDiscrete`` action the env expects."""
        if len(self.action_nvec) == 1:
            return np.array([int(flat)], dtype=np.int64)
        return np.array(np.unravel_index(int(flat), self.action_nvec), dtype=np.int64)

    def action_to_flat(self, action) -> int:
        """``MultiDiscrete`` action -> flat index."""
        arr = np.asarray(action, dtype=np.int64).reshape(-1)
        if len(self.action_nvec) == 1:
            return int(arr[0])
        return int(np.ravel_multi_index(tuple(arr), self.action_nvec))

    # ----------------------------------------------------------------- table
    def q_values(self, state: int) -> np.ndarray:
        """Copy of the Q row for ``state`` (zeros for an unseen state)."""
        if self.sparse:
            row = self._table.get(int(state))  # type: ignore[union-attr]
            return np.zeros(self.n_actions) if row is None else row.copy()
        return np.array(self._table[int(state)], dtype=float)  # type: ignore[index]

    def has_state(self, state: int) -> bool:
        """Whether the agent has visited ``state`` (always True for dense tables)."""
        return True if not self.sparse else int(state) in self._table  # type: ignore[operator]

    def _row(self, state: int) -> np.ndarray:
        """Mutable Q row for ``state``, created on first use."""
        if self.sparse:
            table = self._table
            row = table.get(int(state))  # type: ignore[union-attr]
            if row is None:
                row = np.full(self.n_actions, self.hp.initial_value, dtype=float)
                table[int(state)] = row  # type: ignore[index]
            return row
        return self._table[int(state)]  # type: ignore[index]

    # --------------------------------------------------------------- actions
    def _choose_flat(self, state: int, obs, info, explore: bool) -> int:
        mask = self.action_mask(obs, info)
        if explore and self.epsilon > 0.0 and self.rng.random() < self.epsilon:
            return masked_random(mask, self.rng)
        return masked_argmax(self.q_values(state), mask)

    def greedy_flat(self, obs, info: Optional[Mapping] = None) -> int:
        """Greedy (masked) flat action for ``obs`` -- used by the ensembles."""
        return masked_argmax(self.q_values(self.state_index(obs, info)),
                             self.action_mask(obs, info))

    def select_action(self, obs, info: Optional[Mapping] = None,
                      explore: bool = True) -> np.ndarray:
        state = self.state_index(obs, info)
        flat = self._choose_flat(state, obs, info, explore)
        self._last_state, self._last_flat = state, flat
        self._last_queue = self._queue_len(info)
        return self.flat_action(flat)

    @staticmethod
    def _queue_len(info: Optional[Mapping]) -> int:
        info = info or {}
        return int(info.get("queue_len", info.get("queue_length", 0)))

    def _shaped_reward(self, reward: float, info: Optional[Mapping]) -> float:
        """Reward plus potential-based shaping on the queue length.

        ``F(s, s') = gamma * phi(s') - phi(s)`` with ``phi(s) = -c * queue(s)``
        leaves the optimal policy unchanged (Ng et al., 1999) but makes the
        cost of leaving a job queued felt in the same step, instead of only
        through the environment's small per-job waiting penalty.
        """
        c = self.hp.queue_potential
        if c <= 0.0:
            return float(reward)
        now = getattr(self, "_last_queue", 0)
        return float(reward) + c * (now - self.hp.gamma * self._queue_len(info))

    # -------------------------------------------------------------- learning
    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None) -> dict:
        """Learn from one transition, using an ``n_step``-step return.

        Transitions are buffered and updated when ``n_step`` of them are
        available (or the episode ends), so the completion bonus and the queue
        cost are credited to the decisions that caused them instead of waiting
        for the value function to propagate them back one step at a time.
        """
        state, flat = self._transition(action)
        if state is None:
            return {}
        self._buffer.append((state, flat, self._shaped_reward(reward, info)))
        metrics = {}
        if terminated or len(self._buffer) >= self.n_step:
            metrics = self._flush(terminal=terminated, next_obs=next_obs, info=info)
        self._maybe_end_episode(terminated, truncated)
        return metrics

    def _flush(self, *, terminal: bool, next_obs, info) -> dict:
        """Apply the n-step update for the oldest buffered transition."""
        horizon = len(self._buffer)
        target = sum((self.hp.gamma ** i) * step[2] for i, step in enumerate(self._buffer))
        if not terminal:
            next_state, mask = self._next_state(next_obs, info)
            target += (self.hp.gamma ** horizon) * self._bootstrap(next_state, mask, next_obs, info)
        state, flat, _ = self._buffer.popleft()
        metrics = self._apply_td(state, flat, target)
        metrics["target"] = target
        metrics["n_step"] = horizon
        return metrics

    def _transition(self, action):
        """``(state, flat_action)`` for ``update``; ``(None, None)`` if there is nothing to learn."""
        state = self._last_state
        if state is None:
            if action is None:
                return None, None
            raise RuntimeError("update() called before select_action()")
        flat = self.action_to_flat(action) if action is not None else self._last_flat
        return state, flat

    def _next_state(self, next_obs, info) -> tuple[int, np.ndarray]:
        state = self.state_index(next_obs, info)
        return state, self.action_mask(next_obs, info)

    def _bootstrap(self, state: int, mask: np.ndarray, obs, info) -> float:
        """Value of the state the n-step return bootstraps from (off-policy max)."""
        q_next = self.q_values(state)
        return float(q_next[masked_argmax(q_next, mask)])

    def _apply_td(self, state: int, flat: int, target: float) -> dict:
        row = self._row(state)
        td_error = float(target - row[flat])
        row[flat] += self.hp.alpha * td_error
        self.updates += 1
        return {"td_error": td_error, "q_value": float(row[flat]), "epsilon": self.epsilon}

    def _maybe_end_episode(self, terminated: bool, truncated: bool) -> None:
        if (terminated or truncated) and self.auto_decay:
            self.end_episode()

    def end_episode(self) -> None:
        """Close an episode: bump the counter and decay epsilon."""
        self.episodes += 1
        self.decay_epsilon()
        self._last_state = self._last_flat = None
        self._buffer.clear()

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.hp.epsilon_min, self.epsilon * self.hp.epsilon_decay)
        return self.epsilon

    # ------------------------------------------------------------ checkpoints
    def _payload(self) -> dict:
        table = dict(self._table) if self.sparse else np.asarray(self._table)
        return {
            "agent": self.algorithm,
            "name": self.name,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "action_nvec": list(self.action_nvec),
            "state_sizes": list(self.state_sizes) if self.state_sizes else None,
            "hyperparameters": asdict(self.hp),
            "epsilon": self.epsilon,
            "n_step": self.n_step,
            "seed": self.seed,
            "sparse": self.sparse,
            "episodes": self.episodes,
            "updates": self.updates,
            "table": table,
        }

    def save(self, path: PathLike) -> None:
        """Write a ``.pkl`` checkpoint, or a dense ``.npy`` Q table."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._payload()
        if path.suffix == ".npy":
            dense = self._dense_table()
            np.save(path, dense)
            return
        with open(path, "wb") as fh:
            pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)

    def _dense_table(self) -> np.ndarray:
        nbytes = self.n_states * self.n_actions * 8
        if nbytes > MAX_DENSE_CHECKPOINT_BYTES:
            raise ValueError(
                f"dense Q table needs {nbytes / 1e6:.0f} MB; save a .pkl checkpoint instead")
        if not self.sparse:
            return np.array(self._table, dtype=float)  # type: ignore[arg-type]
        dense = np.full((self.n_states, self.n_actions), self.hp.initial_value, dtype=float)
        for state, row in self._table.items():  # type: ignore[union-attr]
            dense[int(state)] = row
        return dense

    def load(self, path: PathLike) -> None:
        """Restore a checkpoint written by :meth:`save` (also on a bare instance)."""
        path = Path(path)
        if path.suffix == ".npy":
            dense = np.load(path)
            self.n_states, self.n_actions = dense.shape
            self._table = dense
            self.sparse = False
            if getattr(self, "rng", None) is None:
                self.rng = np.random.default_rng(0)
            return
        with open(path, "rb") as fh:
            payload = pickle.load(fh)
        stored_nvec = tuple(int(n) for n in payload["action_nvec"])
        expected_nvec = getattr(self, "action_nvec", None)
        if expected_nvec is not None and tuple(expected_nvec) != stored_nvec:
            raise ValueError(
                "checkpoint action space " + str(stored_nvec) + " does not fit this agent's "
                + str(tuple(expected_nvec)))
        self.name = payload.get("name", self.name)
        self.algorithm = payload.get("agent", self.algorithm)
        self.n_states = int(payload["n_states"])
        self.n_actions = int(payload["n_actions"])
        self.action_nvec = tuple(int(n) for n in payload["action_nvec"])
        sizes = payload.get("state_sizes")
        self.state_sizes = tuple(int(s) for s in sizes) if sizes else None
        self.hp = TabularHyperparams(**payload["hyperparameters"])
        self.epsilon = float(payload["epsilon"])
        self.seed = int(payload.get("seed", 0))
        self.sparse = bool(payload["sparse"])
        self.n_step = int(payload.get("n_step", getattr(self, "n_step", 1)))
        self._buffer = deque(maxlen=self.n_step)
        self.episodes = int(payload.get("episodes", 0))
        self.updates = int(payload.get("updates", 0))
        table = payload["table"]
        self._table = dict(table) if self.sparse else np.asarray(table, dtype=float)
        self.rng = np.random.default_rng(self.seed)
        self.env = getattr(self, "env", None)
        self.state_spec = getattr(self, "state_spec", None)
        self.auto_decay = getattr(self, "auto_decay", True)
        self._last_state = self._last_flat = None
        self._last_queue = 0

    # -------------------------------------------------------------- metadata
    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "algorithm": self.algorithm,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "epsilon": round(float(self.epsilon), 4),
            "n_step": self.n_step,
            "episodes": self.episodes,
            "updates": self.updates,
            "states_visited": self.n_states if not self.sparse else len(self._table),  # type: ignore[arg-type]
            "hyperparameters": asdict(self.hp),
        }


__all__ = ["TabularAgent", "TabularHyperparams", "epsilon_greedy_probs"]
