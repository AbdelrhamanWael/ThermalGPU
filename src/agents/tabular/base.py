"""Shared machinery for the F2 tabular agents (Q-Learning, SARSA, Expected SARSA).

State
    ``info["discrete_state"]`` from the F1 env, flattened with
    ``env.discrete_state_sizes``. ``TabularAgent.from_env(env)`` wires the
    sizes, the flat action space and the env reference up in one call.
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
Checkpoints
    ``.pkl`` stores the whole table (any size); ``.npy`` stores a dense array
    and is therefore limited to small state spaces.
"""

from __future__ import annotations

import pickle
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


class TabularAgent(BaseAgent):
    """Tabular TD agent on the F1 discrete state / flat action space."""

    agent_type = "tabular"
    algorithm = "tabular"

    def __init__(
        self,
        n_states: int,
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
        seed: int = 0,
        sparse: bool = True,
        auto_decay: bool = True,
        env=None,
    ) -> None:
        if n_states < 1 or n_actions < 1:
            raise ValueError("n_states and n_actions must be >= 1")
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.action_nvec = tuple(int(n) for n in action_nvec) if action_nvec else (self.n_actions,)
        if int(np.prod(self.action_nvec)) != self.n_actions:
            raise ValueError(
                f"action_nvec {self.action_nvec} does not match n_actions={self.n_actions}")
        self.state_sizes = tuple(int(s) for s in state_sizes) if state_sizes else None
        self.hp = TabularHyperparams(
            alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay, initial_value=initial_value)
        self.epsilon = float(epsilon)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.sparse = bool(sparse)
        self.auto_decay = bool(auto_decay)
        self.env = env
        self.episodes = 0
        self.updates = 0
        self._last_state: Optional[int] = None
        self._last_flat: Optional[int] = None
        self._table: dict[int, np.ndarray] | np.ndarray = (
            {} if self.sparse else np.full((self.n_states, self.n_actions),
                                           float(initial_value), dtype=float)
        )

    # ------------------------------------------------------------- factories
    @classmethod
    def from_env(cls, env, **kwargs) -> "TabularAgent":
        """Build the agent for ``env`` and bind the env (for action masking)."""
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

    def select_action(self, obs, info: Optional[Mapping] = None, explore: bool = True):
        state = self.state_index(obs, info)
        flat = self._choose_flat(state, obs, info, explore)
        self._last_state, self._last_flat = state, flat
        return self.flat_action(flat)

    # -------------------------------------------------------------- learning
    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None) -> dict:
        raise NotImplementedError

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

    def _bootstrap_value(self, next_state: int, mask: np.ndarray) -> float:
        """``max_a' Q(s', a')`` over valid actions."""
        return float(self.q_values(next_state)[masked_argmax(self.q_values(next_state), mask)])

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
        self.episodes = int(payload.get("episodes", 0))
        self.updates = int(payload.get("updates", 0))
        table = payload["table"]
        self._table = dict(table) if self.sparse else np.asarray(table, dtype=float)
        self.rng = np.random.default_rng(self.seed)
        self.env = getattr(self, "env", None)
        self.auto_decay = getattr(self, "auto_decay", True)
        self._last_state = self._last_flat = None

    # -------------------------------------------------------------- metadata
    def get_metadata(self) -> dict:
        return {
            "name": self.name,
            "type": self.agent_type,
            "algorithm": self.algorithm,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "epsilon": round(float(self.epsilon), 4),
            "episodes": self.episodes,
            "updates": self.updates,
            "states_visited": self.n_states if not self.sparse else len(self._table),  # type: ignore[arg-type]
            "hyperparameters": asdict(self.hp),
        }


__all__ = ["TabularAgent", "TabularHyperparams", "epsilon_greedy_probs"]
