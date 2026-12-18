"""Action masking for the F1 action space (Feature 2).

``ThermalGPUEnv`` takes a ``MultiDiscrete`` action: ``a[0]`` is where the
head-of-queue job goes and ``a[1:]`` the cooling level(s). Placing a job on a
full, offline or maintenance target is an *invalid* action: the job stays
queued and a small penalty is applied. Tabular agents therefore never explore
or select those targets ("strict action masking").

The helpers work on a live env, which is where the ground truth lives
(``GPU.available``). ``defer`` (leave the job queued) is always valid, and when
the queue is empty every target is a no-op, so the whole row is valid.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def target_mask(env) -> np.ndarray:
    """Boolean mask over placement targets, ``True`` where placing is legal."""
    n_targets = int(env.n_targets)
    mask = np.zeros(n_targets + 1, dtype=bool)
    mask[int(env.defer_action)] = True
    if not env.queue:
        mask[:] = True
        return mask
    if env.cfg.placement == "rack":
        for rack_id, rack in enumerate(env.dc.racks):
            mask[rack_id] = any(gpu.available for gpu in rack.gpus)
    else:
        for gpu in env.dc.gpus:
            mask[gpu.gpu_id] = gpu.available
    return mask


def flat_action_mask(env) -> np.ndarray:
    """Boolean mask over the flat action space (``env.n_flat_actions``)."""
    nvec = tuple(int(n) for n in env.action_space.nvec)
    stride = int(np.prod(nvec[1:]))
    targets = np.arange(int(np.prod(nvec))) // stride
    return target_mask(env)[targets]


def masked_argmax(q_values: Sequence[float], mask: Sequence[bool]) -> int:
    """Index of the highest valid value; ties go to the lowest action index."""
    q = np.asarray(q_values, dtype=float)
    valid = np.flatnonzero(np.asarray(mask, dtype=bool))
    if valid.size == 0:
        raise ValueError("no valid action to select")
    scores = np.where(np.isnan(q[valid]), -np.inf, q[valid])
    return int(valid[int(np.argmax(scores))])


def masked_random(mask: Sequence[bool], rng: np.random.Generator) -> int:
    """Uniformly pick a valid action index."""
    valid = np.flatnonzero(np.asarray(mask, dtype=bool))
    if valid.size == 0:
        raise ValueError("no valid action to sample")
    return int(valid[int(rng.integers(valid.size))])


def epsilon_greedy_probs(
    q_values: Sequence[float], mask: Sequence[bool], epsilon: float
) -> np.ndarray:
    """Probability of each action under epsilon-greedy restricted to ``mask``.

    ``(1 - eps) + eps / n`` on the greedy action, ``eps / n`` on the other valid
    actions, ``0`` on invalid ones. Used by Expected SARSA.
    """
    valid = np.asarray(mask, dtype=bool)
    n_valid = int(valid.sum())
    probs = np.zeros(len(valid), dtype=float)
    if n_valid == 0:
        raise ValueError("no valid action for the epsilon-greedy distribution")
    eps = float(np.clip(epsilon, 0.0, 1.0))
    probs[valid] = eps / n_valid
    probs[masked_argmax(q_values, valid)] += 1.0 - eps
    return probs
