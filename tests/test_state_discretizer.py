import numpy as np
import pytest

from src.baselines import RandomPolicy
from src.env import EnvConfig, StateDiscretizer, ThermalGPUEnv, discretize


def _states(env, seed=0, steps=80):
    """Yield the discretizer after reset and after every step."""
    policy = RandomPolicy(seed)
    env.reset(seed=seed)
    disc = StateDiscretizer(env)
    yield disc
    for _ in range(steps):
        _, _, term, trunc, _ = env.step(policy(env))
        yield disc
        if term or trunc:
            break


CONFIGS = [
    EnvConfig(max_steps=80),
    EnvConfig(max_steps=80, per_rack_cooling=True),
    EnvConfig(max_steps=80, placement="gpu", n_racks=2, gpus_per_rack=3),
]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_delegates_to_env(cfg):
    env = ThermalGPUEnv(cfg)
    disc = StateDiscretizer(env)
    assert disc.n_states == env.n_discrete_states
    assert disc.sizes == env.discrete_state_sizes
    for d in _states(env):
        assert d.encode() == env.discrete_state()
        assert d.index() == env.discrete_state_index()
        assert discretize(env) == env.discrete_state_index()


@pytest.mark.parametrize("cfg", CONFIGS)
def test_index_in_bounds(cfg):
    env = ThermalGPUEnv(cfg)
    for d in _states(env, seed=1):
        assert isinstance(d.index(), int)
        assert 0 <= d.index() < d.n_states


@pytest.mark.parametrize("cfg", CONFIGS)
def test_encode_round_trips(cfg):
    env = ThermalGPUEnv(cfg)
    for d in _states(env, seed=2):
        code = d.encode()
        assert isinstance(code, tuple) and all(isinstance(c, int) for c in code)
        assert all(0 <= c < n for c, n in zip(code, d.sizes))
        back = tuple(int(i) for i in np.unravel_index(d.index(), d.sizes))
        assert back == code == env.discrete_state()


def test_default_state_count():
    # 4 racks x (4 temp bins x 4 load bins), 4 queue bins, 4 cooling levels
    assert StateDiscretizer(ThermalGPUEnv(EnvConfig())).n_states == 16 ** 4 * 4 * 4 == 1_048_576


def test_discretizer_does_not_change_the_episode():
    a, b = ThermalGPUEnv(EnvConfig(max_steps=60)), ThermalGPUEnv(EnvConfig(max_steps=60))
    pa, pb = RandomPolicy(5), RandomPolicy(5)
    oa, _ = a.reset(seed=5)
    ob, _ = b.reset(seed=5)
    disc = StateDiscretizer(b)
    for _ in range(60):
        disc.encode(), disc.index()
        oa, ra, ta, ua, _ = a.step(pa(a))
        ob, rb, tb, ub, _ = b.step(pb(b))
        np.testing.assert_array_equal(oa, ob)
        assert (ra, ta, ua) == (rb, tb, ub)
