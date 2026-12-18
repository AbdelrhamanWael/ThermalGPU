import inspect

import numpy as np
import pytest

from src.baselines import (
    BASELINES, CoolestFirstPolicy, RandomPolicy, RoundRobinPolicy, run_episode,
)
from src.env import EnvConfig, ThermalGPUEnv, ThermalParams
from src.interfaces.agent_contract import AgentContract, BaselineAgent, as_agent
from src.interfaces.env_contract import (
    REQUIRED_INFO_KEYS,
    STATE_SNAPSHOT_KEYS,
    StateSnapshot,
    ThermalEnvContract,
)


@pytest.fixture
def env():
    return ThermalGPUEnv(EnvConfig(max_steps=30))


# ------------------------------------------------------------------ env contract
def test_env_satisfies_contract(env):
    assert isinstance(env, ThermalEnvContract)


def test_contract_rejects_incomplete_env():
    class NotAnEnv:
        def reset(self, *, seed=None, options=None): ...
        def step(self, action): ...

    assert not isinstance(NotAnEnv(), ThermalEnvContract)


def _params(fn):
    """(name, kind, default) of each parameter, without self."""
    return [(p.name, p.kind, p.default) for p in inspect.signature(fn).parameters.values()
            if p.name != "self"]


@pytest.mark.parametrize("name", [
    "reset", "step", "place_job", "apply_cooling", "advance",
    "rack_view", "set_ambient", "discrete_state", "discrete_state_index",
    "get_state_snapshot",
])
def test_contract_signatures_match_env(name):
    assert _params(getattr(ThermalEnvContract, name)) == _params(getattr(ThermalGPUEnv, name))


def test_required_info_keys_are_the_eight_contract_keys():
    assert REQUIRED_INFO_KEYS == (
        "rack_temps", "rack_utils", "cooling_power_kw", "compute_power_kw",
        "queue_length", "sla_violations", "pue", "step_index",
    )


def _check_contract_info(info, env):
    n = env.cfg.n_racks
    assert set(REQUIRED_INFO_KEYS) <= set(info)
    for key in ("rack_temps", "rack_utils"):
        assert isinstance(info[key], np.ndarray)
        assert info[key].shape == (n,)
        assert info[key].dtype == np.float64
        assert np.all(np.isfinite(info[key]))
    assert np.all((info["rack_utils"] >= 0) & (info["rack_utils"] <= 1))
    for key in ("cooling_power_kw", "compute_power_kw", "pue"):
        assert isinstance(info[key], float)
        assert info[key] >= 0
    for key in ("queue_length", "sla_violations", "step_index"):
        assert isinstance(info[key], (int, np.integer))
        assert info[key] >= 0
    assert info["step_index"] == env.t
    assert info["queue_length"] == len(env.queue)


def test_reset_and_step_info_have_contract_keys(env):
    _, info = env.reset(seed=0)
    _check_contract_info(info, env)
    assert info["step_index"] == 0
    policy = CoolestFirstPolicy()
    for i in range(10):
        _, _, term, trunc, info = env.step(policy(env))
        _check_contract_info(info, env)
        assert info["step_index"] == i + 1
        if term or trunc:
            break


def test_state_snapshot_has_every_key(env):
    env.reset(seed=0)
    snap = env.get_state_snapshot()
    assert set(snap) == set(STATE_SNAPSHOT_KEYS) == set(StateSnapshot.__annotations__)
    assert len(STATE_SNAPSHOT_KEYS) == 21


def _assert_same_as_info(snap, info):
    shared = set(snap) & set(info)
    assert set(REQUIRED_INFO_KEYS) <= shared
    assert {"t", "jobs_completed", "total_violations", "conditions", "discrete_state"} <= shared
    for key in shared:
        if isinstance(info[key], np.ndarray):
            np.testing.assert_array_equal(snap[key], info[key], err_msg=key)
        else:
            assert snap[key] == info[key], key


def test_state_snapshot_after_reset_matches_info(env):
    _, info = env.reset(seed=0)
    snap = env.get_state_snapshot()
    _assert_same_as_info(snap, info)
    assert snap["compute_power_kw"] == 0.0
    assert snap["sla_violations"] == 0
    assert snap["cooling_power_kw"] > 0


def test_state_snapshot_matches_info_every_step():
    # Hot room with no cooling, random placement: violations do happen.
    env = ThermalGPUEnv(EnvConfig(max_steps=200, cooling_levels=(0.0,),
                                  thermal=ThermalParams(ambient_temp=45.0)))
    policy = RandomPolicy(0)
    _, info = env.reset(seed=0)
    per_step = []
    for _ in range(200):
        _, _, term, trunc, info = env.step(policy(env))
        snap = env.get_state_snapshot()
        _assert_same_as_info(snap, info)
        per_step.append(snap["sla_violations"])
        if term or trunc:
            break
    # sla_violations is per step, total_violations is the running sum.
    assert max(per_step) > 0
    assert snap["total_violations"] == sum(per_step) > max(per_step)


def test_state_snapshot_extra_keys(env):
    env.reset(seed=1)
    policy = CoolestFirstPolicy()
    for _ in range(8):
        _, _, _, _, info = env.step(policy(env))
    snap = env.get_state_snapshot()
    n = env.cfg.n_racks
    assert snap["t"] == snap["step_index"] == env.t == 8
    assert snap["max_steps"] == 30
    assert snap["running_jobs"] == info["running"]
    assert snap["ambient_temp"] == env.dc.ambient_temp
    for key in ("rack_inlet_temps", "rack_cooling_levels"):
        assert snap[key].shape == (n,)
    np.testing.assert_array_equal(snap["rack_cooling_levels"],
                                  [r.cooling_level for r in env.dc.racks])
    assert snap["free_gpus"] + snap["running_jobs"] + snap["offline_gpus"] <= env.n_gpus
    assert snap["compute_power_kw"] > 0


def test_state_snapshot_does_not_change_the_episode():
    a = ThermalGPUEnv(EnvConfig(max_steps=30))
    b = ThermalGPUEnv(EnvConfig(max_steps=30))
    pa, pb = CoolestFirstPolicy(), CoolestFirstPolicy()
    oa, _ = a.reset(seed=3)
    ob, _ = b.reset(seed=3)
    for _ in range(30):
        b.get_state_snapshot()
        oa, ra, ta, ua, _ = a.step(pa(a))
        ob, rb, tb, ub, _ = b.step(pb(b))
        np.testing.assert_array_equal(oa, ob)
        assert (ra, ta, ua) == (rb, tb, ub)
        if ta or ua:
            break


def test_state_snapshot_conditions_is_a_copy(env):
    env.reset(seed=0)
    snap = env.get_state_snapshot()
    snap["conditions"]["ambient_temp"] = -100.0
    assert env.conditions["ambient_temp"] != -100.0


# ---------------------------------------------------------------- agent contract
class DummyAgent:
    """Smallest possible contract implementation: always defers."""

    def __init__(self, env):
        self.env = env
        self.updates = 0

    def select_action(self, obs, info=None, explore=True):
        return [self.env.defer_action] + [0] * (len(self.env.action_space.nvec) - 1)

    def update(self, obs, action, reward, next_obs, terminated, truncated, info=None):
        self.updates += 1
        return {"updates": self.updates}

    def save(self, path):
        pass

    def load(self, path):
        pass

    def get_metadata(self):
        return {"name": "dummy", "type": "test"}


def _run_agent(agent, env, steps=5):
    obs, info = env.reset(seed=0)
    for _ in range(steps):
        action = agent.select_action(obs, info, explore=False)
        assert env.action_space.contains(np.asarray(action, dtype=np.int64))
        nobs, r, term, trunc, info = env.step(action)
        assert isinstance(agent.update(obs, action, r, nobs, term, trunc, info), dict)
        obs = nobs


def test_dummy_agent_satisfies_contract(env):
    agent = DummyAgent(env)
    assert isinstance(agent, AgentContract)
    _run_agent(agent, env)
    assert agent.updates == 5


def test_baseline_policy_alone_is_not_an_agent():
    assert not isinstance(CoolestFirstPolicy(), AgentContract)


def test_as_agent_satisfies_contract(env):
    agent = as_agent(CoolestFirstPolicy(), env)
    assert isinstance(agent, BaselineAgent)
    assert isinstance(agent, AgentContract)
    _run_agent(agent, env)
    meta = agent.get_metadata()
    assert meta["name"] == "coolest_first"
    assert meta["type"] == "baseline"
    assert meta["policy_class"] == "CoolestFirstPolicy"
    assert agent.update(None, None, 0.0, None, False, False) == {}


@pytest.mark.parametrize("name", list(BASELINES))
def test_as_agent_acts_exactly_like_the_policy(name):
    env_a = ThermalGPUEnv(EnvConfig(max_steps=60))
    env_b = ThermalGPUEnv(EnvConfig(max_steps=60))
    raw, wrapped = BASELINES[name](), as_agent(BASELINES[name](), env_b)
    raw.reset(0)
    wrapped.reset(0)
    obs, info = env_a.reset(seed=0)
    env_b.reset(seed=0)
    for _ in range(60):
        a = raw(env_a)
        b = wrapped.select_action(obs, info)
        assert np.array_equal(np.asarray(a), np.asarray(b))
        obs, _, term, trunc, info = env_a.step(a)
        env_b.step(b)
        if term or trunc:
            break


def test_wrapping_leaves_run_episode_unchanged():
    env = ThermalGPUEnv(EnvConfig(max_steps=60))
    policy = RoundRobinPolicy()
    before = run_episode(env, policy, seed=2)
    as_agent(policy, env).get_metadata()
    assert run_episode(env, policy, seed=2) == before


def test_baseline_agent_save_load(env, tmp_path):
    agent = as_agent(CoolestFirstPolicy(cooling=-1), env)
    path = tmp_path / "sub" / "f1_coolest_first.json"
    agent.save(path)
    assert path.exists()
    agent.load(path)
    other = as_agent(RoundRobinPolicy(), env)
    with pytest.raises(ValueError):
        other.load(path)
