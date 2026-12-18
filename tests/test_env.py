import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from src.env import EnvConfig, Job, RewardWeights, SyntheticWorkload, ThermalGPUEnv


class ListWorkload:
    """Deterministic workload: fixed jobs at fixed steps."""

    def __init__(self, jobs):
        self.jobs = jobs

    def reset(self, rng):
        self._pending = [Job(j.job_id, j.submit_step, j.duration, j.utilization) for j in self.jobs]

    def arrivals(self, step):
        out = [j for j in self._pending if j.submit_step == step]
        self._pending = [j for j in self._pending if j.submit_step != step]
        return out

    def exhausted(self, step):
        return not self._pending


def small_env(**kw):
    kw.setdefault("n_racks", 2)
    kw.setdefault("gpus_per_rack", 2)
    kw.setdefault("max_steps", 50)
    return ThermalGPUEnv(EnvConfig(**kw))


# --- Task 1.2 required tests ----------------------------------------------------

@pytest.mark.parametrize("kw", [{}, {"per_rack_cooling": True}, {"placement": "gpu"}])
def test_check_env_passes(kw):
    env = small_env(**kw)
    check_env(env, skip_render_check=True)


def test_same_seed_same_actions_identical():
    def rollout(seed):
        env = small_env(workload=SyntheticWorkload(arrival_rate=1.0, mean_duration=5))
        obs, _ = env.reset(seed=seed)
        act_rng = np.random.default_rng(123)
        traj = [obs]
        for _ in range(50):
            obs, r, term, trunc, info = env.step(act_rng.integers(env.action_space.nvec))
            traj.append(np.append(obs, r))
            if term or trunc:
                break
        return np.concatenate(traj)

    np.testing.assert_array_equal(rollout(7), rollout(7))
    assert not np.array_equal(rollout(7), rollout(8))


def test_out_of_range_action_raises():
    env = small_env()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step([env.n_targets + 1, 0])
    with pytest.raises(ValueError):
        env.step([0, len(env.cfg.cooling_levels)])
    with pytest.raises(ValueError):
        env.step([0])                     # wrong shape


def test_placement_on_full_rack_is_invalid_and_penalized():
    jobs = [Job(i, 0, 100) for i in range(3)]
    env = small_env(workload=ListWorkload(jobs))
    env.reset(seed=0)
    _, _, _, _, i1 = env.step([0, 3])
    _, _, _, _, i2 = env.step([0, 3])
    assert not i1["invalid_action"] and not i2["invalid_action"]
    _, _, _, _, i3 = env.step([0, 3])         # rack 0 has only 2 GPUs
    assert i3["invalid_action"]
    assert i3["reward_terms"]["invalid"] < 0
    assert i3["queue_len"] == 1 and i3["running"] == 2


def test_truncates_at_max_steps_and_requires_reset():
    env = small_env(max_steps=10)
    env.reset(seed=0)
    for k in range(10):
        _, _, term, trunc, _ = env.step([env.defer_action, 3])
        assert trunc == (k == 9)
    with pytest.raises(RuntimeError):
        env.step([env.defer_action, 3])
    env.reset(seed=0)
    env.step([env.defer_action, 3])


def test_discrete_state_in_bounds_over_random_rollout():
    env = small_env(per_rack_cooling=True, max_steps=300,
                    workload=SyntheticWorkload(arrival_rate=2.0, mean_duration=20))
    env.reset(seed=1)
    seen = set()
    for _ in range(300):
        s = env.discrete_state()
        assert len(s) == len(env.discrete_state_sizes)
        assert all(0 <= v < n for v, n in zip(s, env.discrete_state_sizes))
        idx = env.discrete_state_index()
        assert 0 <= idx < env.n_discrete_states
        seen.add(idx)
        env.step(env.action_space.sample())
    assert len(seen) > 5


# --- jobs / dynamics --------------------------------------------------------------

def test_job_runs_for_its_duration_and_completes():
    env = small_env(workload=ListWorkload([Job(0, 0, 3, 1.0)]))
    env.reset(seed=0)
    _, _, term, _, info = env.step([0, 3])
    assert info["running"] == 1
    for _ in range(2):
        _, r, term, _, info = env.step([env.defer_action, 3])
    assert info["jobs_completed"] == 1 and info["running"] == 0
    assert info["reward_terms"]["complete"] > 0
    assert term                                 # workload done, nothing queued/running
    job = env.completed[0]
    assert job.submit_step <= job.start_step <= job.finish_step


def test_rack_placement_picks_coolest_free_gpu():
    env = small_env(workload=ListWorkload([Job(0, 0, 10)]))
    env.reset(seed=0)
    env.dc.racks[1].gpus[0].temp = 70.0
    env.step([1, 3])
    assert env.dc.racks[1].gpus[1].job_id == 0


def test_no_jobs_lost():
    env = small_env(max_steps=400, workload=SyntheticWorkload(arrival_rate=1.5, mean_duration=10))
    env.reset(seed=3)
    total_arrived = len(env.queue)
    rng = np.random.default_rng(0)
    for _ in range(400):
        before = len(env.queue) + len(env.running) + len(env.completed)
        env.step(rng.integers(env.action_space.nvec))
        after = len(env.queue) + len(env.running) + len(env.completed)
        total_arrived += after - before
        assert after >= before
    assert len(env.queue) + len(env.running) + len(env.completed) == total_arrived


def test_low_cooling_full_load_causes_throttle_penalty_and_drops():
    jobs = [Job(i, 0, 500) for i in range(4)]
    env = small_env(workload=ListWorkload(jobs), cooling_levels=(0.0, 1.0), max_steps=60)
    env.reset(seed=0)
    for _ in range(4):
        env.step([0 if env.dc.racks[0].gpus[-1].available else 1, 0])
    terms = []
    for _ in range(40):
        _, _, _, _, info = env.step([env.defer_action, 0])
        terms.append(info["reward_terms"])
    assert any(t["throttle"] < 0 for t in terms)
    assert info["jobs_dropped"] > 0
    assert any(j.restarts > 0 for j in env.queue) or any(j.restarts > 0 for j in env.running.values())


def test_more_cooling_costs_more_energy_reward():
    def energy_term(level_idx):
        env = small_env(workload=ListWorkload([]))
        env.reset(seed=0)
        return env.step([env.defer_action, level_idx])[4]["reward_terms"]["energy"]

    assert energy_term(3) < energy_term(0) < 0


def test_reward_is_sum_of_terms_and_weights_apply():
    env = small_env(reward=RewardWeights(energy=0.0, wait=1.0, complete=0.0))
    env.reset(seed=0)
    _, r, _, _, info = env.step([env.defer_action, 0])
    assert r == pytest.approx(sum(info["reward_terms"].values()))
    assert info["reward_terms"]["energy"] == 0.0
    assert info["reward_terms"]["wait"] == -len(env.queue)


# --- helpers / hooks -----------------------------------------------------------------

def test_flat_action_roundtrip():
    env = small_env(per_rack_cooling=True)
    assert env.n_flat_actions == (env.n_targets + 1) * 4 * 4
    for a in range(env.n_flat_actions):
        act = env.flat_to_action(a)
        assert env.action_space.contains(act)
        assert env.action_to_flat(act) == a


def test_obs_layout_matches_state():
    env = small_env()
    obs, _ = env.reset(seed=0)
    assert obs.shape == (env.obs_dim,) and obs.dtype == np.float32
    L = env.obs_layout
    np.testing.assert_allclose(obs[L["rack_cooling"]], [1.0, 1.0])
    assert obs[L["time"]] == 0.0
    env.step([env.defer_action, 0])
    obs = env._obs()
    np.testing.assert_allclose(obs[L["rack_cooling"]], [0.25, 0.25])


def test_hooks_rack_view_and_ambient():
    env = small_env()
    env.reset(seed=0)
    v = env.rack_view(0)
    assert v["free_gpus"] == 2 and len(v["temps"]) == 2
    env.set_ambient(35.0)
    _, _, _, _, info = env.step([env.defer_action, 3])
    assert info["conditions"]["ambient_temp"] == 35.0
    assert min(env.dc.temperatures()) > 25.0
    env.reset(seed=0)
    assert env.dc.ambient_temp == 25.0


def test_bad_config_raises():
    with pytest.raises(ValueError):
        EnvConfig(placement="row")
    with pytest.raises(ValueError):
        EnvConfig(cooling_levels=(1.5,))
    with pytest.raises(ValueError):
        EnvConfig(temp_bin_edges=(80.0, 60.0))


def test_info_matches_team_contract():
    """INTEGRATION.md 1.1: reset()/step() info must carry the shared keys."""
    env = ThermalGPUEnv(EnvConfig())
    _, info = env.reset(seed=0)
    required = {
        "rack_temps", "rack_utils", "cooling_power_kw", "compute_power_kw",
        "queue_length", "sla_violations", "pue", "step_index",
    }
    assert required <= info.keys()

    _, _, _, _, info = env.step(env.action_space.sample())
    assert required <= info.keys()
    assert info["rack_temps"].shape == (env.cfg.n_racks,)
    assert info["rack_utils"].shape == (env.cfg.n_racks,)
    assert np.all(info["rack_utils"] >= 0.0) and np.all(info["rack_utils"] <= 1.0)
    assert info["pue"] >= 1.0
    assert info["step_index"] == 1
