import numpy as np
import pytest

from src.baselines import CoolestFirstPolicy, RandomPolicy
from src.env import AdaptiveConfig, EnvConfig, Event, ThermalGPUEnv

RENDER_EXTRAS = {
    "rack_gpu_grid", "rack_faults", "zone_airflow", "tariff_is_peak",
    "sla_success_rate", "throttled_racks", "active_hrl_mode", "drift_active",
}


def make(max_steps=60, **kw):
    return ThermalGPUEnv(EnvConfig(max_steps=max_steps, **kw))


def adaptive_env(events=(), max_steps=60, **kw):
    return make(max_steps, adaptive=AdaptiveConfig(events=tuple(events)), **kw)


def run(env, n, seed=0):
    policy = CoolestFirstPolicy()
    env.reset(seed=seed)
    out = None
    for _ in range(n):
        out = env.step(policy(env))
    return out


# ------------------------------------------------------------- get_render_state
def test_render_state_has_snapshot_keys_and_extras():
    env = make()
    run(env, 10)
    render, snap = env.get_render_state(), env.get_state_snapshot()
    assert set(render) == set(snap) | RENDER_EXTRAS
    for key, val in snap.items():
        if isinstance(val, np.ndarray):
            np.testing.assert_array_equal(render[key], val)
        else:
            assert render[key] == val, key


def test_render_state_extras_values():
    env = make(n_racks=4, gpus_per_rack=3)
    env.reset(seed=0)
    r = env.get_render_state()
    assert r["rack_gpu_grid"] == [[1, 1, 1]] * 4          # nothing placed yet
    assert r["rack_faults"] == [False] * 4
    assert r["throttled_racks"] == 0
    assert r["tariff_is_peak"] is False
    assert r["active_hrl_mode"] is None
    assert r["drift_active"] is False
    assert len(r["zone_airflow"]) == 2
    assert all(isinstance(z, float) for z in r["zone_airflow"])

    run(env, 20)
    r = env.get_render_state()
    busy = sum(row.count(0) for row in r["rack_gpu_grid"])
    assert busy == len(env.running)
    arrived = len(env.completed) + len(env.queue) + len(env.running)
    assert r["sla_success_rate"] == pytest.approx(len(env.completed) / arrived)
    assert 0.0 <= r["sla_success_rate"] <= 1.0


def test_render_state_zone_airflow_uses_halves_and_efficiency():
    env = make(n_racks=4, per_rack_cooling=True)
    env.reset(seed=0)
    env.apply_cooling([0, 0, 3, 3])                       # 0.25, 0.25, 1.0, 1.0
    assert env.get_render_state()["zone_airflow"] == [0.25, 1.0]
    env.inject_drift({"rack_fault": 3})
    assert env.get_render_state()["zone_airflow"] == pytest.approx([0.25, (1.0 + 0.45) / 2])


def test_render_state_sla_rate_zero_when_nothing_arrived():
    from src.env import SyntheticWorkload
    env = ThermalGPUEnv(EnvConfig(max_steps=5, workload=SyntheticWorkload(arrival_rate=0.0)))
    env.reset(seed=0)
    assert env.get_render_state()["sla_success_rate"] == 0.0


def test_render_state_rack_faults_and_throttled_racks():
    env = make(n_racks=2, gpus_per_rack=2)
    env.reset(seed=0)
    for g in env.dc.racks[1].gpus:
        g.offline = True
    env.dc.racks[0].gpus[0].throttled = True
    r = env.get_render_state()
    assert r["rack_faults"] == [False, True]
    assert r["throttled_racks"] == 1
    assert r["rack_gpu_grid"][1] == [0, 0]


def test_render_state_drift_active_follows_scheduler_events():
    env = adaptive_env([Event("ambient_shift", start=5, duration=3, magnitude=4.0)])
    env.reset(seed=0)
    policy = CoolestFirstPolicy()
    seen = []
    for _ in range(10):
        env.step(policy(env))
        seen.append((env.t, env.get_render_state()["drift_active"]))
    assert [t for t, active in seen if active] == [5, 6, 7]


# ------------------------------------------------------------------ inject_drift
def test_inject_ambient_offset_is_relative_to_config_and_not_cumulative():
    env = make()
    env.reset(seed=0)
    base = env.cfg.thermal.ambient_temp
    env.inject_drift({"ambient_offset": 7.0})
    env.inject_drift({"ambient_offset": 7.0})
    assert env.dc.ambient_temp == base + 7.0
    assert env.conditions["ambient_temp"] == base + 7.0
    env.inject_drift({"ambient_heatwave": 3.0})
    assert env.dc.ambient_temp == base + 3.0
    env.reset(seed=0)
    assert env.dc.ambient_temp == base


def test_inject_ambient_adds_to_adaptive_cycle():
    env = adaptive_env([Event("ambient_shift", start=0, magnitude=2.0)])
    env.reset(seed=0)
    env.inject_drift({"ambient_offset": 5.0})
    assert env.dc.ambient_temp == env.cfg.thermal.ambient_temp + 5.0 + 2.0


@pytest.mark.parametrize("adaptive", [False, True])
def test_inject_rack_fault_persists_until_reset(adaptive):
    env = adaptive_env([Event("ambient_shift", 0, magnitude=0.5)]) if adaptive else make()
    env.reset(seed=0)
    env.inject_drift({"rack_fault": 2})
    policy = CoolestFirstPolicy()
    for _ in range(5):
        env.step(policy(env))
        assert env.dc.racks[2].cooling_efficiency == 0.45
        assert env.conditions["cooling_efficiency"][2] == 0.45
        assert [r.cooling_efficiency for i, r in enumerate(env.dc.racks) if i != 2] == [1.0] * 3
    env.reset(seed=0)
    assert [r.cooling_efficiency for r in env.dc.racks] == [1.0] * 4


def test_inject_cooling_efficiency_scalar_and_list():
    env = make()
    env.reset(seed=0)
    env.inject_drift({"cooling_efficiency": 0.7})
    assert [r.cooling_efficiency for r in env.dc.racks] == [0.7] * 4
    env.inject_drift({"cooling_efficiency": [1.0, 0.9, 0.8, 0.6]})
    assert [r.cooling_efficiency for r in env.dc.racks] == [1.0, 0.9, 0.8, 0.6]
    env.inject_drift({"cooling_efficiency": 1.0, "rack_fault": 0})   # fault wins for its rack
    assert [r.cooling_efficiency for r in env.dc.racks] == [0.45, 1.0, 1.0, 1.0]


def test_inject_efficiency_overrides_scheduler_failure():
    env = adaptive_env([Event("cooling_failure", start=0, magnitude=0.8, target=1)])
    env.reset(seed=0)
    assert env.dc.racks[1].cooling_efficiency == pytest.approx(0.2)
    env.inject_drift({"cooling_efficiency": [1.0, 0.9, 1.0, 1.0]})
    env.step(CoolestFirstPolicy()(env))
    assert env.dc.racks[1].cooling_efficiency == 0.9


def test_rack_fault_heats_the_rack():
    def max_temp(fault):
        env = make(max_steps=200, per_rack_cooling=True)
        env.reset(seed=0)
        if fault:
            env.inject_drift({"rack_fault": 0})
        run_policy = CoolestFirstPolicy(cooling=0)
        for _ in range(200):
            env.step(run_policy(env))
        return env.get_state_snapshot()["rack_temps"][0]
    assert max_temp(True) > max_temp(False)


@pytest.mark.parametrize("adaptive", [False, True])
def test_inject_load_spike_adds_jobs(adaptive):
    def arrived(spike):
        env = adaptive_env([Event("ambient_shift", 0, magnitude=0.5)]) if adaptive else make()
        env.reset(seed=0)
        if spike:
            env.inject_drift({"load_spike_rate": 3.0})
        policy = CoolestFirstPolicy()
        for _ in range(30):
            env.step(policy(env))
        assert env.conditions["load_spike_rate"] == (3.0 if spike else 0.0)
        return len(env.completed) + len(env.queue) + len(env.running)
    assert arrived(True) > arrived(False) + 30


def test_inject_unknown_keys_raise_and_apply_nothing():
    env = make()
    env.reset(seed=0)
    with pytest.raises(ValueError, match=r"\['bogus', 'heat'\]"):
        env.inject_drift({"bogus": 1, "heat": 2, "ambient_offset": 5.0})
    assert env.dc.ambient_temp == env.cfg.thermal.ambient_temp


@pytest.mark.parametrize("bad", [
    {"rack_fault": 4}, {"rack_fault": -1}, {"rack_fault": 1.5}, {"rack_fault": True},
    {"cooling_efficiency": 1.5}, {"cooling_efficiency": [1.0, 1.0]},
    {"cooling_efficiency": "x"}, {"load_spike_rate": -1.0},
    {"ambient_offset": float("nan")}, {"ambient_offset": 1.0, "ambient_heatwave": 2.0},
])
def test_inject_bad_values_raise_and_apply_nothing(bad):
    env = make()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.inject_drift({**bad, "cooling_efficiency": 0.5} if "cooling_efficiency" not in bad
                         else bad)
    assert [r.cooling_efficiency for r in env.dc.racks] == [1.0] * 4


# ------------------------------------------------------------- no side effects
@pytest.mark.parametrize("adaptive", [False, True])
def test_step_unchanged_when_methods_are_not_called_or_only_read(adaptive):
    def rollout(read):
        env = adaptive_env([Event("cooling_failure", 10, 20, 0.5, 1)]) if adaptive else make()
        policy = RandomPolicy(3)
        obs, _ = env.reset(seed=3)
        out = [obs]
        for _ in range(60):
            if read:
                env.get_render_state()
            obs, r, te, tr, info = env.step(policy(env))
            out.append((obs.tobytes(), r, te, tr, info["total_energy_kwh"], info["queue_len"]))
        return out
    a, b = rollout(False), rollout(True)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1:] == b[1:]


def test_empty_inject_drift_changes_nothing():
    def rollout(inject):
        env = make()
        policy = RandomPolicy(1)
        env.reset(seed=1)
        if inject:
            env.inject_drift({})
        return [env.step(policy(env))[1] for _ in range(60)]
    assert rollout(False) == rollout(True)


def test_drift_active_includes_injected_drift():
    env = make()                                           # no scheduler at all
    env.reset(seed=0)
    assert env.get_render_state()["drift_active"] is False
    env.inject_drift({"ambient_offset": 0.0, "cooling_efficiency": 1.0, "load_spike_rate": 0.0})
    assert env.get_render_state()["drift_active"] is False   # neutral values are not drift
    for drift in ({"ambient_offset": 3.0}, {"rack_fault": 1}, {"load_spike_rate": 0.5},
                  {"cooling_efficiency": [1.0, 1.0, 0.9, 1.0]}):
        env.reset(seed=0)
        env.inject_drift(drift)
        env.step(CoolestFirstPolicy()(env))
        assert env.get_render_state()["drift_active"] is True, drift
        env.reset(seed=0)
        assert env.get_render_state()["drift_active"] is False


def test_load_spike_without_adaptive_config_uses_default_job_length():
    from src.env.thermal_env import SPIKE_JOB_ID_BASE
    assert AdaptiveConfig().spike_mean_duration == 20.0
    env = make(max_steps=300)
    assert env.cfg.adaptive is None
    env.reset(seed=0)
    env.inject_drift({"load_spike_rate": 1.0})
    for _ in range(300):
        env.step(CoolestFirstPolicy()(env))
    spikes = [j for j in env.completed if j.job_id >= SPIKE_JOB_ID_BASE]
    assert len(spikes) > 100
    assert 10 < np.mean([j.duration for j in spikes]) < 30


# Reward hash of one full default episode (seed 0, coolest_first), recorded on
# main 55e8774 before these methods existed.
GOLDEN_DEFAULT = ("914d920fcc73f8a6037783e13fb7399e2fd27a655af4f76fba05ebebe14aa6ba",
                  -150.2910341397958)


def test_no_injected_drift_matches_main_exactly():
    import hashlib
    env = ThermalGPUEnv(EnvConfig())
    assert env.cfg.adaptive is None
    policy = CoolestFirstPolicy()
    env.reset(seed=0)
    h, total = hashlib.sha256(), 0.0
    while True:
        _, r, term, trunc, info = env.step(policy(env))
        h.update(repr((r, info["reward_terms"]["energy"])).encode())
        total += r
        assert info["conditions"]["load_spike_rate"] == 0.0
        assert not any(j.job_id >= 1_000_000_000 for j in env.queue)
        if term or trunc:
            break
    assert (h.hexdigest(), total) == GOLDEN_DEFAULT
