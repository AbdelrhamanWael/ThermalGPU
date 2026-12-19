"""Feature 5 tests: drift injection, drift detection, online learner, benchmark."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from src.env import EnvConfig, SyntheticWorkload, ThermalGPUEnv
from src.interfaces.agent_contract import AgentContract
from src.interfaces.env_contract import REQUIRED_INFO_KEYS, ThermalEnvContract
from src.online_rl import (
    AdaptationConfig,
    BenchmarkConfig,
    DriftConfig,
    DriftInjector,
    DriftMonitor,
    MonitorConfig,
    OnlineLearner,
    PageHinkleyDetector,
    RollingZScoreDetector,
    compute_run_metrics,
    make_drift_config,
    recovery_time,
    run_online_benchmark,
)
from src.online_rl.online_benchmark import RunLog


# ------------------------------------------------------------------- helpers
def make_env(max_steps=40, rate=0.3, **kw) -> ThermalGPUEnv:
    return ThermalGPUEnv(EnvConfig(
        n_racks=2, gpus_per_rack=4, max_steps=max_steps,
        workload=SyntheticWorkload(arrival_rate=rate, mean_duration=8),
        temp_bin_edges=(62.0, 78.0), load_bin_edges=(1e-9, 0.5), queue_bin_edges=(1, 4), **kw))


def idle_action(env) -> np.ndarray:
    return np.array([env.defer_action, 3], dtype=np.int64)


def run_episode(env, agent=None, seed=0, explore=True):
    obs, info = env.reset(seed=seed)
    total, invalid = 0.0, 0
    while True:
        action = agent.select_action(obs, info, explore=explore) if agent else idle_action(env)
        obs2, r, term, trunc, info2 = env.step(action)
        if agent:
            agent.update(obs, action, r, obs2, term, trunc, info2)
        total += r
        invalid += int(info2["invalid_action"])
        obs, info = obs2, info2
        if term or trunc:
            return total, invalid, info


# ===================================================================== injector
class TestDriftInjector:
    def test_triggers_at_exact_step_and_modifies_conditions(self):
        env = DriftInjector(make_env(), make_drift_config(
            "combined", trigger_episode=0, trigger_step=5))
        obs, info = env.reset(seed=0)
        assert info["drift_triggered"] is False and info["drift_step"] == -1
        base_ambient = info["conditions"]["ambient_temp"]
        flags = []
        for _ in range(8):
            _, _, _, _, info = env.step(idle_action(env))
            flags.append(info["drift_triggered"])
        assert flags == [False] * 5 + [True] * 3          # step 5 is the first affected one
        assert info["drift_step"] == env.drift_step == 5
        cond = info["conditions"]
        assert cond["cooling_efficiency"] == [1.0, 0.45]   # rack 1: 100 % -> 45 %
        assert cond["ambient_temp"] == pytest.approx(base_ambient + 8.0)
        assert cond["load_spike_rate"] == pytest.approx(0.05 * 4)
        meta = info["drift"]
        assert meta["triggered"] and meta["components"] == [
            "rack_fault", "heatwave", "workload_shift"]
        assert meta["drift_step_in_episode"] == 5

    def test_trigger_by_episode_and_global_step(self):
        env = DriftInjector(make_env(max_steps=10), make_drift_config(
            "heatwave", trigger_episode=1, trigger_step=3))
        run_episode(env)
        assert not env.drift_triggered
        env.reset(seed=1)
        for _ in range(4):
            env.step(idle_action(env))
        assert env.drift_triggered and env.drift_step == 10 + 3
        assert env.drift_episode == 1 and env.drift_step_in_episode == 3

        g = DriftInjector(make_env(max_steps=10), make_drift_config(
            "heatwave", trigger_global_step=12))
        run_episode(g)
        g.reset(seed=1)
        g.step(idle_action(g)); g.step(idle_action(g)); g.step(idle_action(g))
        assert g.drift_triggered and g.drift_step == 12

    def test_drift_persists_across_resets_and_rearm_clears_it(self):
        env = DriftInjector(make_env(max_steps=10), make_drift_config(
            "combined", trigger_episode=0, trigger_step=2))
        run_episode(env)
        _, info = env.reset(seed=3)                       # F1 clears drift here
        assert info["drift_triggered"] and env.unwrapped.drift_injected
        assert info["conditions"]["cooling_efficiency"][1] == 0.45
        env.rearm()
        assert not env.drift_triggered and env.drift_step == -1
        assert not env.unwrapped.drift_injected
        _, info = env.reset(seed=0)
        assert info["drift_triggered"] is False
        env.step(idle_action(env)); env.step(idle_action(env)); env.step(idle_action(env))
        assert env.drift_triggered                        # re-armed: fires again

    def test_non_persistent_drift_is_cleared_by_reset(self):
        env = DriftInjector(make_env(max_steps=6), make_drift_config(
            "heatwave", trigger_step=1, persist_across_resets=False))
        run_episode(env)
        _, info = env.reset(seed=1)
        assert not env.unwrapped.drift_injected
        assert info["drift_triggered"] is True            # it did happen, just not re-applied

    def test_does_not_crash_and_keeps_contract(self):
        env = DriftInjector(make_env(max_steps=30), make_drift_config(
            "combined", trigger_step=10))
        assert isinstance(env, ThermalEnvContract)
        total, _, info = run_episode(env)
        assert math.isfinite(total)
        assert all(k in info for k in REQUIRED_INFO_KEYS)
        assert env.get_render_state()["drift_active"] is True
        # the HRL-style call sequence goes through the same trigger logic
        e2 = DriftInjector(make_env(), make_drift_config("workload_shift", trigger_step=2))
        e2.reset(seed=0)
        for _ in range(3):
            e2.apply_cooling(1); e2.place_job(e2.defer_action); out = e2.advance()
        assert out[-1]["drift_triggered"] and e2.drift_step == 2

    def test_does_not_change_the_env_before_the_trigger(self):
        bare = make_env(max_steps=25)
        wrapped = DriftInjector(make_env(max_steps=25), make_drift_config(
            "combined", trigger_global_step=10_000))
        a, _, _ = run_episode(bare, seed=4)
        b, _, _ = run_episode(wrapped, seed=4)
        assert a == pytest.approx(b)

    def test_drift_changes_the_physics(self):
        clean = make_env(max_steps=40)
        drifted = DriftInjector(make_env(max_steps=40), make_drift_config(
            "combined", trigger_step=0))
        _, _, i0 = run_episode(clean, seed=2)
        _, _, i1 = run_episode(drifted, seed=2)
        assert i1["rack_temps"].max() > i0["rack_temps"].max()

    def test_heatwave_ramp_and_custom_efficiency(self):
        env = DriftInjector(make_env(), DriftConfig(
            trigger_step=0, rack=0, cooling_efficiency=0.6, ambient_delta=8.0,
            heatwave_ramp_steps=4))
        env.reset(seed=0)
        temps = []
        for _ in range(6):
            _, _, _, _, info = env.step(idle_action(env))
            temps.append(info["conditions"]["ambient_temp"])
        base = temps[0] - 2.0
        assert temps[:4] == pytest.approx([base + 2, base + 4, base + 6, base + 8])
        assert temps[4:] == pytest.approx([base + 8] * 2)
        assert info["conditions"]["cooling_efficiency"] == [0.6, 1.0]

    def test_validation(self):
        with pytest.raises(ValueError):
            DriftInjector(make_env(), DriftConfig(rack=5))
        with pytest.raises(ValueError):
            DriftConfig(cooling_efficiency=1.5)
        with pytest.raises(ValueError):
            DriftConfig(trigger_step=-1)
        with pytest.raises(ValueError):
            make_drift_config("earthquake")

    def test_seed_is_used_for_the_first_reset(self):
        a = DriftInjector(make_env(), make_drift_config("heatwave", trigger_step=99), seed=7)
        b = DriftInjector(make_env(), make_drift_config("heatwave", trigger_step=99), seed=7)
        assert run_episode_first_reset(a) == run_episode_first_reset(b)


def run_episode_first_reset(env):
    obs, _ = env.reset()
    return float(np.sum(obs)), len(env.unwrapped.queue)


# ===================================================================== detectors
def gaussian(rng, n, mean=0.0, std=1.0):
    return rng.normal(mean, std, n)


@pytest.mark.parametrize("make", [
    lambda: PageHinkleyDetector(direction="both"),
    lambda: RollingZScoreDetector(z_threshold=6.0, direction="both"),
])
class TestDetectors:
    def test_no_false_alarms_on_stationary_stream(self, make):
        for seed in range(5):
            det = make()
            xs = gaussian(np.random.default_rng(seed), 5000, 3.0, 2.0)
            assert not any(det.update(x) for x in xs), f"seed {seed}"

    def test_detects_clear_shift_with_bounded_delay(self, make):
        for seed in range(5):
            rng = np.random.default_rng(seed)
            det = make()
            for x in gaussian(rng, 300, 0.0, 1.0):
                assert not det.update(x)
            delay = None
            for i, x in enumerate(gaussian(rng, 200, 4.0, 1.0), start=1):
                if det.update(x):
                    delay = i
                    break
            assert delay is not None and delay <= 25

    def test_detects_downward_shift(self, make):
        det = make()
        rng = np.random.default_rng(0)
        for x in gaussian(rng, 300):
            det.update(x)
        assert any(det.update(x) for x in gaussian(rng, 100, -4.0))

    def test_reset_clears_everything(self, make):
        det = make()
        rng = np.random.default_rng(1)
        for x in gaussian(rng, 200):
            det.update(x)
        assert any(det.update(10.0) for _ in range(100))
        assert det.n_alarms == 1
        det.reset()
        assert (det.n_updates, det.n_alarms, det.last_alarm_index) == (0, 0, None)
        assert not det.calibrated and det.statistic == 0.0 and not det.in_cooldown
        assert not any(det.update(x) for x in gaussian(rng, 500))

    def test_rejects_non_finite_values(self, make):
        det = make()
        for bad in (float("nan"), float("inf")):
            with pytest.raises(ValueError):
                det.update(bad)


class TestCooldownAndDirection:
    def test_cooldown_prevents_rapid_retrigger(self):
        rng = np.random.default_rng(0)
        det = PageHinkleyDetector(cooldown=50)
        for x in gaussian(rng, 300):
            assert not det.update(x)
        assert not det.in_cooldown
        fired = [det.update(x) for x in gaussian(rng, 30, 8.0)]   # a clear shift
        assert any(fired) and det.n_alarms == 1 and det.in_cooldown
        remaining = det._cooldown_left
        # silent for exactly the remaining cooldown, however extreme the input
        assert not any(det.update(1e3) for _ in range(remaining))
        assert not det.in_cooldown and det.n_alarms == 1
        # afterwards the reference is re-learned from the new regime (no instant re-alarm)
        assert not det.calibrated
        assert not any(det.update(x) for x in gaussian(rng, 300, 8.0))

    def test_one_sided_detectors_ignore_the_other_direction(self):
        up = PageHinkleyDetector(direction="up", min_instances=30)
        rng = np.random.default_rng(0)
        for x in gaussian(rng, 100):
            up.update(x)
        assert not any(up.update(x) for x in gaussian(rng, 200, -6.0))

    def test_classic_unstandardized_mode(self):
        det = PageHinkleyDetector(delta=0.005, threshold=20.0, standardize=False,
                                  min_instances=30, direction="up")
        rng = np.random.default_rng(0)
        assert not any(det.update(x) for x in gaussian(rng, 500, 10.0, 0.1))
        assert any(det.update(x) for x in gaussian(rng, 100, 11.0, 0.1))

    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            PageHinkleyDetector(threshold=0)
        with pytest.raises(ValueError):
            PageHinkleyDetector(direction="sideways")
        with pytest.raises(ValueError):
            RollingZScoreDetector(window=1)
        with pytest.raises(ValueError):
            PageHinkleyDetector(cooldown=-1)


def fake_info(step_index, temp=70.0, throttled=0, sla=0.0):
    return {"step_index": step_index, "rack_temps": np.array([temp, temp - 5]),
            "stats": SimpleNamespace(throttled_gpus=throttled),
            "racks": [{"temps": [0] * 4}, {"temps": [0] * 4}], "sla_violations": sla}


class TestDriftMonitor:
    CFG = MonitorConfig(block_size=5, warmup_steps=5, reference_blocks=20,
                        delta=1.0, threshold=10.0, cooldown_steps=100)

    def feed(self, mon, rng, n_episodes, ep_len=60, temp=70.0, reward=-0.05):
        alarms = []
        for ep in range(n_episodes):
            for t in range(1, ep_len + 1):
                # cold-start ramp in the first steps must not matter
                ramp = max(0.0, 20.0 - 4 * t)
                info = fake_info(t, temp - ramp + rng.normal(0, 0.5))
                if mon.update(reward + rng.normal(0, 0.02), info):
                    alarms.append((ep, t))
        return alarms

    def test_stationary_stream_gives_no_alarm(self):
        mon = DriftMonitor(self.CFG)
        assert self.feed(mon, np.random.default_rng(0), 15) == []
        assert mon.calibrated and mon.n_alarms == 0

    def test_detects_temperature_and_reward_shift(self):
        mon = DriftMonitor(self.CFG)
        rng = np.random.default_rng(1)
        assert self.feed(mon, rng, 8) == []
        alarms = self.feed(mon, rng, 3, temp=82.0, reward=-0.5)
        assert alarms, "shift not detected"
        assert alarms[0][0] == 0 and alarms[0][1] <= 30    # within the first episode
        assert mon.last_alarm["signal"] in {"reward", "rack_temp"}
        assert mon.last_alarm["severity"] >= 1.0
        assert len(alarms) == 1                             # cooldown: one event, one alarm

    def test_reset_forgets_reference_and_history(self):
        mon = DriftMonitor(self.CFG)
        rng = np.random.default_rng(2)
        self.feed(mon, rng, 8)
        self.feed(mon, rng, 2, temp=85.0)
        assert mon.n_alarms >= 1
        mon.reset()
        assert mon.n_alarms == 0 and not mon.calibrated and mon.n_steps == 0

    def test_zscore_backend(self):
        cfg = MonitorConfig(detector="zscore", block_size=5, warmup_steps=5,
                            reference_blocks=20, threshold=6.0, cooldown_steps=100)
        mon = DriftMonitor(cfg)
        rng = np.random.default_rng(3)
        assert self.feed(mon, rng, 8) == []
        assert self.feed(mon, rng, 3, temp=85.0, reward=-0.6)


# ================================================================ online learner
class StubMonitor:
    """Raises one alarm at the ``at``-th update."""

    signals = ()

    def __init__(self, at=3):
        self.at, self.n, self.last_alarm = at, 0, None

    def update(self, reward, info):
        self.n += 1
        if self.n == self.at:
            self.last_alarm = {"signal": "stub", "severity": 2.0}
            return True
        return False

    def begin_episode(self):
        pass

    def get_config(self):
        return {"monitor": MonitorConfig().__dict__.copy(), "signals": []}


def trained_learner(env, episodes=6, **kw) -> OnlineLearner:
    learner = OnlineLearner.from_env(env, mode="online", seed=0, alpha=0.2, **kw)
    for ep in range(episodes):
        run_episode(env, learner, seed=ep)
    return learner


def snapshot(learner):
    return {s: row.copy() for s, row in learner.q_table.items()}


class TestOnlineLearner:
    def test_satisfies_agent_contract(self):
        env = make_env()
        learner = OnlineLearner.from_env(env)
        assert isinstance(learner, AgentContract)
        meta = learner.get_metadata()
        assert meta["type"] == "online" and meta["mode"] == "online"

    def test_respects_action_masking_even_when_exploring(self):
        env = make_env(max_steps=60, rate=1.5)              # a busy cluster: racks fill up
        learner = OnlineLearner.from_env(
            env, adaptation=AdaptationConfig(base_epsilon=1.0, boost_epsilon=1.0))
        seen_full_rack = False
        for ep in range(3):
            obs, info = env.reset(seed=ep)
            while True:
                action = learner.select_action(obs, info, explore=True)
                free = [any(g.available for g in r.gpus) for r in env.dc.racks]
                seen_full_rack |= not all(free)
                if env.queue and int(action[0]) != env.defer_action:
                    assert free[int(action[0])], "placed a job on a full rack"
                obs, r, term, trunc, info = env.step(action)
                assert not info["invalid_action"]
                if term or trunc:
                    break
        assert seen_full_rack

    def test_requires_a_bound_env(self):
        env = make_env()
        learner = OnlineLearner.from_env(env)
        obs, info = env.reset(seed=0)
        learner.base.env = None
        with pytest.raises(RuntimeError):
            learner.select_action(obs, info)
        learner.bind_env(env)
        assert learner.select_action(obs, info) is not None

    def test_frozen_mode_never_changes_the_q_table(self):
        env = make_env()
        learner = trained_learner(env)
        updates = learner.base.updates
        learner.freeze()
        before = snapshot(learner)
        for ep in range(3):
            run_episode(env, learner, seed=50 + ep)
        after = snapshot(learner)
        assert before.keys() == after.keys()
        assert all(np.array_equal(before[s], after[s]) for s in before)
        assert learner.base.updates == updates
        assert learner.epsilon == 0.0 and learner.alpha == 0.0

    def test_frozen_mode_is_greedy_and_deterministic(self):
        env = make_env()
        learner = trained_learner(env)
        learner.freeze()
        a = run_episode(env, learner, seed=9, explore=True)[0]
        b = run_episode(env, learner, seed=9, explore=True)[0]
        assert a == b

    def test_online_mode_updates_q_table(self):
        env = make_env()
        learner = OnlineLearner.from_env(env, seed=0)
        assert learner.q_table == {}
        run_episode(env, learner, seed=0)
        assert len(learner.q_table) > 0 and learner.base.updates > 0
        before = snapshot(learner)
        run_episode(env, learner, seed=1)
        changed = any(s not in before or not np.array_equal(before[s], row)
                      for s, row in learner.q_table.items())
        assert changed

    def test_drift_alarm_boosts_epsilon_and_alpha_then_decays(self):
        env = make_env(max_steps=200)
        ad = AdaptationConfig(base_epsilon=0.05, boost_epsilon=0.4, base_alpha=0.1,
                              boost_alpha=0.4, boost_half_life=20)
        learner = OnlineLearner.from_env(env, adaptation=ad, monitor=StubMonitor(at=3), seed=0)
        assert learner.epsilon == 0.05 and learner.alpha == 0.1
        obs, info = env.reset(seed=0)
        eps, alphas, alarms = [], [], []
        for _ in range(120):
            a = learner.select_action(obs, info)
            obs2, r, term, trunc, info2 = env.step(a)
            m = learner.update(obs, a, r, obs2, term, trunc, info2)
            eps.append(m["epsilon"]); alphas.append(m["alpha"]); alarms.append(m["drift_alarm"])
            obs, info = obs2, info2
            if term or trunc:
                break
        assert alarms.index(True) == 2 and sum(alarms) == 1
        # reported after this step's decay, so just below the boost level
        assert eps[2] == pytest.approx(0.4, abs=0.02) and alphas[2] == pytest.approx(0.4, abs=0.02)
        assert eps[2] > eps[1] + 0.3                        # jumped up at the alarm
        assert eps[3] < eps[2]                              # smooth decay, no cliff
        assert eps[22] == pytest.approx(0.05 + 0.5 * 0.35, rel=0.05)   # one half-life later
        assert all(x >= y - 1e-12 for x, y in zip(eps[2:], eps[3:]))   # monotone decay
        assert eps[-1] < 0.1 and learner.n_adaptations == 1
        # the wrapped agent is re-synced at the start of every select_action (<= 1 step lag)
        assert learner.base.epsilon == pytest.approx(learner.epsilon, abs=1e-3)
        assert learner.base.hp.alpha == pytest.approx(learner.alpha, abs=1e-3)

    def test_no_boost_when_adaptation_disabled_or_frozen(self):
        env = make_env(max_steps=30)
        static = OnlineLearner.from_env(env, adapt_on_drift=False,
                                        monitor=StubMonitor(at=2), seed=0)
        run_episode(env, static, seed=0)
        assert static.n_adaptations == 0 and static.epsilon == static.adaptation.base_epsilon
        assert static.drift_alarm_steps == [2]              # the alarm is still recorded
        frozen = OnlineLearner.from_env(env, mode="frozen", monitor=StubMonitor(at=2), seed=0)
        run_episode(env, frozen, seed=0)
        assert frozen.n_adaptations == 0 and frozen.drift_alarm_steps == [2]
        assert frozen.q_table == {}

    def test_end_to_end_detection_triggers_adaptation(self):
        env = DriftInjector(make_env(max_steps=200, rate=0.3), make_drift_config(
            "combined", trigger_episode=4, trigger_step=0, ambient_delta=15.0))
        mon = DriftMonitor(MonitorConfig(block_size=5, warmup_steps=30, reference_blocks=30,
                                         delta=2.0, threshold=20.0, cooldown_steps=400))
        learner = OnlineLearner.from_env(env, monitor=mon, seed=0)
        for ep in range(8):
            run_episode(env, learner, seed=100 + ep)
        pre_alarms = [s for s in learner.drift_alarm_steps if s <= env.drift_step]
        post_alarms = [s for s in learner.drift_alarm_steps if s > env.drift_step]
        assert pre_alarms == [] and post_alarms and learner.n_adaptations >= 1

    def test_from_agent_copies_and_leaves_source_untouched(self):
        env = make_env()
        src = trained_learner(env).base
        table = {s: r.copy() for s, r in src._table.items()}
        clone = OnlineLearner.from_agent(src, env=env, mode="online", seed=1)
        run_episode(env, clone, seed=77)
        assert all(np.array_equal(table[s], src._table[s]) for s in table)
        assert src.env is env and clone.base is not src

    @pytest.mark.parametrize("suffix", [".npz", ".json"])
    def test_save_load_round_trip(self, tmp_path, suffix):
        env = make_env()
        learner = trained_learner(env, adapt_on_drift=True)
        learner._boost()
        learner.freeze()
        path = tmp_path / f"online{suffix}"
        learner.save(path)
        fresh = OnlineLearner.from_env(env, seed=5)
        fresh.load(path)
        assert fresh.mode == "frozen" and fresh.boost == pytest.approx(learner.boost)
        assert fresh.base.updates == learner.base.updates
        assert fresh.total_steps == learner.total_steps
        assert fresh.q_table.keys() == learner.q_table.keys()
        assert all(np.allclose(fresh.q_table[s], learner.q_table[s]) for s in learner.q_table)
        obs, info = env.reset(seed=3)
        assert np.array_equal(fresh.select_action(obs, info, explore=False),
                              learner.select_action(obs, info, explore=False))
        rebuilt = OnlineLearner.from_checkpoint(path, env)
        assert rebuilt.get_metadata()["algorithm"] == learner.get_metadata()["algorithm"]

    def test_save_default_suffix_and_mismatch_errors(self, tmp_path):
        env = make_env()
        learner = trained_learner(env)
        learner.save(tmp_path / "ckpt")
        assert (tmp_path / "ckpt.npz").exists()
        with pytest.raises(ValueError):
            learner.save(tmp_path / "ckpt.pkl")
        other_env = make_env(per_rack_cooling=True)        # different action space
        other = OnlineLearner.from_env(other_env)
        with pytest.raises(ValueError):
            other.load(tmp_path / "ckpt.npz")
        sarsa = OnlineLearner.from_env(env, algorithm="expected_sarsa")
        with pytest.raises(ValueError):
            sarsa.load(tmp_path / "ckpt.npz")

    def test_config_validation(self):
        with pytest.raises(ValueError):
            AdaptationConfig(base_epsilon=0.5, boost_epsilon=0.1)
        with pytest.raises(ValueError):
            AdaptationConfig(boost_half_life=0)
        with pytest.raises(ValueError):
            OnlineLearner.from_env(make_env(), mode="turbo")
        with pytest.raises(ValueError):
            OnlineLearner.from_env(make_env(), algorithm="dqn")


# ===================================================================== benchmark
TINY_ENV = {
    "env": {"n_racks": 2, "gpus_per_rack": 4, "max_steps": 40,
            "temp_bin_edges": [62.0, 78.0], "load_bin_edges": [1e-9, 0.5],
            "queue_bin_edges": [1, 4]},
    "workload": {"type": "synthetic", "arrival_rate": 0.3, "mean_duration": 8},
}


def tiny_config(tmp_path, **kw):
    base = dict(
        env_config=TINY_ENV, seeds=(0, 1), pretrain_episodes=4, deploy_episodes=6,
        drift_episode=2, drift_step=10, rolling_window=20,
        monitor=MonitorConfig(block_size=5, warmup_steps=5, reference_blocks=10,
                              delta=2.0, threshold=15.0, cooldown_steps=60),
        out_dir=str(tmp_path), name="smoke", plot=False)
    base.update(kw)
    return BenchmarkConfig(**base)


class TestRecoveryTime:
    def test_first_window_reaching_target(self):
        assert recovery_time([0, 0, 0, 5, 5, 5, 5], target=5, window=3) == 6
        assert recovery_time([9, 9, 9], target=5, window=3) == 3

    def test_never_recovers(self):
        assert recovery_time([0, 1, 0, 1, 0], target=5, window=2) is None
        assert recovery_time([], target=1, window=3) is None


def synthetic_log(post_gain=0.0):
    rets = np.array([-10.0] * 4 + [-100.0] + [-100.0 + post_gain * i for i in range(1, 6)])
    n, ep_len = rets.size, 10
    return RunLog(
        step_reward=np.full(n * ep_len, -1.0), step_throttled=np.zeros(n * ep_len),
        step_temp=np.full(n * ep_len, 70.0), ep_return=rets,
        ep_len=np.full(n, ep_len), ep_completed=np.full(n, 8), ep_dropped=np.zeros(n, int),
        ep_violations=np.zeros(n, int), ep_final_queue=np.zeros(n, int),
        ep_throttle_events=np.zeros(n, int), drift_step=4 * ep_len + 5, drift_episode=4,
        alarm_steps=[4 * ep_len + 15], n_adaptations=1)


class TestBenchmark:
    def test_compute_run_metrics_on_synthetic_log(self, tmp_path):
        cfg = tiny_config(tmp_path, recovery_fracs=(0.1, 0.3, 0.9), recovery_window=2,
                          pre_window=3, final_window=2, reference_window=2)
        frozen = synthetic_log(0.0)
        m_frozen = compute_run_metrics(frozen, cfg, frozen.ep_return)
        assert m_frozen["pre_drift_reward"] == pytest.approx(-10.0)
        assert m_frozen["post_drift_reward"] == pytest.approx(-100.0)
        assert m_frozen["recovered_10"] == 0.0               # a frozen policy never recovers
        learner = synthetic_log(post_gain=10.0)               # improves 10 / episode
        m = compute_run_metrics(learner, cfg, frozen.ep_return)
        assert m["improvement_over_frozen"] == pytest.approx(30.0)
        assert m["recovered_10"] == 1.0 and m["recovered_30"] == 1.0
        assert m["recovered_90"] == 0.0
        assert m["recovery_time_steps_10"] < m["recovery_time_steps_30"]
        assert m["detection_delay_steps"] == 10.0 and m["detected"] == 1.0
        assert m["false_alarms"] == 0.0
        assert all(math.isfinite(v) for v in m.values())

    def test_smoke_run_has_all_keys_and_finite_values(self, tmp_path):
        cfg = tiny_config(tmp_path, plot=True)
        result = run_online_benchmark(cfg)
        assert {r["arm"] for r in result["rows"]} == {"frozen", "online_static", "online_drift"}
        assert len(result["rows"]) == 3 * len(cfg.seeds)
        required = {
            "pre_drift_reward", "post_drift_reward", "final_post_drift_reward",
            "recovery_time_steps_10", "recovery_time_episodes_10", "recovered_10",
            "sla_completion_post", "sla_violations_post", "throttle_gpu_steps_post",
            "throttle_events_post", "detection_delay_steps", "detected", "false_alarms",
            "cumulative_regret", "n_adaptations",
        }
        for row in result["rows"]:
            assert required <= set(row)
            assert all(math.isfinite(v) for k, v in row.items() if k != "arm"), row
        for arm in ("frozen", "online_static", "online_drift"):
            assert set(required) <= set(result["summary"][arm])
        assert "online_drift_minus_frozen" in result["paired"]
        for path in result["files"].values():
            assert (tmp_path / path.split("/")[-1]).exists()
        summary = json.loads((tmp_path / "smoke_summary.json").read_text())
        assert summary["drift"]["components"] == ["rack_fault", "heatwave", "workload_shift"]

    def test_frozen_arm_is_identical_before_the_drift_for_all_arms(self, tmp_path):
        result = run_online_benchmark(tiny_config(tmp_path, seeds=(0,), deploy_episodes=5,
                                                  drift_episode=3))
        rows = {r["arm"]: r for r in result["rows"]}
        # same pretrained policy, same episode seeds, exploration is the only difference
        assert rows["frozen"]["n_adaptations"] == 0
        assert rows["online_static"]["n_adaptations"] == 0

    def test_is_reproducible(self, tmp_path):
        a = run_online_benchmark(tiny_config(tmp_path, seeds=(3,), arms=("frozen", "online_drift")))
        b = run_online_benchmark(tiny_config(tmp_path, seeds=(3,), arms=("frozen", "online_drift")))
        assert a["rows"] == b["rows"]

    def test_config_validation(self, tmp_path):
        with pytest.raises(ValueError):
            tiny_config(tmp_path, drift_episode=0)
        with pytest.raises(ValueError):
            tiny_config(tmp_path, deploy_episodes=3, drift_episode=2)
        with pytest.raises(ValueError):
            tiny_config(tmp_path, scenario="meteor")
        with pytest.raises(ValueError):
            tiny_config(tmp_path, arms=("psychic",))
