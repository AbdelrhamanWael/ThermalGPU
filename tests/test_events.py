"""Task 1.6: adaptive environment."""

import numpy as np
import pytest

from src.baselines import CoolestFirstPolicy, run_episode
from src.env import AdaptiveConfig, EnvConfig, Event, SyntheticWorkload, ThermalGPUEnv


def make_env(adaptive=None, **kw):
    kw.setdefault("n_racks", 2)
    kw.setdefault("gpus_per_rack", 4)
    kw.setdefault("max_steps", 200)
    kw.setdefault("workload", SyntheticWorkload(arrival_rate=0.3, mean_duration=20))
    return ThermalGPUEnv(EnvConfig(adaptive=adaptive, **kw))


def rollout(env, steps, seed=0, cooling=1):
    env.reset(seed=seed)
    pol = CoolestFirstPolicy(cooling=cooling)
    infos = []
    for _ in range(steps):
        *_, info = env.step(pol(env))
        infos.append(info)
    return infos


def test_events_off_identical_to_static():
    static = rollout(make_env(None), 150)
    empty = rollout(make_env(AdaptiveConfig()), 150)
    for a, b in zip(static, empty):
        assert a["stats"] == b["stats"]
        assert a["reward_terms"] == b["reward_terms"]


def test_cooling_failure_raises_temperature():
    fail = AdaptiveConfig(events=(Event("cooling_failure", start=20, duration=100, magnitude=0.9),))
    base = rollout(make_env(None), 120)
    hot = rollout(make_env(fail), 120)
    assert np.mean([i["stats"].mean_temp for i in hot[30:]]) > \
        np.mean([i["stats"].mean_temp for i in base[30:]]) + 3
    assert hot[50]["conditions"]["cooling_efficiency"] == pytest.approx([0.1, 0.1])
    assert hot[10]["conditions"]["cooling_efficiency"] == [1.0, 1.0]


def test_cooling_failure_targets_one_rack():
    ev = AdaptiveConfig(events=(Event("cooling_failure", 0, None, 0.5, target=1),))
    info = rollout(make_env(ev), 2)[-1]
    assert info["conditions"]["cooling_efficiency"] == [1.0, 0.5]


def test_load_spike_raises_queue():
    spike = AdaptiveConfig(events=(Event("load_spike", start=10, duration=50, magnitude=3.0),))
    base = rollout(make_env(None), 60)
    busy = rollout(make_env(spike), 60)
    assert busy[-1]["queue_len"] > base[-1]["queue_len"] + 20
    assert busy[30]["conditions"]["load_spike_rate"] == 3.0


def test_ambient_shift_and_day_night_cycle():
    cfg = AdaptiveConfig(events=(Event("ambient_shift", 5, 10, 7.0),),
                         day_night_amplitude=4.0, day_night_period=100)
    env = make_env(cfg)
    env.reset(seed=0)
    amb = [env.conditions["ambient_temp"]]
    for _ in range(100):
        env.step([env.defer_action, 3])
        amb.append(env.conditions["ambient_temp"])
    assert amb[0] == pytest.approx(25.0 - 4.0)          # night minimum at t=0
    assert amb[50] == pytest.approx(25.0 + 4.0)         # day maximum at half period
    assert amb[7] - (25.0 - 4.0 * np.cos(2 * np.pi * 7 / 100)) == pytest.approx(7.0)
    assert amb[20] == pytest.approx(25.0 - 4.0 * np.cos(2 * np.pi * 20 / 100))


def test_gpu_offline_preempts_without_drop_penalty():
    env = make_env(AdaptiveConfig(events=(Event("gpu_offline", start=3, duration=5, target=0),)),
                   workload=SyntheticWorkload(arrival_rate=0.0))
    env.reset(seed=0)
    from src.env import Job
    env.queue.append(Job(99, 0, 50))
    env.step([0, 3])                       # coolest free GPU in rack 0 = GPU 0
    assert env.dc.gpu(0).job_id == 99
    infos = [env.step([env.defer_action, 3])[4] for _ in range(3)]
    assert env.dc.gpu(0).maintenance and not env.dc.gpu(0).available
    assert infos[-1]["jobs_preempted"] == 1 and infos[-1]["jobs_dropped"] == 0
    assert all(i["reward_terms"]["drop"] == 0 for i in infos)
    assert env.queue[0].job_id == 99 and env.queue[0].restarts == 1
    for _ in range(5):
        env.step([env.defer_action, 3])
    assert not env.dc.gpu(0).maintenance and env.dc.gpu(0).available


def test_events_fire_at_configured_steps():
    ev = Event("ambient_shift", start=10, duration=5, magnitude=5.0)
    env = make_env(AdaptiveConfig(events=(ev,)))
    env.reset(seed=0)
    active = []
    for _ in range(20):
        env.step([env.defer_action, 3])
        active.append(bool(env.conditions["active_events"]))
    assert [i + 1 for i, a in enumerate(active) if a] == list(range(10, 15))


def test_random_events_scale_with_difficulty_and_are_seeded():
    def n_events(d, seed=0):
        env = make_env(AdaptiveConfig.curriculum(d), max_steps=1440)
        env.reset(seed=seed)
        if env.scheduler is None:          # difficulty 0 -> adaptive layer switched off
            return 0, []
        return len(env.scheduler.events), [e.as_dict() for e in env.scheduler.events]

    assert n_events(0.1)[0] < n_events(1.0)[0]
    assert n_events(1.0, seed=4) == n_events(1.0, seed=4)
    assert n_events(0.0)[0] == 0


def test_harder_curriculum_is_harder_for_baseline():
    def ret(d):
        env = make_env(AdaptiveConfig.curriculum(d), max_steps=600)
        return np.mean([run_episode(env, CoolestFirstPolicy(), s)["return"] for s in range(3)])

    assert ret(1.0) < ret(0.0)


def test_invalid_events_rejected():
    with pytest.raises(ValueError):
        Event("meteor", 0)
    with pytest.raises(ValueError):
        Event("cooling_failure", 0, magnitude=1.5)
    with pytest.raises(ValueError):
        Event("ambient_shift", -1)
    with pytest.raises(ValueError):
        make_env(AdaptiveConfig(events=(Event("cooling_failure", 0, target=9, magnitude=0.5),)))
    with pytest.raises(ValueError):
        AdaptiveConfig(difficulty=2)


def test_set_ambient_hook_with_events_adds_cycle_on_top():
    env = make_env(AdaptiveConfig(day_night_amplitude=2.0, day_night_period=100))
    env.reset(seed=0)
    env.set_ambient(30.0)
    assert env.conditions["ambient_temp"] == pytest.approx(28.0)
    env.reset(seed=0)
    assert env.conditions["ambient_temp"] == pytest.approx(23.0)
