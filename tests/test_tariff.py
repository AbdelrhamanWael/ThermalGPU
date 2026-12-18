import hashlib

import numpy as np
import pytest

from src.baselines import CoolestFirstPolicy, RandomPolicy
from src.config import ConfigError, build_env_config, load_yaml, make_env
from src.env import EnvConfig, TariffConfig, ThermalGPUEnv

# Reward hashes of one full default episode (seed 0), recorded on main
# 55e8774, before the tariff existed. The default tariff must not move them.
GOLDEN = {
    "CoolestFirstPolicy": (
        "914d920fcc73f8a6037783e13fb7399e2fd27a655af4f76fba05ebebe14aa6ba",
        -150.2910341397958,
    ),
    "RandomPolicy": (
        "407a30cfb09ca0665221b2d5f83193e1d52ae872361a8509de91450e5effcd94",
        -220.87696690688819,
    ),
}


@pytest.mark.parametrize("policy", [CoolestFirstPolicy(), RandomPolicy(0)],
                         ids=lambda p: type(p).__name__)
def test_default_tariff_matches_main_exactly(policy):
    env = ThermalGPUEnv(EnvConfig())
    policy.reset(0)
    env.reset(seed=0)
    h, total = hashlib.sha256(), 0.0
    while True:
        _, r, term, trunc, info = env.step(policy(env))
        h.update(repr((r, info["reward_terms"]["energy"])).encode())
        total += r
        assert info["tariff_multiplier"] == info["next_tariff_multiplier"] == 1.0
        assert info["tariff_is_peak"] is False
        if term or trunc:
            break
    assert (h.hexdigest(), total) == GOLDEN[type(policy).__name__]


def test_default_tariff_is_off():
    t = TariffConfig()
    assert (t.peak_multiplier, t.peak_steps, t.cycle_steps) == (1.0, 40, 80)
    assert not t.enabled
    assert not any(t.is_peak(s) for s in range(200))
    assert EnvConfig().tariff == t


def test_schedule():
    t = TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80)
    assert [t.is_peak(s) for s in (0, 39, 40, 79, 80, 119, 120)] == \
        [True, True, False, False, True, True, False]
    assert t.multiplier(10) == 2.2 and t.multiplier(50) == 1.0


def _rollout(tariff, steps=200, seed=4):
    env = ThermalGPUEnv(EnvConfig(max_steps=steps, tariff=tariff))
    policy = RandomPolicy(seed)
    env.reset(seed=seed)
    rows = []
    for _ in range(steps):
        t = env.t
        obs, r, _, _, info = env.step(policy(env))
        rows.append((t, obs, r, info))
    return env, rows


def test_peak_multiplies_only_the_energy_term():
    tariff = TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80)
    _, base = _rollout(TariffConfig())
    _, peak = _rollout(tariff)
    n_peak = 0
    for (t, o0, r0, i0), (_, o1, r1, i1) in zip(base, peak):
        np.testing.assert_array_equal(o0, o1)              # physics untouched
        e0, e1 = i0["reward_terms"]["energy"], i1["reward_terms"]["energy"]
        if tariff.is_peak(t):
            n_peak += 1
            assert e1 == pytest.approx(2.2 * e0, rel=1e-12)
            assert e1 < e0 < 0
        else:
            assert e1 == e0
        for k in ("throttle", "violation", "wait", "drop", "invalid", "complete"):
            assert i1["reward_terms"][k] == i0["reward_terms"][k]
        assert r1 - r0 == pytest.approx(e1 - e0, abs=1e-12)
        assert i1["total_energy_kwh"] == i0["total_energy_kwh"]   # kWh, not cost
    assert n_peak == 120                                    # 0-39, 80-119, 160-199


def test_info_reports_the_billed_rate_and_the_next_rate():
    tariff = TariffConfig(peak_multiplier=2.2, peak_steps=3, cycle_steps=5)
    env = ThermalGPUEnv(EnvConfig(max_steps=20, tariff=tariff))
    _, info = env.reset(seed=0)
    # nothing billed yet; the first action (t = 0) pays peak
    assert (info["tariff_multiplier"], info["tariff_is_peak"]) == (1.0, False)
    assert info["next_tariff_multiplier"] == 2.2
    policy = CoolestFirstPolicy()
    for _ in range(12):
        t = env.t
        next_rate = info["next_tariff_multiplier"]
        _, _, _, _, info = env.step(policy(env))
        rate = 2.2 if t % 5 < 3 else 1.0
        # the step is billed at the rate announced before it, and info agrees
        assert info["tariff_multiplier"] == next_rate == rate
        assert info["tariff_is_peak"] is (rate > 1.0)
        assert info["next_tariff_multiplier"] == (2.2 if env.t % 5 < 3 else 1.0)
        snap = env.get_state_snapshot()
        for k in ("tariff_multiplier", "tariff_is_peak", "next_tariff_multiplier"):
            assert snap[k] == info[k]


def test_reward_uses_the_reported_rate():
    tariff = TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80)
    _, base = _rollout(TariffConfig())
    _, peak = _rollout(tariff)
    for (_, _, _, i0), (_, _, _, i1) in zip(base, peak):
        assert i1["reward_terms"]["energy"] == pytest.approx(
            i0["reward_terms"]["energy"] * i1["tariff_multiplier"], rel=1e-12)


def test_tariff_from_dict():
    cfg = EnvConfig(tariff={"peak_multiplier": 2.2})
    assert cfg.tariff == TariffConfig(peak_multiplier=2.2)


@pytest.mark.parametrize("bad", [
    {"peak_multiplier": 0.9}, {"peak_multiplier": float("nan")},
    {"cycle_steps": 0}, {"peak_steps": -1}, {"peak_steps": 81},
])
def test_tariff_validation(bad):
    with pytest.raises(ValueError):
        TariffConfig(**bad)
    with pytest.raises(ValueError):
        EnvConfig(tariff=bad)


def test_config_files_keep_tariff_off():
    for path in ("configs/default.yaml", "configs/trace.yaml", "configs/adaptive.yaml"):
        raw = load_yaml(path)
        assert "tariff" not in raw, path


def test_tariff_config_section():
    raw = load_yaml("configs/default.yaml")
    raw["tariff"] = {"peak_multiplier": 2.2, "peak_steps": 10, "cycle_steps": 30}
    assert build_env_config(raw).tariff == TariffConfig(2.2, 10, 30)
    env, _ = make_env(raw)
    _, info = env.reset(seed=0)
    assert info["next_tariff_multiplier"] == 2.2
    raw["tariff"] = {"peak_multiplier": 2.2, "peak": 3}
    with pytest.raises(ConfigError, match="peak"):
        build_env_config(raw)
    raw["tariff"] = {"peak_multiplier": 0.5}
    with pytest.raises(ConfigError):
        build_env_config(raw)
