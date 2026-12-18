import hashlib
from pathlib import Path

import numpy as np
import pytest

from src.config import build_env_config, load_yaml, make_env

ROOT = Path(__file__).resolve().parents[1]
FAULT = ROOT / "configs" / "adaptive_cooling_fault.yaml"
ADAPTIVE = ROOT / "configs" / "adaptive.yaml"


def test_config_has_one_scripted_cooling_failure_at_055():
    events = build_env_config(load_yaml(FAULT)).adaptive.events
    failures = [e for e in events if e.type == "cooling_failure"]
    assert len(failures) == 1
    e = failures[0]
    assert (e.magnitude, e.start, e.duration, e.target) == (0.55, 300, 120, 2)


def test_config_mirrors_adaptive_apart_from_the_fault():
    fault, base = load_yaml(FAULT), load_yaml(ADAPTIVE)
    fault_events = fault["adaptive"].pop("events")
    base_events = base["adaptive"].pop("events")
    assert fault == base
    assert fault_events[1:] == base_events[1:]
    assert {**fault_events[0], "magnitude": 0.8} == base_events[0]


def test_runs_450_steps_and_the_fault_hits_rack_2():
    env, raw = make_env(FAULT)
    env.reset(seed=raw["seed"])
    # Random events are on (as in adaptive.yaml); with this seed none of them
    # is a cooling failure before step 450, so only the scripted one applies.
    early = [e for e in env.scheduler.events
             if e.type == "cooling_failure" and e.start < 450 and e.start != 300]
    assert early == []

    rng = np.random.default_rng(0)
    in_fault = 0
    for _ in range(450):
        _, _, term, trunc, info = env.step(rng.integers(env.action_space.nvec))
        assert not term and not trunc
        t = env.t                                  # conditions are applied for step t
        eff = [r.cooling_efficiency for r in env.dc.racks]
        assert eff == info["conditions"]["cooling_efficiency"]
        if 300 <= t < 420:                          # event active (start 300, 120 steps)
            in_fault += 1
            assert eff[2] < 1.0
            assert eff[2] == pytest.approx(0.45)   # magnitude 0.55 lost -> 45% cooling left
            assert eff[0] == eff[1] == eff[3] == 1.0
        else:
            assert eff == [1.0] * 4, t
    assert in_fault == 120


# 20-step rollout on configs/adaptive.yaml (seed from the file, actions from
# default_rng(0)), recorded on main a9305b1 before this config was added.
ADAPTIVE_GOLDEN = "ae55b8fe7ea4b0da6167d99c3f36dd100f31b6dc4e371a1c46fde8097a4dec21"


def test_adaptive_yaml_rollout_unchanged():
    env, raw = make_env(ADAPTIVE)
    obs, _ = env.reset(seed=raw["seed"])
    rng = np.random.default_rng(0)
    h = hashlib.sha256(obs.tobytes())
    for _ in range(20):
        obs, r, te, tr, info = env.step(rng.integers(env.action_space.nvec))
        h.update(obs.tobytes() + repr((r, te, tr, info["conditions"]["cooling_efficiency"])).encode())
    assert h.hexdigest() == ADAPTIVE_GOLDEN
