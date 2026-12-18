import itertools
import math
from pathlib import Path

import numpy as np
import pytest

from src.config import make_env
from src.env import EnvConfig, ThermalGPUEnv
from src.env.state_discretizer import CompactStateDiscretizer

ROOT = Path(__file__).resolve().parents[1]


def f4_encode(state, n_racks):
    from src.hrl.semi_mdp_wrapper import SemiMDPWrapper   # only the test depends on hrl
    return SemiMDPWrapper.encode_discrete_state(tuple(state), n_racks)


def test_sizes():
    c = CompactStateDiscretizer()
    assert CompactStateDiscretizer.SIZES == c.sizes == (4, 4, 4, 4, 3)
    assert CompactStateDiscretizer.N_STATES == c.n_states == 768
    assert math.prod(c.sizes) == c.n_states


def test_f4_table_size_is_four_times_the_reachable_states():
    from src.hrl.low_level_executor import LowLevelExecutor
    C = CompactStateDiscretizer
    assert C.F4_TABLE_SIZE == 4 * C.N_STATES == LowLevelExecutor.NUM_STATES


def test_every_reachable_4_rack_state_is_below_768():
    """Exhaustive: hot/load/zone depend only on the rack bins, queue only on the
    queue bin, cooling only on the cooling bins, so enumerate each part fully
    (every temp x load combination, every queue bin, every global and per-rack
    cooling tuple) and take the largest index over all combinations."""
    c = CompactStateDiscretizer(n_racks=4)
    rack_parts, queues, coolings = set(), set(), set()
    for racks in itertools.product(range(4), repeat=8):
        hot, load, _, _, zone = c.components((*racks, 0, 0))
        rack_parts.add((hot, load, zone))
    for q in range(4):
        queues.add(c.components((0,) * 8 + (q, 0))[2])
    for cool in [(i,) for i in range(4)] + list(itertools.product(range(4), repeat=4)):
        coolings.add(c.components((0,) * 8 + (0, *cool))[3])
    top = max((((h * 4 + l) * 4 + q) * 4 + k) * 3 + z
              for h, l, z in rack_parts for q in queues for k in coolings)
    assert top == 767 == c.n_states - 1
    # spot-check the factorization against real tuples, F4 included
    rng = np.random.default_rng(5)
    for _ in range(2000):
        st = tuple(int(x) for x in rng.integers(0, 4, int(rng.choice([10, 13]))))
        assert c.encode(st) == f4_encode(st, 4) <= 767


def _state_for(hot, load, queue, cooling, zone):
    """A 2-rack discrete_state tuple whose components are exactly these."""
    temps = {0: [hot, 0], 1: [0, hot], 2: [hot, hot]}[zone]   # first half / second / tie
    racks = [v for t in temps for v in (t, load)]
    return (*racks, queue, cooling)


def test_decode_encode_round_trip_for_every_index():
    c = CompactStateDiscretizer(n_racks=2)
    unreachable = []
    for idx in range(c.n_states):
        comps = c.decode(idx)
        hot, _, _, _, zone = comps
        if hot == 0 and zone != 2:            # a cold room is always zone 2
            unreachable.append(idx)
            continue
        state = _state_for(*comps)
        assert c.encode(state) == idx
        assert c.decode(c.encode(state)) == comps
        assert c.encode(state) == f4_encode(state, 2)
    assert len(unreachable) == 4 * 4 * 4 * 2  # hot 0 x zone 0/1: never produced


def test_decode_is_exact_inverse_of_the_index_formula():
    c = CompactStateDiscretizer()
    for comps in itertools.product(*(range(n) for n in c.sizes)):
        hot, load, queue, cooling, zone = comps
        idx = (((hot * 4 + load) * 4 + queue) * 4 + cooling) * 3 + zone
        assert c.decode(idx) == comps


@pytest.mark.parametrize("n_racks", [2, 4, 8])
@pytest.mark.parametrize("per_rack_cooling", [False, True])
def test_matches_f4_on_random_tuples(n_racks, per_rack_cooling):
    rng = np.random.default_rng(n_racks)
    c = CompactStateDiscretizer(n_racks=n_racks)
    n_cool = n_racks if per_rack_cooling else 1
    for _ in range(3000):
        state = tuple(int(x) for x in rng.integers(0, 4, 2 * n_racks + 1 + n_cool))
        idx = f4_encode(state, n_racks)
        assert c.encode(state) == idx
        assert c.components(state) == c.decode(idx)


@pytest.mark.parametrize("n_racks", [2, 4, 8])
def test_matches_f4_on_real_env_states(n_racks):
    env = ThermalGPUEnv(EnvConfig(n_racks=n_racks, max_steps=100))
    c = CompactStateDiscretizer.from_env(env)
    assert c.n_racks == n_racks
    rng = np.random.default_rng(0)
    env.reset(seed=0)
    for _ in range(100):
        env.step(rng.integers(env.action_space.nvec))
        assert c.encode() == f4_encode(env.discrete_state(), n_racks)


def test_matches_f4_live_on_adaptive_yaml():
    env, raw = make_env(ROOT / "configs" / "adaptive.yaml")
    c = CompactStateDiscretizer.from_env(env)
    rng = np.random.default_rng(0)
    env.reset(seed=raw["seed"])
    for _ in range(20):
        env.step(rng.integers(env.action_space.nvec))
        state = env.discrete_state()
        assert c.encode() == f4_encode(state, env.cfg.n_racks) == c.encode(state)
        assert c.components() == c.decode(c.encode())


def _state(temps, loads=None, queue=0, cooling=(0,)):
    loads = loads or [0] * len(temps)
    return (*[v for p in zip(temps, loads) for v in p], queue, *cooling)


@pytest.mark.parametrize("temps, zone", [
    ([2, 2, 1, 0], 2),      # tie for the hottest bin
    ([0, 0, 0, 0], 2),      # hot == 0
    ([3, 1, 1, 1], 0),      # hottest in the first half
    ([1, 1, 3, 1], 1),      # hottest in the second half
    ([1, 3, 1, 1], 0),      # rack 1 < 4 // 2
])
def test_zone(temps, zone):
    c = CompactStateDiscretizer(n_racks=4)
    s = _state(temps)
    assert c.components(s)[4] == zone
    assert c.encode(s) == f4_encode(s, 4)


@pytest.mark.parametrize("temp, zone", [(0, 2), (1, 0), (3, 0)])
def test_zone_single_rack(temp, zone):
    c = CompactStateDiscretizer(n_racks=1)
    s = _state([temp])
    assert c.components(s)[4] == zone          # midpoint is max(1, 1 // 2) = 1
    assert c.encode(s) == f4_encode(s, 1)


def test_clamping_never_index_errors():
    c = CompactStateDiscretizer(n_racks=4)
    s = _state([5, 1, 0, 0], loads=[7, 7, 7, 7], queue=9, cooling=(6,))
    hot, load, queue, cooling, zone = c.components(s)
    assert (hot, load, queue, cooling) == (3, 3, 3, 3)
    assert zone == 0                            # raw hottest (5) is unique, rack 0
    assert 0 <= c.encode(s) < c.n_states
    assert c.encode(s) == f4_encode(s, 4)


def test_rounding_is_half_to_even_like_f4():
    c = CompactStateDiscretizer(n_racks=4)
    s = _state([1, 0, 0, 0], loads=[1, 2, 3, 4], cooling=(0, 1, 0, 1))  # means 2.5, 0.5
    assert c.components(s)[1] == 2 and c.components(s)[3] == 0
    assert c.encode(s) == f4_encode(s, 4)


@pytest.mark.parametrize("length", [0, 8, 9 + 2, 9 + 3, 9 + 5])
def test_wrong_length_raises(length):
    c = CompactStateDiscretizer(n_racks=4)     # valid lengths: 10 (global) and 13 (per rack)
    with pytest.raises(ValueError):
        c.encode(tuple([0] * length))


@pytest.mark.parametrize("index", [-1, 768, 3072])
def test_decode_out_of_range_raises(index):
    with pytest.raises(ValueError):
        CompactStateDiscretizer().decode(index)


def test_needs_env_or_state():
    with pytest.raises(ValueError):
        CompactStateDiscretizer().encode()


def test_reading_does_not_change_the_env():
    env = ThermalGPUEnv(EnvConfig(max_steps=50))
    c = CompactStateDiscretizer.from_env(env)
    rng = np.random.default_rng(1)
    env.reset(seed=1)
    before = env.n_discrete_states
    for _ in range(50):
        state = env.discrete_state()
        c.encode()
        assert env.discrete_state() == state
        env.step(rng.integers(env.action_space.nvec))
    assert env.n_discrete_states == before == 1_048_576
