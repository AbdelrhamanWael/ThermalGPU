import math

import pytest

from src.env import DataCenter, GPU, ThermalParams


def full_load(dc: DataCenter) -> None:
    for i, g in enumerate(dc.gpus):
        g.assign_job(i, 1.0)


# --- Task 1.1 required tests ------------------------------------------------

def test_idle_gpu_cools_toward_ambient_never_below():
    dc = DataCenter(n_racks=1, gpus_per_rack=2)
    for g in dc.gpus:
        g.temp = 70.0
    prev = 70.0
    for _ in range(200):
        dc.step(cooling_levels=1.0)
        t = dc.gpus[0].temp
        assert t <= prev + 1e-9
        assert t >= dc.params.ambient_temp
        prev = t
    # idle power keeps it slightly above ambient, but close
    assert prev < dc.params.ambient_temp + 10


def test_full_load_no_cooling_exceeds_throttle():
    dc = DataCenter(n_racks=1, gpus_per_rack=4)
    full_load(dc)
    for n in range(1, 21):
        dc.step(cooling_levels=0.0)
        if max(dc.temperatures()) >= dc.params.t_throttle:
            break
    assert max(dc.temperatures()) >= dc.params.t_throttle, "should throttle within 20 steps"
    assert dc.total_throttle_events > 0


def test_temperatures_stay_physical_under_random_actions():
    import random

    rng = random.Random(0)
    dc = DataCenter(n_racks=3, gpus_per_rack=4)
    for _ in range(2000):
        for g in dc.gpus:
            if rng.random() < 0.1:
                g.release_job()
            elif g.available and rng.random() < 0.3:
                g.assign_job(rng.randint(0, 10_000), rng.random())
        stats = dc.step([rng.random() for _ in dc.racks])
        for t in dc.temperatures():
            assert not math.isnan(t) and math.isfinite(t)
            assert t >= dc.params.ambient_temp - 1e-9
        assert not math.isnan(stats.mean_temp)


def test_energy_zero_at_reset_and_monotonic():
    dc = DataCenter(n_racks=2, gpus_per_rack=2)
    assert dc.total_energy == 0.0 and dc.it_energy == 0.0 and dc.cooling_energy == 0.0
    full_load(dc)
    prev = 0.0
    for _ in range(50):
        dc.step(0.7)
        assert dc.total_energy > prev
        prev = dc.total_energy
    dc.reset()
    assert dc.total_energy == 0.0 and dc.steps == 0 and dc.time == 0.0
    assert all(t == dc.params.ambient_temp for t in dc.temperatures())


# --- physics / limits ---------------------------------------------------------

def test_more_cooling_means_cooler_but_more_cooling_power():
    temps, cool_e = {}, {}
    for lvl in (0.3, 1.0):
        dc = DataCenter(n_racks=1, gpus_per_rack=4)
        full_load(dc)
        for _ in range(100):
            dc.step(lvl)
        temps[lvl], cool_e[lvl] = max(dc.temperatures()), dc.cooling_energy
    assert temps[1.0] < temps[0.3]
    assert cool_e[1.0] > cool_e[0.3]


def test_steady_state_matches_analytic_equilibrium():
    p = ThermalParams(recirculation=0.0)
    dc = DataCenter(n_racks=1, gpus_per_rack=1, params=p)
    dc.gpus[0].assign_job(1, 1.0)
    for _ in range(200):
        dc.step(1.0)
    expected = p.ambient_temp + p.max_power / (p.k_passive + p.k_cooling)
    assert dc.gpus[0].temp == pytest.approx(expected, abs=1e-6)


def test_throttle_reduces_power_and_releases_with_hysteresis():
    p = ThermalParams(dt=1.0)  # small dt so one step moves temp only slightly
    g = GPU(0, p)
    g.assign_job(1, 1.0)
    full_power = g.power
    g.temp = p.t_throttle + 1
    ev = g.step(p.ambient_temp, cooling_level=0.0)
    assert g.throttled and ev["throttle_start"]
    assert g.power < full_power

    # Cool into the hysteresis band (below t_throttle, above release point):
    # must stay throttled.
    g.temp = p.t_throttle - p.hysteresis / 2
    g.step(p.ambient_temp, cooling_level=1.0)
    assert p.t_throttle - p.hysteresis < g.temp < p.t_throttle
    assert g.throttled

    # Keep cooling until well below the release point: throttle lifts.
    for _ in range(2000):
        g.step(p.ambient_temp, cooling_level=1.0)
    assert g.temp < p.t_throttle - p.hysteresis
    assert not g.throttled
    assert g.power == full_power


def test_hard_limit_trips_gpu_drops_job_and_recovers():
    p = ThermalParams()
    dc = DataCenter(n_racks=1, gpus_per_rack=1, params=p)
    g = dc.gpus[0]
    g.assign_job(42, 1.0)
    g.temp = p.t_max + 0.5
    stats = dc.step(0.0)
    assert stats.violations == 1 and dc.total_violations == 1
    assert g.offline and g.job_id is None and g.power == 0.0
    with pytest.raises(RuntimeError):
        g.assign_job(43)
    for _ in range(200):
        dc.step(1.0)
    assert not g.offline and g.available


def test_large_dt_is_stable():
    p = ThermalParams(dt=3600.0)  # one hour per step
    dc = DataCenter(n_racks=1, gpus_per_rack=2, params=p)
    full_load(dc)
    for _ in range(10):
        dc.step(1.0)
        assert all(p.ambient_temp <= t < 200 for t in dc.temperatures())


def test_recirculation_heats_inlet():
    dc = DataCenter(n_racks=1, gpus_per_rack=4, params=ThermalParams(recirculation=0.2))
    full_load(dc)
    for _ in range(20):
        dc.step(1.0)
    assert dc.racks[0].inlet_temp > dc.params.ambient_temp


def test_pue():
    dc = DataCenter(n_racks=1, gpus_per_rack=2)
    assert dc.pue == 1.0
    full_load(dc)
    dc.step(0.5)
    assert dc.pue > 1.0
    dc.reset()
    dc.step(0.0)  # idle GPUs still draw power, no cooling
    assert dc.pue == pytest.approx(1.0)


# --- API / validation ------------------------------------------------------------

def test_gpu_ids_and_lookup():
    dc = DataCenter(n_racks=3, gpus_per_rack=4)
    assert [g.gpu_id for g in dc.gpus] == list(range(12))
    assert dc.gpu(7) is dc.racks[1].gpus[3]


def test_busy_gpu_rejects_second_job_and_release_returns_id():
    g = GPU(0, ThermalParams())
    g.assign_job(5, 0.8)
    assert not g.available
    with pytest.raises(RuntimeError):
        g.assign_job(6)
    assert g.release_job() == 5
    assert g.available and g.utilization == 0.0


def test_inputs_are_clipped_and_validated():
    dc = DataCenter(n_racks=2, gpus_per_rack=1)
    dc.set_cooling([2.0, -1.0])
    assert [r.cooling_level for r in dc.racks] == [1.0, 0.0]
    with pytest.raises(ValueError):
        dc.set_cooling([0.5])
    with pytest.raises(ValueError):
        dc.gpus[0].set_utilization(float("nan"))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dt": 0},
        {"heat_capacity": -1},
        {"idle_power": 500, "max_power": 400},
        {"t_throttle": 100, "t_max": 95},
        {"throttle_factor": 0},
        {"recirculation": 1.0},
        {"hysteresis": 60},
    ],
)
def test_invalid_params_raise(kwargs):
    with pytest.raises(ValueError):
        ThermalParams(**kwargs)


def test_deterministic():
    def run():
        dc = DataCenter(n_racks=2, gpus_per_rack=3)
        full_load(dc)
        return [dc.step(0.4).max_temp for _ in range(30)], dc.total_energy

    assert run() == run()


def test_step_stats_count_throttled_and_offline():
    dc = DataCenter(n_racks=1, gpus_per_rack=4)
    full_load(dc)
    stats = [dc.step(0.0) for _ in range(30)]
    assert any(s.throttled_gpus > 0 for s in stats)
    assert any(s.offline_gpus == 4 for s in stats)       # all trip at some point
    assert stats[-1].offline_gpus == 0                   # ...then recover
    assert all(g.job_id is None for g in dc.gpus)        # but their jobs were dropped
