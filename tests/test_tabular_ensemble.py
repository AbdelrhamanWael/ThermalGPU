"""Feature 2: baselines, tabular agents, ensembles and the benchmark engine."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.agents.tabular.base import StateSpec
from src.agents import (
    CoolestRack,
    GreedyBestFit,
    MajorityVotingEnsemble,
    QAverageEnsemble,
    QLearningAgent,
    SarsaAgent,
    ExpectedSarsaAgent,
    epsilon_greedy_probs,
    flat_action_mask,
    masked_argmax,
    target_mask,
)
from src.env import EnvConfig, Job, SyntheticWorkload, ThermalGPUEnv
from src.eval import benchmark_runner, metrics_plotter
from src.interfaces.agent_contract import BaseAgent


def small_env(**kw):
    kw.setdefault("n_racks", 2)
    kw.setdefault("gpus_per_rack", 2)
    kw.setdefault("max_steps", 40)
    kw.setdefault("workload", SyntheticWorkload(arrival_rate=0.8, mean_duration=6))
    return ThermalGPUEnv(EnvConfig(**kw))


def toy_agent(cls=QLearningAgent, **kw):
    """2-state, 2-action agent driven with hand-made info dicts."""
    kw.setdefault("alpha", 0.5)
    kw.setdefault("gamma", 0.9)
    kw.setdefault("epsilon", 0.0)
    kw.setdefault("epsilon_min", 0.0)
    kw.setdefault("auto_decay", False)
    return cls(n_states=4, n_actions=2, action_nvec=(2,), state_sizes=(4,), **kw)


def info_of(state):
    return {"discrete_state": (state,)}


# --------------------------------------------------------------------- masking
def test_target_mask_marks_full_racks_invalid():
    env = small_env()
    env.reset(seed=0)
    env.queue.clear()
    env.queue.append(Job(0, 0, 5, 1.0))                    # one job waiting to be placed
    for gpu in env.dc.racks[1].gpus:                       # fill rack 1 completely
        gpu.assign_job(job_id=10_000 + gpu.gpu_id)
    mask = target_mask(env)
    assert mask[0] and not mask[1]
    assert mask[env.defer_action]                          # deferring is always legal


def test_target_mask_all_valid_with_empty_queue():
    env = small_env()
    env.reset(seed=0)
    env.queue.clear()
    assert target_mask(env).all()


def test_flat_action_mask_matches_target_mask():
    env = small_env()
    env.reset(seed=0)
    for gpu in env.dc.racks[0].gpus:
        gpu.assign_job(job_id=20_000 + gpu.gpu_id)
    flat = flat_action_mask(env)
    n_cooling = len(env.cfg.cooling_levels)
    assert flat.shape == (env.n_flat_actions,)
    assert flat.sum() == n_cooling * 2                    # rack 1 + defer, every cooling level


def test_masked_argmax_ignores_invalid_and_breaks_ties_low():
    q = [5.0, 9.0, 9.0, -1.0]
    mask = [False, True, True, True]
    assert masked_argmax(q, mask) == 1                    # lowest index among ties
    with pytest.raises(ValueError):
        masked_argmax(q, [False, False, False, False])


def test_epsilon_greedy_probs_are_a_distribution():
    probs = epsilon_greedy_probs([1.0, 2.0, 3.0], [True, False, True], epsilon=0.2)
    assert probs[1] == 0.0
    assert pytest.approx(probs.sum()) == 1.0
    assert probs[2] > probs[0]                            # greedy action gets the mass


# ---------------------------------------------------------------- tabular math
def test_q_learning_update_matches_td_formula():
    agent = toy_agent()
    agent._row(0)[:] = [1.0, 2.0]
    agent._row(1)[:] = [3.0, 0.5]
    agent.select_action(None, info_of(0), explore=False)
    metrics = agent.update(None, agent.flat_action(1), 1.0, None, False, False, info_of(1))
    expected = 2.0 + 0.5 * (1.0 + 0.9 * 3.0 - 2.0)
    assert agent.q_values(0)[1] == pytest.approx(expected)
    assert metrics["td_error"] == pytest.approx(1.0 + 0.9 * 3.0 - 2.0)


def test_q_learning_does_not_bootstrap_when_terminated():
    agent = toy_agent()
    agent._row(0)[:] = [0.0, 0.0]
    agent._row(1)[:] = [100.0, 100.0]
    agent.select_action(None, info_of(0), explore=False)
    agent.update(None, agent.flat_action(0), 2.0, None, True, False, info_of(1))
    assert agent.q_values(0)[0] == pytest.approx(0.5 * 2.0)


def test_sarsa_bootstraps_on_the_action_it_will_take():
    agent = toy_agent(SarsaAgent, epsilon=0.0)
    agent._row(0)[:] = [0.0, 0.0]
    agent._row(1)[:] = [4.0, 1.0]                          # greedy next action is 0
    agent.select_action(None, info_of(0), explore=False)
    agent.update(None, agent.flat_action(1), 0.0, None, False, False, info_of(1))
    assert agent.q_values(0)[1] == pytest.approx(0.5 * (0.0 + 0.9 * 4.0))
    # the next select_action must return the bootstrapped action (on-policy)
    assert agent.select_action(None, info_of(1), explore=True).tolist() == [0]


def test_expected_sarsa_uses_the_epsilon_greedy_expectation():
    agent = toy_agent(ExpectedSarsaAgent, epsilon=0.2)
    agent._row(0)[:] = [0.0, 0.0]
    agent._row(1)[:] = [4.0, 1.0]
    agent.select_action(None, info_of(0), explore=False)
    agent.update(None, agent.flat_action(0), 0.0, None, False, False, info_of(1))
    expected_next = (1 - 0.2) * 4.0 + 0.2 * (4.0 + 1.0) / 2   # greedy + uniform over 2 actions
    assert agent.q_values(0)[0] == pytest.approx(0.5 * 0.9 * expected_next)


def test_epsilon_decays_to_its_floor():
    agent = toy_agent(epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.5, auto_decay=True)
    for _ in range(10):
        agent.select_action(None, info_of(0), explore=False)
        agent.update(None, agent.flat_action(0), 0.0, None, True, False, info_of(1))
    assert agent.epsilon == pytest.approx(0.05)
    assert agent.episodes == 10


def test_tabular_agent_learns_a_toy_mdp():
    agent = toy_agent(alpha=0.5, gamma=0.9, epsilon=1.0, epsilon_decay=0.9, auto_decay=True)
    for _ in range(60):                                     # action 0 pays 1, action 1 pays 0
        agent.select_action(None, info_of(0), explore=True)
        action = agent.flat_action(0) if agent.epsilon < 0.5 else agent.flat_action(
            int(agent.rng.integers(2)))
        reward = 1.0 if action.tolist() == [0] else 0.0
        agent.update(None, action, reward, None, True, False, info_of(1))
    assert agent.select_action(None, info_of(0), explore=False).tolist() == [0]


# ---------------------------------------------------------------- checkpoints
@pytest.mark.parametrize("suffix", [".pkl", ".npy"])
def test_checkpoint_roundtrip(tmp_path, suffix):
    agent = toy_agent(sparse=suffix == ".pkl")
    agent._row(0)[:] = [1.5, -2.0]
    agent.epsilon = 0.3
    path = tmp_path / f"agent{suffix}"
    agent.save(path)
    clone = toy_agent(sparse=suffix == ".pkl")
    clone.load(path)
    assert clone.q_values(0).tolist() == pytest.approx([1.5, -2.0])
    if suffix == ".pkl":
        assert clone.epsilon == pytest.approx(0.3)


def test_dense_npy_refused_for_a_huge_state_space(tmp_path):
    agent = QLearningAgent(n_states=5_000_000, n_actions=10)
    with pytest.raises(ValueError):
        agent.save(tmp_path / "big.npy")


# ------------------------------------------------------------------ baselines
def test_coolest_rack_picks_the_coldest_valid_rack():
    info = {"queue_len": 1, "racks": [
        {"temps": [70.0, 72.0], "free_gpus": 2},
        {"temps": [60.0, 64.0], "free_gpus": 1},
        {"temps": [50.0, 51.0], "free_gpus": 0},           # full -> not a candidate
    ]}
    agent = CoolestRack((4, 4))
    assert int(agent.select_action(None, info)[0]) == 1


def test_greedy_best_fit_packs_the_fullest_rack():
    info = {"queue_len": 1, "racks": [
        {"temps": [60.0], "free_gpus": 4},
        {"temps": [60.0], "free_gpus": 1},                 # tightest fit
    ]}
    agent = GreedyBestFit((3, 4))
    assert int(agent.select_action(None, info)[0]) == 1


def test_baselines_defer_when_the_queue_is_empty():
    info = {"queue_len": 0, "racks": [{"temps": [60.0], "free_gpus": 2}]}
    for agent in (CoolestRack((2, 4)), GreedyBestFit((2, 4))):
        assert int(agent.select_action(None, info)[0]) == agent.defer_action


@pytest.mark.parametrize("cls", [CoolestRack, GreedyBestFit])
def test_baselines_run_a_real_episode(cls):
    env = small_env()
    result = benchmark_runner.rollout(env, cls.from_env(env), seed=0)
    assert result["steps"] == env.cfg.max_steps
    assert np.isfinite(result["return"])


# ------------------------------------------------------------------ ensembles
def _two_members(rows_a, rows_b):
    first = toy_agent()
    second = toy_agent(SarsaAgent)
    first._row(0)[:] = rows_a
    second._row(0)[:] = rows_b
    return first, second


def test_majority_voting_breaks_ties_deterministically():
    first, second = _two_members([5.0, 0.0], [0.0, 5.0])   # they disagree 1-1
    ensemble = MajorityVotingEnsemble([first, second])
    assert ensemble.votes(None, info_of(0)) == {0: 1.0, 1: 1.0}
    assert ensemble.select_action(None, info_of(0)).tolist() == [0]   # lowest index wins
    weighted = MajorityVotingEnsemble([first, second], weights=[2.0, 1.0])
    assert weighted.select_action(None, info_of(0)).tolist() == [0]


def test_majority_voting_follows_the_majority():
    first, second = _two_members([5.0, 0.0], [0.0, 5.0])
    third = toy_agent(ExpectedSarsaAgent)
    third._row(0)[:] = [0.0, 5.0]
    ensemble = MajorityVotingEnsemble([first, second, third])
    assert ensemble.select_action(None, info_of(0)).tolist() == [1]


def test_q_averaging_normalizes_member_scales():
    # member A prefers action 0, member B (100x larger scale) prefers action 1;
    # raw averaging would follow B, normalized averaging is a 1-1 tie -> action 0
    first, second = _two_members([2.0, 1.0], [100.0, 200.0])
    normalized = QAverageEnsemble([first, second], normalize="minmax")
    assert normalized.select_action(None, info_of(0)).tolist() == [0]
    raw = QAverageEnsemble([first, second], normalize="none")
    assert raw.select_action(None, info_of(0)).tolist() == [1]


def test_q_averaging_skips_unvisited_members():
    first, second = _two_members([1.0, 3.0], [0.0, 0.0])
    second._table.clear()                                   # second has never seen state 0
    ensemble = QAverageEnsemble([first, second], normalize="minmax")
    assert ensemble.select_action(None, info_of(0)).tolist() == [1]


def test_ensemble_checkpoint_roundtrip(tmp_path):
    first, second = _two_members([1.0, 3.0], [0.0, 0.0])
    ensemble = MajorityVotingEnsemble([first, second])
    path = tmp_path / "ensemble.json"
    ensemble.save(path)
    assert (tmp_path / "ensemble_member0.pkl").exists()
    clone = MajorityVotingEnsemble([toy_agent(), toy_agent()])
    clone.load(path)
    assert len(clone.agents) == 2
    assert clone.select_action(None, info_of(0)).tolist() == ensemble.select_action(
        None, info_of(0)).tolist()


# ------------------------------------------------------------------- contract
def test_every_agent_implements_the_contract():
    env = small_env()
    agents = benchmark_runner.build_agents(env, seed=0)
    for name, agent in agents.items():
        assert isinstance(agent, BaseAgent), name
        metadata = agent.get_metadata()
        assert metadata["name"] and metadata["type"]
        assert isinstance(agent.update(None, None, 0.0, None, False, False, None), dict)


def test_tabular_agent_never_places_on_a_full_rack():
    env = small_env()
    obs, info = env.reset(seed=0)
    env.queue.clear()
    env.queue.append(Job(0, 0, 5, 1.0))
    for gpu in env.dc.racks[0].gpus:
        gpu.assign_job(job_id=30_000 + gpu.gpu_id)
    agent = QLearningAgent.from_env(env, epsilon=1.0)      # pure random exploration
    targets = {int(agent.select_action(obs, info)[0]) for _ in range(50)}
    assert 0 not in targets                                 # masked out every single time
    assert targets                                          # but other targets are explored


# ------------------------------------------------------------------ benchmark
def test_benchmark_runner_writes_every_artifact(tmp_path):
    config = {
        "seed": 0,
        "env": {"n_racks": 2, "gpus_per_rack": 2, "max_steps": 25},
        "workload": {"type": "synthetic", "arrival_rate": 0.8, "mean_duration": 5},
    }
    result = benchmark_runner.run_benchmark(
        config, seeds=(0,), episodes=2, out_dir=tmp_path, name="t")
    summary = json.loads((tmp_path / "t_summary.json").read_text())
    assert set(summary) == set(result["summary"])
    for key in ("return", "sla_job_completion", "throttle_gpu_steps", "energy_kwh", "sla_ok"):
        assert key in summary["q_learning"]
    csv_rows = (tmp_path / "t_metrics.csv").read_text().strip().splitlines()
    assert csv_rows[0].startswith("agent,seed,return")
    assert len(csv_rows) == 1 + len(result["summary"])
    assert (tmp_path / "t_learning_curves.json").exists()
    assert "q_learning" in result["curves"]
    assert benchmark_runner.format_table(result["summary"]).startswith("agent")


def test_metrics_plotter_writes_pngs(tmp_path):
    summary = {
        "a": {"return": -10.0, "return_std": 1.0, "energy_kwh": 5.0, "violations": 0},
        "b": {"return": -12.0, "return_std": 2.0, "energy_kwh": 7.0, "violations": 2},
    }
    curves = {"a": [[-20.0, -15.0, -10.0]], "b": [[-25.0, -18.0, -12.0]]}
    written = metrics_plotter.plot_all(summary, curves, tmp_path, "unit")
    assert len(written) == 4
    for path in written:
        assert path.exists() and path.stat().st_size > 0

# ------------------------------------------------------------- state spec
def test_state_spec_reproduces_the_env_discretization():
    env = small_env(per_rack_cooling=True)
    obs, info = env.reset(seed=0)
    spec = StateSpec.from_env(env)
    assert int(np.prod(spec.sizes(env.cfg.n_racks))) == env.n_discrete_states
    for _ in range(5):
        assert spec.index(info) == env.discrete_state_index()
        obs, _, term, trunc, info = env.step(env.action_space.sample())
        if term or trunc:
            obs, info = env.reset(seed=1)


def test_state_spec_without_cooling_shrinks_the_space():
    env = small_env()
    env.reset(seed=0)
    full = StateSpec.from_env(env)
    lean = StateSpec.from_env(env, include_cooling=False)
    assert lean.sizes(env.cfg.n_racks) == full.sizes(env.cfg.n_racks)[:-1]
    assert (np.prod(lean.sizes(env.cfg.n_racks))
            == env.n_discrete_states // len(env.cfg.cooling_levels))


def test_agent_built_from_a_state_spec_uses_it():
    env = small_env()
    obs, info = env.reset(seed=0)
    lean = StateSpec.from_env(env, include_cooling=False)
    agent = QLearningAgent.from_env(env, state_spec=lean, epsilon=1.0)
    assert agent.n_states == int(np.prod(lean.sizes(env.cfg.n_racks)))
    assert agent.state_index(obs, info) == lean.index(info)
    agent.select_action(obs, info, explore=True)
    with pytest.raises(ValueError):
        agent.state_index(obs, None)


def test_state_spec_rejects_unsorted_bins():
    with pytest.raises(ValueError):
        StateSpec(temp_bin_edges=(80.0, 60.0))


# --------------------------------------------------------- queue shaping
def test_queue_potential_off_means_plain_reward():
    agent = toy_agent(queue_potential=0.0)
    agent._row(0)[:] = [0.0, 0.0]
    agent.select_action(None, {"discrete_state": (0,), "queue_len": 5}, explore=False)
    agent.update(None, agent.flat_action(0), 1.0, None, True, False, {"queue_len": 7})
    assert agent.q_values(0)[0] == pytest.approx(0.5 * 1.0)


def test_queue_potential_shapes_only_through_the_queue():
    agent = toy_agent(queue_potential=0.2)
    agent._row(0)[:] = [0.0, 0.0]
    agent._row(1)[:] = [1.0, 0.0]
    agent.select_action(None, {"discrete_state": (0,), "queue_len": 2}, explore=False)
    metrics = agent.update(None, agent.flat_action(0), 0.0, None, False, False,
                           {"discrete_state": (1,), "queue_len": 3})
    shaped = 0.2 * (2 - 0.9 * 3)
    assert metrics["target"] == pytest.approx(shaped + 0.9 * 1.0)
    agent.select_action(None, {"discrete_state": (0,), "queue_len": 4}, explore=False)
    flat = agent.update(None, agent.flat_action(0), 0.0, None, False, False,
                        {"discrete_state": (1,), "queue_len": 4})
    # a queue that neither grows nor shrinks keeps only the telescoping term
    assert flat["target"] == pytest.approx(0.2 * (4 - 0.9 * 4) + 0.9 * 1.0)


# ---------------------------------------------------- checkpoint mismatch
def test_checkpoint_from_a_different_action_space_is_rejected(tmp_path):
    agent = toy_agent()
    agent._row(0)[:] = [1.0, 2.0]
    path = tmp_path / "agent.pkl"
    agent.save(path)
    other = QLearningAgent(n_states=4, n_actions=6, action_nvec=(3, 2), state_sizes=(4,))
    with pytest.raises(ValueError, match="action space"):
        other.load(path)


def test_n_step_returns_bootstrap_after_n_transitions():
    agent = toy_agent(alpha=0.5, gamma=0.5, n_step=2)
    agent._row(0)[:] = [0.0, 0.0]
    agent._row(1)[:] = [0.0, 0.0]
    agent._row(2)[:] = [4.0, 0.0]
    agent.select_action(None, info_of(0), explore=False)
    assert agent.update(None, agent.flat_action(0), 1.0, None, False, False,
                        info_of(1)) == {}
    agent.select_action(None, info_of(1), explore=False)
    metrics = agent.update(None, agent.flat_action(0), 2.0, None, False, False, info_of(2))
    assert metrics["n_step"] == 2
    assert metrics["target"] == pytest.approx(1.0 + 0.5 * 2.0 + 0.25 * 4.0)
    assert agent.q_values(0)[0] == pytest.approx(0.5 * metrics["target"])


def test_n_step_buffer_is_flushed_at_the_episode_end():
    agent = toy_agent(alpha=1.0, gamma=0.5, n_step=5)
    agent._row(0)[:] = [0.0, 0.0]
    agent.select_action(None, info_of(0), explore=False)
    metrics = agent.update(None, agent.flat_action(0), 3.0, None, True, False, info_of(1))
    assert metrics["n_step"] == 1
    assert agent.q_values(0)[0] == pytest.approx(3.0)
    assert len(agent._buffer) == 0
