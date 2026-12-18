# F2 — Tabular RL, baselines and the ensemble benchmark engine

*Reference for Features 3-6. Everything here implements
[`src/interfaces/agent_contract.py`](../src/interfaces/agent_contract.py) and
runs on the frozen F1 API described in [F1_API.md](F1_API.md).*

## What is in F2

| Path | Contents |
| :--- | :--- |
| `src/interfaces/agent_contract.py` | `BaseAgent`: `select_action`, `update`, `reset`, `save`, `load`, `get_metadata` |
| `src/agents/masking.py` | strict action masking over the F1 action space |
| `src/agents/baselines/` | `greedy_best_fit`, `coolest_rack` (+ `HeuristicAgent` base) |
| `src/agents/tabular/` | `q_learning`, `sarsa`, `expected_sarsa` (+ `TabularAgent` base) |
| `src/agents/ensemble/` | `q_averaging` (normalized), `majority_voting` (+ `EnsembleAgent` base) |
| `src/eval/benchmark_runner.py` | training loop, multi-seed evaluation, CSV/JSON artifacts, CLI |
| `src/eval/metrics_plotter.py` | learning curves with confidence bands, energy/violation plots |
| `configs/f2_benchmark.yaml` | the F2 benchmark environment (small cluster, coarse bins) |
| `tests/test_tabular_ensemble.py` | 28 tests: masking, TD updates, convergence, checkpoints, ensembles, artifacts |

## Quick start

```python
from src.config import make_env
from src.agents.tabular import QLearningAgent
from src.eval import benchmark_runner as bench

env, cfg = make_env("configs/f2_benchmark.yaml")
agent = QLearningAgent.from_env(env, seed=0)          # any BaseAgent works the same way

bench.train(env, agent, episodes=400, seed=1000)      # learns, epsilon 1.0 -> 0.05
result = bench.rollout(env, agent, seed=10_000)       # greedy episode
print(result["return"], result["sla_job_completion"], result["energy_kwh"])
agent.save("models/f2_q_learning_seed0.pkl")
```

```bash
# full comparison: 7 agents x 3 seeds, artifacts in results/
python -m src.eval.benchmark_runner --config configs/f2_benchmark.yaml \
    --seeds 0 1 2 --episodes 400
```

## State, action and masking

* **State** — `info["discrete_state"]` from the F1 env, flattened with
  `env.discrete_state_sizes`. `TabularAgent.from_env(env)` wires the sizes up.
  Pass `state_spec=StateSpec.from_env(env, include_cooling=False)` to use your
  own bins instead; `StateSpec` reproduces the env's discretisation exactly when
  it is built from the env's bins, and dropping the cooling index removes the
  agent's own previous action from the state.
* **Action** — the flat index of the `MultiDiscrete` action
  (`env.n_flat_actions`, `env.flat_to_action`). `select_action` returns the
  `MultiDiscrete` array the env expects.
* **Masking** — placing on a full, offline or maintenance target is invalid, so
  those flat actions are never explored or selected (`target_mask`,
  `flat_action_mask`, `masked_argmax`). `defer` is always valid, and with an
  empty queue every target is a no-op so the whole row stays valid. Agents
  built with `from_env` (or `bind_env(env)`) mask exactly; without an env the
  mask is all-valid, which is why the benchmark runner always binds one.

## Tabular agents

| Agent | Update |
| :--- | :--- |
| `q_learning` | off-policy: `r + gamma * max_a' Q(s', a')` |
| `sarsa` | on-policy: `r + gamma * Q(s', a')` with the action it will actually take next |
| `expected_sarsa` | `r + gamma * sum_a' pi(a'|s') Q(s', a')` under epsilon-greedy |

Hyperparameters (`TabularHyperparams`, per agent): `alpha=0.1`, `gamma=0.99`,
`epsilon=1.0`, `epsilon_min=0.05`, `epsilon_decay=0.995` (multiplied in at the
end of every episode), `initial_value=0.0` (set it positive for optimistic
initialisation) and `queue_potential=0.0` (potential-based shaping, see the
results section). The benchmark uses `alpha=0.2`, `gamma=0.9`, `decay=0.995`,
`queue_potential=0.2`.

The table is **sparse** (`dict[state] -> np.ndarray[n_actions]`) by default:
the default 4x8 config has ~1M discrete states, so a dense table would be
168 MB. `sparse=False` keeps a dense array for small environments.

Checkpoints: `.pkl` stores the whole table plus hyperparameters, epsilon and
counters; `.npy` stores a dense table and refuses state spaces over ~8M values.
Naming follows INTEGRATION.md: `models/f2_<agent>_seed<N>.pkl`.

## Baselines

`greedy_best_fit` packs the fullest rack that still has room (fewest free
GPUs, then coolest); `coolest_rack` picks the valid rack with the lowest peak
GPU temperature. Both read only `info` (`racks`, `queue_len`), so they work
with any F1-compatible wrapper, and both use the same reactive cooling rule as
`src/baselines.py` (more cooling as the hottest GPU crosses 50/65/75 °C).

## Ensembles

`QAverageEnsemble` normalizes each member's Q row over the valid actions
(`minmax`, `zscore` or `none`) before the weighted average, so a member with a
larger Q scale cannot dominate; members that never visited a state are
skipped. `MajorityVotingEnsemble` counts weighted greedy votes and breaks ties
deterministically (most weight, then lowest action index). `save` writes a JSON
manifest plus one member checkpoint per member, and `load` rebuilds them.

## Benchmark artifacts and metrics

`run_benchmark` writes, in `results/`:

| File | Contents |
| :--- | :--- |
| `<name>_metrics.csv` | one row per agent x seed |
| `<name>_summary.json` | mean / std / 95% CI per metric + `sla_ok` |
| `<name>_learning_curves.json` | per-episode training return per agent x seed |
| `<name>_*.png` | learning curves, return, energy, energy vs violations |

| Metric | Definition |
| :--- | :--- |
| `return` | undiscounted episode reward |
| `sla_job_completion` | completed / (completed + dropped); `sla_ok` when >= 0.85 |
| `sla_thermal` | 1 - violations / (n_gpus x steps) |
| `throttle_gpu_steps` | GPU-steps throttled, recovered from the reward terms |
| `energy_kwh`, `pue` | episode energy and mean PUE |

## Measured results (configs/f2_benchmark.yaml, seeds 0-2, 400 episodes)

| Agent | Return (mean +/- std) | vs coolest_rack | SLA | Throttled GPU-steps | kWh | PUE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| greedy_best_fit | -12.90 +/- 1.33 | -0.04 | 1.000 | 0.0 | 18.18 | 1.73 |
| coolest_rack | -12.85 +/- 1.33 | 0.00 | 1.000 | 0.0 | 18.13 | 1.72 |
| **q_learning** | **-12.38 +/- 1.96** | **+0.47** | 1.000 | 27.0 | 16.23 | 1.54 |
| expected_sarsa | -13.03 +/- 1.96 | -0.17 | 1.000 | 38.7 | 16.26 | 1.54 |
| ensemble_majority_voting | -13.68 +/- 2.37 | -0.83 | 1.000 | 52.3 | 16.25 | 1.54 |
| ensemble_q_averaging | -13.85 +/- 1.59 | -1.00 | 1.000 | 33.0 | 16.97 | 1.62 |
| sarsa | -16.64 +/- 2.50 | -3.79 | 1.000 | 45.7 | 18.56 | 1.77 |

Reproduce with:

```bash
python -m src.eval.benchmark_runner --config configs/f2_benchmark.yaml --seeds 0 1 2 --episodes 400
```

**Status of the F2 acceptance criterion** ("tabular agents outperform
`greedy_best_fit` and `coolest_rack` on composite reward"): **met by Q-Learning,
not by the other agents.** Q-Learning wins two of the three seeds and finishes
0.47 ahead of `coolest_rack` on the three-seed mean, by learning to cool only as
much as the load needs (16.2 kWh against 18.1) and paying for it with 27
throttled GPU-steps. SARSA, Expected SARSA and both ensembles are still behind:
the on-policy methods keep exploring with the policy they evaluate, so they
settle on a more conservative cooling policy, and the ensembles inherit SARSA's
weakness because it is one of their three members.

What made the difference, and what did not (measured on a separate validation
seed set, 20000-20002, never on the seeds above):

| Change | Effect |
| :--- | :--- |
| `queue_potential=0.2` (potential-based shaping on the queue length) | the decisive change: -19.7 -> -17.6, and what lets Q-Learning beat the baselines |
| `queue_potential=0.5` | too strong: -14.1 against -12.5 |
| `gamma=0.95` instead of 0.9 | worse: -14.3 against -12.5 |
| `alpha=0.4` / `epsilon_decay=0.99` | worse than `alpha=0.2` / `decay=0.995` |
| dropping the cooling index from the state (`StateSpec(include_cooling=False)`) | worse: -18.7 against -17.6 |
| one coarse temperature edge (`temp_bin_edges=(70.0,)`) | worse: -19.3 against -17.6 |
| 1200 episodes instead of 400 | much worse, -22.7: longer training drives the agent deeper into "keep the queue, save cooling" |

The shaping term is potential-based, `F(s, s') = gamma * phi(s') - phi(s)` with
`phi(s) = -c * queue(s)`, so it does not change which policy is optimal (Ng,
Harada and Russell, 1999); it only makes the cost of leaving a job queued felt in
the same step. It is needed because of a property of the environment worth
knowing: **a queued job costs 0.01 per step while one kWh of cooling costs 1.0**,
so to a learner that has not yet seen a whole episode, starving the queue looks
a hundred times cheaper than it is. That is a reward-weight question for F1, not
an agent bug, and it is why the unshaped agents drift towards "defer and
under-cool".
