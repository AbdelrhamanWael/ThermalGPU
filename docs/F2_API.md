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
initialisation). The benchmark uses `alpha=0.2`, `gamma=0.95`, `decay=0.99`.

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

| Agent | Return (mean ± std) | SLA | Throttled GPU-steps | kWh | PUE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| greedy_best_fit | -12.90 ± 1.33 | 1.000 | 0.0 | 18.18 | 1.73 |
| coolest_rack | -12.85 ± 1.33 | 1.000 | 0.0 | 18.13 | 1.72 |
| q_learning | -15.66 ± 2.32 | 1.000 | 23.3 | 17.36 | 1.64 |
| sarsa | -20.01 ± 6.25 | 1.000 | 45.3 | 17.87 | 1.70 |
| expected_sarsa | -16.37 ± 3.72 | 1.000 | 42.0 | 16.97 | 1.61 |
| ensemble_q_averaging | -29.19 ± 12.02 | 1.000 | 78.7 | 15.66 | 1.62 |
| ensemble_majority_voting | -16.38 ± 3.40 | 1.000 | 70.0 | 15.86 | 1.53 |

**Status of the F2 acceptance criterion** ("tabular agents outperform the
baselines on composite reward"): **not met yet**. The tabular agents learn a
cheaper cooling policy (15.7-17.9 kWh against 18.1 for the baselines) but pay
for it with throttling and a longer queue, and end 3-16 points behind on
return. The learning curves in `results/f2_benchmark_learning_curves.png` show
steady improvement from about -24 to about -18 within 400 episodes, i.e. the
agents are still climbing; the remaining gap is sample efficiency (each of the
972 discrete states is visited ~150 times at 400 episodes), not a defect in
the update rules. Next steps: more episodes per seed, a learned/coarser
temperature feature, and a discussion with F1 about the reward weights, where
one kWh costs 1.0 while a throttled GPU-step costs 0.05.
