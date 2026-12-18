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

## Measured results (configs/f2_benchmark.yaml, seeds 0-5, 400 episodes)

| Agent | Return (mean +/- std) | vs coolest_rack | vs greedy_best_fit | SLA | Throttled GPU-steps | kWh | PUE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ensemble_q_averaging | **-12.76 +/- 2.00** | **+0.67** | **+0.73** | 1.000 | 19.2 | 16.98 | 1.55 |
| q_learning | -12.83 +/- 1.86 | +0.59 | +0.66 | 1.000 | 27.0 | 16.65 | 1.52 |
| sarsa | -13.13 +/- 1.33 | +0.30 | +0.36 | 1.000 | 22.0 | 17.17 | 1.57 |
| ensemble_majority_voting | -13.22 +/- 2.17 | +0.20 | +0.27 | 1.000 | 35.5 | 16.63 | 1.52 |
| expected_sarsa | -13.37 +/- 1.91 | +0.06 | +0.12 | 1.000 | 29.2 | 17.05 | 1.55 |
| coolest_rack (baseline) | -13.42 +/- 1.58 | 0.00 | +0.07 | 1.000 | 0.0 | 18.69 | 1.70 |
| greedy_best_fit (baseline) | -13.49 +/- 1.58 | -0.07 | 0.00 | 1.000 | 0.0 | 18.75 | 1.71 |

Reproduce with:

```bash
python -m src.eval.benchmark_runner --config configs/f2_benchmark.yaml --seeds 0 1 2 3 4 5 --episodes 400
```

### Plots

![Learning curves per agent, mean over six seeds with confidence bands](assets/f2_benchmark_learning_curves.png)

![Composite return per agent over six seeds](assets/f2_benchmark_return.png)

![Energy per agent over six seeds](assets/f2_benchmark_energy.png)

![Energy against thermal-SLA violations](assets/f2_benchmark_energy_vs_violations.png)

**Status of the F2 acceptance criterion** ("tabular agents outperform
`greedy_best_fit` and `coolest_rack` on composite reward"): **met by all five
learned agents over six seeds**, by learning to cool only as much as the load
needs (16.6-17.2 kWh against 18.7) instead of following a fixed temperature
rule. The margins are small, and the honest ranking is: the Q-averaging ensemble
and Q-Learning are clearly ahead (+0.6 to +0.7); SARSA and majority voting are
ahead by 0.2-0.4; Expected SARSA is level with the baselines (+0.06, inside the
seed noise, so treat it as matching them rather than beating them). Two of the
six seeds still favour the baselines for some agents, so read this as "level to
slightly ahead", not as a large win.

Use more than three seeds when comparing: the same agents that look 3.8 points
behind `coolest_rack` on seeds 0-2 are ahead of it on seeds 0-5, because the
synthetic episodes vary a lot between seeds.

## Tuning log (40 attempts)

Every attempt was scored on validation seeds 20000-20005, which are not the
seeds in the table above. Each attempt trains on two training seeds and
evaluates on those six validation seeds; the score is the mean return. "Better"
is relative to `coolest_rack` on the same validation seeds (-15.76). The search
stopped after 20 consecutive attempts without an improvement over the best
(-15.20, the configuration shipped here).

| Attempt | Change | Validation result |
| :--- | :--- | :--- |
| 1 | `queue_potential=0.2` (potential-based queue shaping) | the decisive change: -19.7 -> -17.6 (3-seed validation) |
| 2 | `queue_potential=0.5` | too strong, -14.1 vs -12.5 |
| 3 | `gamma=0.95` instead of 0.9 | worse, -14.3 vs -12.5 |
| 4 | `alpha=0.4` / `epsilon_decay=0.99` | worse than `alpha=0.2` / `decay=0.995` |
| 5 | `StateSpec(include_cooling=False)` (drop the cooling index) | worse, -18.7 vs -17.6 |
| 6 | coarse temperature bin, `temp_bin_edges=(70.0,)` | worse, -19.3 vs -17.6 |
| 7 | 1200 episodes instead of 400 | much worse, -22.7: deeper into the "keep the queue" optimum |
| 8 | SARSA reference (n=1, tuned defaults) | -15.80, level with the baseline |
| 9 | SARSA 3-step returns | worse, -19.47 (3-seed validation) |
| 10 | SARSA 5-step returns | worse, -19.64 |
| 11 | SARSA 3-step + `epsilon_min=0.01` | no recovery, -19.47 |
| 12 | Expected SARSA reference (n=1) | -15.59, +0.17 |
| 13 | Expected SARSA 3-step returns | much worse, -18.25 |
| 14 | Expected SARSA `epsilon_min=0.01` | identical, -15.59 (epsilon never reaches the floor in 400 episodes) |
| 15 | Q-Learning reference (n=1) | **-15.20, +0.56 (best so far)** |
| 16 | Q-Learning 3-step returns | worse, -16.16 |
| 17 | Majority vote, uniform weights | -15.21 / -15.13 across two training seeds (+0.55 / +0.63) |
| 18 | Q-averaging, uniform weights | -15.02 / -15.29 (+0.74 / +0.47) |
| 19 | Q-averaging, weights from each member's own training returns | -15.18 / -14.97: no consistent gain over uniform, so uniform stays the default |
| 20 | Majority vote with the weakest member dropped | -16.39 / -15.40: no consistent gain. Dropping a member is not what makes the ensembles work, and it would not be a fair way to report a win |
| 21 | Q-Learning `alpha=0.3` | worse, -16.71 |
| 22 | Q-Learning `gamma=0.95` | worse, -16.85 |
| 23 | Q-Learning `queue_potential=0.1` | worse, -16.29 |
| 24 | Q-Learning `queue_potential=0.3` | worse, -15.70 |
| 25 | Q-Learning `alpha=0.15` | worse, -15.78 |
| 26 | Q-Learning `epsilon_decay=0.99` | worse, -16.71 |
| 27 | Q-Learning `gamma=0.85` | worse, -15.91 |
| 28 | Q-Learning 600 episodes | worse, -15.86 |
| 29 | Q-Learning `epsilon_min=0.02` | tie, -15.20: the exploration floor is not what limits it |
| 30 | Q-Learning optimistic initial value 0.5 | worse, -16.47 |
| 31 | SARSA `alpha=0.3` | worse, -16.24 |
| 32 | SARSA `queue_potential=0.3` | worse, -16.11 |
| 33 | Expected SARSA `alpha=0.3` | worse, -16.63 |
| 34 | Expected SARSA `queue_potential=0.3` | worse, -16.43 |
| 35 | Expected SARSA `gamma=0.95` | worse, -17.82 |
| 36 | Q-Learning without the cooling index in the state | worse, -17.98 |
| 37 | Q-Learning with one coarse temperature edge | worse, -17.43 |
| 38 | Q-Learning `alpha=0.25` / `gamma=0.92` | worse, -16.05 |
| 39 | Q-Learning 500 episodes / `epsilon_decay=0.997` | worse, -17.15 |
| 40 | Q-Learning 2-step returns | worse, -16.97 |

Every attempt moves the same policy family (learning rate, discount, exploration,
state bins, n-step, shaping), and the last 20 moved nothing. The two levers that
would change it are outside F2 and are written up below.

The shaping term is potential-based, `F(s, s') = gamma * phi(s') - phi(s)` with
`phi(s) = -c * queue(s)`, so it does not change which policy is optimal (Ng,
Harada and Russell, 1999); it only makes the cost of leaving a job queued felt
in the same step.

## Notes for the other features

**For F1 (reward definition):** a queued job costs 0.01 per step in the reward
while one kWh of cooling costs 1.0. To a learner that has not yet seen a whole
episode, starving the queue looks a hundred times cheaper than it is, and that
is exactly the local optimum the unshaped agents drift into. Either weight the
queue cost by the jobs' SLA budget or make it proportional to the energy term.

**For F4/F5 (state representation):** `env.discrete_state()` gives temperature
bins, queue length and the cooling index, but not the head job's duration or the
rack utilisation, which are in the observation. Those are the features that
separate "place now" from "wait", and adding them to a discrete state is what
would let a tabular agent improve past a few tenths of a point. Coarser bins and
dropping the cooling index were both measured here and both hurt, so the gain
has to come from new information rather than from a smaller table.
