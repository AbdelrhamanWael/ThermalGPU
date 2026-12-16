# ThermalGPU — System Integration & Interface Specification

This document defines the architectural contracts, data schemas, and integration boundaries that allow all 6 members (`F1`–`F6`) to develop independently and integrate seamlessly.

---

## 1. Shared Interface Contracts (`src/interfaces/`)

All cross-module communication MUST adhere to the contracts defined in `src/interfaces/env_contract.py` and `src/interfaces/agent_contract.py`.

### 1.1 Environment Contract (`src/interfaces/env_contract.py`)

`ThermalEnv` (F1) and any environment wrappers (F3, F4, F5) must expose a consistent Gymnasium-compatible surface:

| Member / Method | Signature / Type | Semantics |
| :--- | :--- | :--- |
| `observation_space` | `gymnasium.Space` | Discrete or Box space matching the environment's observation output. |
| `action_space` | `gymnasium.Space` | Discrete or MultiDiscrete space for rack placement + cooling level. |
| `reset(seed, options)` | `-> (obs, info)` | Resets trace pointer, rack temperatures to ambient, and queue; returns initial observation and telemetry `info`. |
| `step(action)` | `-> (obs, reward, terminated, truncated, info)` | Advances simulation by 1 control step ($\Delta t$), updates RC thermal physics, applies cooling, and returns telemetry. |
| `get_state_snapshot()` | `-> dict` | Returns full continuous state (rack temps, GPU utilization, CRAC power, queue depth) for GUI/MARL/Drift inspection. |

#### Standard `info` Telemetry Dictionary
Every `step()` and `reset()` call MUST include at least these keys in `info`:

| Key | Type | Description |
| :--- | :--- | :--- |
| `rack_temps` | `np.ndarray` shape `(num_racks,)` | Current temperature ($^\circ\text{C}$) of each GPU rack. |
| `rack_utils` | `np.ndarray` shape `(num_racks,)` | Current GPU utilization $[0.0, 1.0]$ per rack. |
| `cooling_power_kw` | `float` | Total CRAC cooling power consumed in this step (kW). |
| `compute_power_kw` | `float` | Total GPU compute power consumed in this step (kW). |
| `queue_length` | `int` | Number of jobs currently waiting in the dispatch queue. |
| `sla_violations` | `int` | Count of thermal throttling or missed-deadline events in this step. |
| `pue` | `float` | Instantaneous Power Usage Effectiveness: $(\text{Compute} + \text{Cooling}) / \text{Compute}$. |
| `step_index` | `int` | Current simulation timestep within the episode. |

### 1.2 Agent Contract (`src/interfaces/agent_contract.py`)

All single-agent policies (`F2` baselines/tabular/ensembles, `F4` HRL wrapper, `F5` online learner) must implement:

| Method | Signature / Type | Semantics |
| :--- | :--- | :--- |
| `select_action(obs, info=None, explore=True)` | `-> action` | Returns a valid action in `action_space`. When `explore=False`, acts greedily. |
| `update(obs, action, reward, next_obs, terminated, truncated, info=None)` | `-> dict` | Performs learning update (no-op for baselines) and returns optional training metrics (e.g., `td_error`, `loss`). |
| `save(path)` | `-> None` | Serializes policy/Q-table/metadata to `models/`. |
| `load(path)` | `-> None` | Restores policy/Q-table/metadata from `models/`. |
| `get_metadata()` | `-> dict` | Returns agent name, type, hyperparameters, and training episodes for GUI HUD & benchmark logging. |

---

## 2. Data Pipeline & Trace Schema (`F1` $\rightarrow$ All)

- **Input:** Raw Alibaba GPU Cluster Trace files placed in `data/raw/` (gitignored).
- **Output:** Preprocessed trace files in `data/processed/` consumed by `trace_loader.py`.
- **Per-Job Record Schema:**
  - `arrival_step` (`int`): Discrete timestep the job enters the queue.
  - `gpu_demand` (`int` or `float`): Number/fraction of GPUs requested.
  - `duration_steps` (`int`): Expected execution duration in simulation steps.
  - `power_watts` (`float`): Estimated thermal power draw per GPU.
  - `priority` (`int`): Optional job priority tier for SLA penalty weighting.

---

## 3. Feature-to-Feature Integration Matrix

| Producer | Consumer | Integration Mechanism |
| :--- | :--- | :--- |
| **F1 (`ThermalEnv`, `physics_model`)** | **F2 (`agents`, `eval`)** | `F2` trains and evaluates tabular/ensemble agents directly on `ThermalEnv` using `state_discretizer` and `env_contract`. |
| **F1 (`physics_model`, `trace_loader`)** | **F3 (`pettingzoo_env`)** | `F3` wraps `ThermalEnv` / `physics_model` into a PettingZoo `ParallelEnv` where each rack/CRAC zone is an independent agent. |
| **F1 (`ThermalEnv`)** | **F4 (`semi_mdp_wrapper`)** | `F4` wraps `ThermalEnv` in `SemiMDPWrapper` to accumulate rewards over variable-length macro-options $\tau$. |
| **F1 (`ThermalEnv`, `trace_loader`)** | **F5 (`drift_injector`)** | `F5` wraps/perturbs `ThermalEnv` workload streams and ambient temperature to simulate non-stationary drift. |
| **F2 / F3 / F4 / F5 (Trained Agents)** | **F6 (`agent_bridge`)** | `F6` loads saved checkpoints from `models/` and steps any `AgentContract`-compliant agent inside the 2D Floorplan GUI. |
| **F6 (`voice_listener`)** | **F6 (`floorplan_app`)** | Dispatches recognized offline voice commands (`pause`, `resume`, `switch_agent`, `boost_cooling`, `status`) to GUI & `tts_speaker`. |

---

## 4. Artifact & Directory Conventions

1. **Models (`models/`):**
   - Naming convention: `<feature>_<agent_name>_seed<N>.pkl` (or `.npz` / `.json`).
   - Example: `f2_q_learning_seed42.pkl`, `f6_gmm_hmm_commands.pkl`.
2. **Benchmark Results (`results/`):**
   - CSV/JSON logs: `results/<benchmark_name>_metrics.csv`
   - Plots: `results/<benchmark_name>_<metric>.png`
3. **Configuration & Seeding:**
   - All experiments must accept an explicit integer `seed` for reproducibility across `numpy`, `random`, and `gymnasium`.

---

## 5. Integration Checklist (Before Merging to `main`)

1. [ ] Module adheres to `src/interfaces/env_contract.py` and/or `src/interfaces/agent_contract.py`.
2. [ ] No hardcoded absolute paths; all data/model/result paths resolve relative to repository root.
3. [ ] Feature unit test file (`tests/test_*.py`) passes locally with `pytest`.
4. [ ] No large binary artifacts (`data/raw/*`, `models/*`, `*.wav`) committed to Git.
