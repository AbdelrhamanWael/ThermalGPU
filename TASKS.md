# ThermalGPU — Team Task Breakdown (F1–F6)

This document defines the exact responsibilities, module deliverables, dependencies, and acceptance criteria for all 6 team members. Each member works primarily within their assigned directories and integrates through `src/interfaces/`.

---

## Milestone Schedule

| Phase | Target | Goal |
| :--- | :--- | :--- |
| **Phase 1: Contracts & Core Env** | Week 1 | Finalize `src/interfaces/`, Alibaba trace schema, and `ThermalEnv` (`F1`). |
| **Phase 2: Baselines & RL Agents** | Week 2 | Implement `F2` baselines/tabular RL and unblock `F3`, `F4`, `F5` wrappers. |
| **Phase 3: Bonus Modules & GUI** | Week 3 | Complete `F3` (MARL), `F4` (HRL), `F5` (Online Drift), `F1` (Bonus 4), and `F6` (Voice + GUI). |
| **Phase 4: Integration & Benchmarks** | Week 4 | End-to-end integration, multi-seed benchmarking, plots in `results/`, and full `pytest` pass. |

---

## Shared Responsibilities (All Members)

- **`src/interfaces/env_contract.py` & `src/interfaces/agent_contract.py`**:
  - Agree on observation/action/info schemas before writing concrete implementations (see [INTEGRATION.md](INTEGRATION.md)).
  - Do not break shared contract signatures without team consensus and updating tests.

---

## [F1] Data Pipeline, Thermal Physics & Adaptive Environment (+ Bonus 4)

**Owner:** Member 1  
**Directories:** `src/data/`, `src/env/`, `tests/test_env.py`

### Deliverables
1. **`src/data/alibaba_preprocessor.py`**
   - Parse raw Alibaba GPU cluster trace CSVs from `data/raw/`.
   - Clean missing values, normalize GPU/memory/power demand, and extract arrival timestamps and job durations.
   - Export processed episode-ready traces to `data/processed/`.
2. **`src/data/trace_loader.py`**
   - Load processed traces into deterministic or sampled episode job streams.
   - Support train/validation/test splits and reproducible seeding.
3. **`src/env/physics_model.py`**
   - Implement RC (Resistance-Capacitance) thermal model for $N$ GPU racks.
   - Compute per-rack temperature updates from active GPU power draw, adjacent-rack thermal coupling, ambient temperature, and CRAC cooling airflow.
   - Enforce thermal throttling / SLA violation thresholds.
4. **`src/env/state_discretizer.py`**
   - Bin continuous rack temperatures, utilization levels, and queue depth into compact discrete state tuples/indices for tabular RL (`F2`, `F4`, `F5`).
5. **`src/env/thermal_env.py`**
   - Implement Gymnasium-compatible `ThermalEnv` conforming to `env_contract.py`.
   - Expose `reset(seed=...)`, `step(action)`, `observation_space`, `action_space`, and rich `info` telemetry (rack temps, cooling power, SLA violations, queue length).
6. **`src/env/adaptive_controller.py` *(Bonus 4)***
   - Dynamically adjust environment parameters (e.g., CRAC cooling bounds, reward penalty weights, or thermal safety margins) based on workload intensity or episode progress.
7. **`tests/test_env.py`**
   - Unit tests for trace loading, thermal energy conservation/bounds, state discretization, `ThermalEnv` Gymnasium compliance, and `AdaptiveController`.

### Acceptance Criteria
- `ThermalEnv` passes `gymnasium.utils.env_checker.check_env` (or equivalent contract assertions).
- Stepping 1,000+ trace steps produces bounded, physically plausible temperatures ($20^\circ\text{C}$–$105^\circ\text{C}$).
- `tests/test_env.py` passes 100%.

---

## [F2] Core Tabular RL, Baselines, Ensemble & Benchmarking

**Owner:** Member 2  
**Directories:** `src/agents/`, `src/eval/`, `tests/test_tabular_ensemble.py`

### Deliverables
1. **Baselines (`src/agents/baselines/`)**
   - `greedy_best_fit.py`: Places jobs on the first/best-fitting rack with sufficient GPU capacity.
   - `coolest_rack.py`: Places jobs on the valid rack with the lowest current temperature.
2. **Tabular RL (`src/agents/tabular/`)**
   - `q_learning.py`: Off-policy TD(0) Q-Learning with $\epsilon$-greedy decay.
   - `sarsa.py`: On-policy TD(0) SARSA.
   - `expected_sarsa.py`: Expected SARSA using expected next-state value under $\epsilon$-greedy policy.
3. **Ensemble Methods (`src/agents/ensemble/`)**
   - `q_averaging.py`: Combines Q-tables from multiple trained tabular agents via weighted/uniform Q-value averaging.
   - `majority_voting.py`: Selects action by majority vote across constituent agents (with deterministic tie-breaking).
4. **Evaluation (`src/eval/`)**
   - `benchmark_runner.py`: Runs multi-seed evaluations across baselines, tabular agents, and ensembles; logs CSV/JSON metrics to `results/`.
   - `metrics_plotter.py`: Generates publication-ready plots (learning curves with confidence intervals, energy vs. thermal violations, latency comparisons) in `results/`.
5. **`tests/test_tabular_ensemble.py`**
   - Tests for convergence on toy/short episodes, save/load round-trips to `models/`, ensemble action selection, and benchmark runner output.

### Acceptance Criteria
- All agents implement `agent_contract.py`.
- Tabular agents outperform `greedy_best_fit` and `coolest_rack` on composite reward over multi-seed evaluation.
- `tests/test_tabular_ensemble.py` passes 100%.

---

## [F3] Multi-Agent RL with PettingZoo (Bonus 2)

**Owner:** Member 3  
**Directories:** `src/marl/`, `tests/test_marl.py`

### Deliverables
1. **`src/marl/pettingzoo_env.py`**
   - PettingZoo `ParallelEnv` (or `AECEnv`) wrapping `ThermalEnv` / `physics_model.py`.
   - Decomposes control into multiple agents (e.g., per-rack agents or Scheduler Agent + Cooling Agents) with local observations and shared/mixed reward.
2. **`src/marl/cooling_agent.py`**
   - Independent or coordinated tabular/RL agent controlling per-zone CRAC cooling levels.
3. **`src/marl/marl_trainer.py`**
   - Multi-agent training loop with per-agent checkpointing to `models/`.
4. **`src/marl/marl_benchmark.py`**
   - Evaluates MARL vs. single-agent tabular RL and baselines on cooling energy and peak rack temperature.
5. **`tests/test_marl.py`**
   - PettingZoo API test (`parallel_api_test` / `api_test`), multi-agent step/reset consistency, and trainer smoke tests.

### Acceptance Criteria
- Passes PettingZoo official API compliance test.
- Demonstrates coordinated cooling + scheduling without deadlocks or NaN rewards.
- `tests/test_marl.py` passes 100%.

---

## [F4] Two-Level Semi-MDP Hierarchical RL (Bonus 5)

**Owner:** Member 4  
**Directories:** `src/hrl/`, `tests/test_hrl.py`

### Deliverables
1. **`src/hrl/semi_mdp_wrapper.py`**
   - Wraps `ThermalEnv` to support temporally extended options/macro-steps ($\tau \ge 1$ primitive steps) and accumulated discounted option rewards.
2. **`src/hrl/high_level_manager.py`**
   - Macro-policy selecting high-level goals/regimes (e.g., `CONSERVE_ENERGY`, `BALANCE_THERMAL`, `CLEAR_QUEUE`, or target rack zone) every $K$ steps or upon subgoal completion.
3. **`src/hrl/low_level_executor.py`**
   - Primitive-level policy selecting rack placement & cooling actions conditioned on both current state and active high-level goal.
4. **`src/hrl/hrl_trainer.py`**
   - Joint/alternating two-level Semi-MDP Q-learning training loop, saving manager & executor models to `models/`.
5. **`tests/test_hrl.py`**
   - Tests for Semi-MDP option duration accounting, discounted cumulative reward, manager-executor handoff, and training convergence.

### Acceptance Criteria
- Semi-MDP discounted reward matches manual step-by-step accumulation.
- High-level goals measurably steer low-level action distributions.
- `tests/test_hrl.py` passes 100%.

---

## [F5] Online RL & Concept Drift Adaptation (Bonus 3)

**Owner:** Member 5  
**Directories:** `src/online_rl/`, `tests/test_online_rl.py`

### Deliverables
1. **`src/online_rl/drift_injector.py`**
   - Injects controlled non-stationary shifts into workload traces or ambient temperature: sudden spikes, gradual ambient warming, and recurring diurnal/regime shifts.
2. **`src/online_rl/drift_detector.py`**
   - Online statistical change-point detector (e.g., Page-Hinkley, ADWIN, or sliding-window TD-error/reward monitor) emitting drift alerts and severity scores.
3. **`src/online_rl/online_learner.py`**
   - Online-adaptive RL agent implementing `agent_contract.py` that dynamically adjusts learning rate $\alpha$ and exploration $\epsilon$ (or partial Q-table reset/replay) when `drift_detector` triggers.
4. **`src/online_rl/online_benchmark.py`**
   - Benchmarks frozen offline policy vs. `online_learner` across drift scenarios, logging recovery time and cumulative regret to `results/`.
5. **`tests/test_online_rl.py`**
   - Tests for drift injection determinism, false-positive/detection-delay bounds on synthetic signals, and post-drift recovery.

### Acceptance Criteria
- `drift_detector` reliably detects injected sudden & gradual drifts with bounded delay.
- `online_learner` recovers post-drift performance faster than a frozen policy.
- `tests/test_online_rl.py` passes 100%.

---

## [F6] Offline Voice Control & 2D Data Center Floorplan GUI (Bonus 1)

**Owner:** Member 6  
**Directories:** `src/voice/`, `src/gui/`, `app.py`, `tests/test_voice_gui.py`

### Deliverables
1. **Offline Voice Pipeline (`src/voice/`)**
   - `mfcc_extractor.py`: Extracts MFCC (+ delta/delta-delta) features from offline audio/microphone buffers using `librosa`/`scipy`.
   - `gmm_hmm_model.py`: Trains and runs offline GMM-HMM isolated-word/command classifiers (`hmmlearn`) for cluster commands (e.g., `"pause"`, `"resume"`, `"status"`, `"cool down"`, `"switch agent"`).
   - `voice_listener.py`: Non-blocking background audio capture & command dispatcher.
   - `tts_speaker.py`: Offline text-to-speech status announcements (`pyttsx3`).
2. **2D Floorplan GUI (`src/gui/` & `app.py`)**
   - `floorplan_app.py`: Main Pygame event loop, layout, and user controls (play/pause, speed, agent selector, drift toggle).
   - `heatmap_renderer.py`: Renders the 2D data center rack grid with real-time thermal color-mapping, utilization bars, and hotspot alerts.
   - `hud_panel.py`: Displays live KPIs (PUE, average/peak temp, queue depth, cumulative reward, active voice command, drift status).
   - `agent_bridge.py`: Adapter connecting `floorplan_app.py` to any agent implementing `agent_contract.py` (F2, F3, F4, F5).
   - `app.py`: Unified CLI/GUI launcher.
3. **`tests/test_voice_gui.py`**
   - Tests for MFCC feature shapes, GMM-HMM train/predict on synthetic audio, `agent_bridge` stepping, and headless GUI rendering/state updates.

### Acceptance Criteria
- 100% offline voice recognition and TTS (no cloud APIs).
- GUI runs smoothly at interactive frame rates and can hot-swap between F2/F3/F4/F5 agents via `agent_bridge`.
- `tests/test_voice_gui.py` passes 100%.
