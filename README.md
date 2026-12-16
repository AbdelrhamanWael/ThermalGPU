# ThermalGPU

**Thermal-Aware GPU Cluster Job Scheduling & Cooling Control via Reinforcement Learning**

ThermalGPU is a 6-member Reinforcement Learning (RL) engineering project that models a multi-rack GPU data center driven by real-world **Alibaba GPU Cluster Traces**. It combines thermodynamic rack modeling, tabular RL, ensemble methods, Multi-Agent RL (MARL), Hierarchical RL (HRL), Online Drift Adaptation, and an interactive 2D Data Center Floorplan GUI with offline Voice Control.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [System Architecture](#system-architecture)
3. [Team & Feature Ownership (F1–F6)](#team--feature-ownership-f1f6)
4. [Repository Structure](#repository-structure)
5. [Environment Setup](#environment-setup)
6. [Testing & Verification](#testing--verification)

---

## Project Overview

Modern GPU clusters face a dual optimization challenge:
1. **Minimize Job Latency & Queue Backlog** by efficiently placing incoming GPU jobs onto available racks.
2. **Minimize Cooling Energy & Thermal Throttling** by avoiding hotspots, balancing heat load across racks, and regulating CRAC (Computer Room Air Conditioning) cooling effort.

ThermalGPU formulates this problem as a Markov Decision Process (MDP) and extends it across five advanced RL paradigms:
- **Core Tabular RL & Ensembles (F2):** Q-Learning, SARSA, Expected SARSA, Q-Averaging, and Majority Voting vs. heuristic baselines.
- **Multi-Agent RL (F3 / Bonus 2):** Decentralized rack/cooling coordination via PettingZoo.
- **Hierarchical RL (F4 / Bonus 5):** Two-level Semi-MDP with a High-Level Manager (macro-goals) and Low-Level Executor.
- **Online RL & Drift Adaptation (F5 / Bonus 3):** Non-stationary workload/ambient drift injection, statistical drift detection, and continual adaptation.
- **Adaptive Environment (F1 / Bonus 4):** Dynamic environment parameter regulation.
- **Offline Voice Control & 2D Floorplan GUI (F6 / Bonus 1):** MFCC + GMM-HMM offline voice commands, offline TTS feedback, and a real-time 2D thermal heatmap & HUD.

---

## System Architecture

```text
                  +-----------------------------------+
                  |   Alibaba GPU Cluster Traces      |
                  |     (data/raw -> data/processed)  |
                  +-----------------+-----------------+
                                    |
                                    v
+-----------------------------------------------------------------------+
|  [F1] ThermalEnv & Physics Model (src/env/)                           |
|  - RC Thermal Dynamics, CRAC Cooling, State Discretizer               |
|  - Bonus 4: AdaptiveController                                        |
+---+-------------------+-------------------+-------------------+-------+
    |                   |                   |                   |
    v                   v                   v                   v
+---------+       +-----------+       +-----------+       +-------------+
|  [F2]   |       |   [F3]    |       |   [F4]    |       |    [F5]     |
| Tabular |       | PettingZoo|       | Two-Level |       |  Online RL  |
|  RL &   |       |   MARL    |       |  Semi-MDP |       |   & Drift   |
|Ensemble |       |           |       |    HRL    |       | Adaptation  |
+----+----+       +-----+-----+       +-----+-----+       +------+------+
     |                  |                   |                    |
     +------------------+---------+---------+--------------------+
                                  |
                                  v (via src/interfaces/agent_contract.py)
                  +-----------------------------------+
                  |  [F6] 2D Floorplan GUI & Voice    |
                  |  - Pygame Heatmap & HUD           |
                  |  - Offline MFCC + GMM-HMM & TTS   |
                  +-----------------------------------+
```

---

## Team & Feature Ownership (F1–F6)

| Member | Feature | Scope | Primary Directories |
| :--- | :--- | :--- | :--- |
| **F1** | Data, Physics & Env (+ Bonus 4) | Alibaba trace pipeline, RC thermal physics, state discretizer, `ThermalEnv`, `AdaptiveController` | `src/data/`, `src/env/`, `tests/test_env.py` |
| **F2** | Core Tabular RL & Ensemble | Heuristic baselines, Q-Learning, SARSA, Expected SARSA, Q-Averaging, Majority Voting, multi-seed benchmarks & plots | `src/agents/`, `src/eval/`, `tests/test_tabular_ensemble.py` |
| **F3** | Multi-Agent RL (Bonus 2) | PettingZoo multi-agent environment, cooling agent, MARL trainer & benchmark | `src/marl/`, `tests/test_marl.py` |
| **F4** | Hierarchical RL (Bonus 5) | Semi-MDP wrapper, high-level manager, low-level executor, HRL trainer | `src/hrl/`, `tests/test_hrl.py` |
| **F5** | Online RL & Drift (Bonus 3) | Drift injector, statistical drift detector, online learner, drift benchmark | `src/online_rl/`, `tests/test_online_rl.py` |
| **F6** | Voice & 2D GUI (Bonus 1) | Offline MFCC + GMM-HMM voice recognizer, offline TTS, 2D floorplan GUI, agent bridge, `app.py` | `src/voice/`, `src/gui/`, `app.py`, `tests/test_voice_gui.py` |
| **SHARED** | Contracts | Abstract environment & agent interfaces agreed upon by all 6 members | `src/interfaces/` |

---

## Repository Structure

```text
ThermalGPU/
├── README.md
├── TASKS.md
├── INTEGRATION.md
├── requirements.txt
├── .gitignore
├── app.py                              # [F6] GUI & Voice application entrypoint
├── data/
│   ├── raw/.gitkeep                    # Raw Alibaba trace files (gitignored)
│   └── processed/.gitkeep              # Preprocessed workload traces (gitignored)
├── models/.gitkeep                     # Saved Q-tables, HMMs, checkpoints (gitignored)
├── results/.gitkeep                    # Benchmark CSVs and plots (gitignored)
├── src/
│   ├── __init__.py
│   ├── interfaces/                     # [SHARED] Abstract contracts
│   │   ├── __init__.py
│   │   ├── env_contract.py
│   │   └── agent_contract.py
│   ├── data/                           # [F1] Alibaba trace pipeline
│   │   ├── __init__.py
│   │   ├── alibaba_preprocessor.py
│   │   └── trace_loader.py
│   ├── env/                            # [F1] Physics, Env & Bonus 4 (Adaptive Env)
│   │   ├── __init__.py
│   │   ├── physics_model.py
│   │   ├── state_discretizer.py
│   │   ├── thermal_env.py
│   │   └── adaptive_controller.py
│   ├── agents/                         # [F2] Core Tabular RL, Baselines & Ensemble
│   │   ├── __init__.py
│   │   ├── baselines/
│   │   │   ├── __init__.py
│   │   │   ├── greedy_best_fit.py
│   │   │   └── coolest_rack.py
│   │   ├── tabular/
│   │   │   ├── __init__.py
│   │   │   ├── q_learning.py
│   │   │   ├── sarsa.py
│   │   │   └── expected_sarsa.py
│   │   └── ensemble/
│   │       ├── __init__.py
│   │       ├── q_averaging.py
│   │       └── majority_voting.py
│   ├── eval/                           # [F2] Multi-seed benchmarking & plotting
│   │   ├── __init__.py
│   │   ├── benchmark_runner.py
│   │   └── metrics_plotter.py
│   ├── marl/                           # [F3] Bonus 2: PettingZoo MARL
│   │   ├── __init__.py
│   │   ├── pettingzoo_env.py
│   │   ├── cooling_agent.py
│   │   ├── marl_trainer.py
│   │   └── marl_benchmark.py
│   ├── hrl/                            # [F4] Bonus 5: Two-Level Semi-MDP HRL
│   │   ├── __init__.py
│   │   ├── semi_mdp_wrapper.py
│   │   ├── high_level_manager.py
│   │   ├── low_level_executor.py
│   │   └── hrl_trainer.py
│   ├── online_rl/                      # [F5] Bonus 3: Online RL & Drift Adaptation
│   │   ├── __init__.py
│   │   ├── drift_injector.py
│   │   ├── drift_detector.py
│   │   ├── online_learner.py
│   │   └── online_benchmark.py
│   ├── voice/                          # [F6] Bonus 1: Offline MFCC + GMM-HMM & TTS
│   │   ├── __init__.py
│   │   ├── mfcc_extractor.py
│   │   ├── gmm_hmm_model.py
│   │   ├── voice_listener.py
│   │   └── tts_speaker.py
│   └── gui/                            # [F6] 2D Data Center Floorplan GUI
│       ├── __init__.py
│       ├── floorplan_app.py
│       ├── heatmap_renderer.py
│       ├── hud_panel.py
│       └── agent_bridge.py
└── tests/
    ├── __init__.py
    ├── test_env.py                     # [F1]
    ├── test_tabular_ensemble.py        # [F2]
    ├── test_marl.py                    # [F3]
    ├── test_hrl.py                     # [F4]
    ├── test_online_rl.py               # [F5]
    └── test_voice_gui.py               # [F6]
```

---

## Environment Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Testing & Verification

All modules are verified with `pytest`:

```bash
# Run full test suite
pytest tests/

# Run individual feature tests
pytest tests/test_env.py
pytest tests/test_tabular_ensemble.py
pytest tests/test_marl.py
pytest tests/test_hrl.py
pytest tests/test_online_rl.py
pytest tests/test_voice_gui.py
```

For cross-team contracts, data schemas, and integration milestones, see [INTEGRATION.md](INTEGRATION.md). For per-member deliverables and acceptance criteria, see [TASKS.md](TASKS.md).
