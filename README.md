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

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Inter, -apple-system, Segoe UI, sans-serif', 'lineColor': '#64748B', 'edgeLabelBackground': '#F8FAFC', 'tertiaryColor': '#F8FAFC'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 28, 'rankSpacing': 42, 'padding': 14}}}%%
flowchart TB
    DATA("Alibaba GPU Cluster Traces<br/>data/raw -> data/processed")

    ENV("[F1] ThermalEnv & Physics<br/>RC Dynamics · CRAC Cooling · Adaptive")

    F2("[F2] Tabular RL & Ensemble<br/>Q-Learning · SARSA · Voting")
    F3("[F3] PettingZoo MARL<br/>Decentralized Cooling")
    F4("[F4] Semi-MDP HRL<br/>Manager & Executor")
    F5("[F5] Online RL & Drift<br/>Detection & Adaptation")

    CONTRACT(["src/interfaces/agent_contract.py"])

    GUI("[F6] 2D Floorplan GUI & Voice<br/>Pygame Heatmap & HUD · Offline Voice & TTS")

    DATA --> ENV
    ENV --> F2 & F3 & F4 & F5
    F2 & F3 & F4 & F5 --> CONTRACT
    CONTRACT --> GUI

    classDef neutral fill:#F1F5F9,stroke:#94A3B8,stroke-width:1.5px,color:#334155
    classDef cold fill:#EBF4FA,stroke:#6B9AC4,stroke-width:1.5px,color:#1E3A5F
    classDef deepCold fill:#E2EDF5,stroke:#4A7BA7,stroke-width:1.5px,color:#1B365D
    classDef focus fill:#FDF3E7,stroke:#D97706,stroke-width:2.5px,color:#7C2D12

    class DATA,CONTRACT neutral
    class ENV focus
    class F2,F3,F4,F5 cold
    class GUI deepCold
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

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Inter, -apple-system, Segoe UI, sans-serif', 'lineColor': '#64748B', 'edgeLabelBackground': '#F8FAFC', 'tertiaryColor': '#F8FAFC'}, 'flowchart': {'curve': 'basis', 'nodeSpacing': 26, 'rankSpacing': 42, 'padding': 14}}}%%
flowchart TB
    ROOT("ThermalGPU/")

    DOCS("Entry, Docs & Tests<br/>app.py · README · TASKS · tests/")
    CONTRACTS("src/interfaces/ [SHARED]<br/>env_contract.py · agent_contract.py")
    ARTIFACTS("Runtime Artifacts<br/>data/ · models/ · results/")

    P1("src/data/ & src/env/<br/>[F1] Traces · Physics · Env")
    P2("src/agents/ & src/eval/<br/>[F2] Tabular · Ensemble · Eval")
    P3("src/marl/ · hrl/ · online_rl/<br/>[F3] MARL · [F4] HRL · [F5] Online")
    P4("src/voice/ & src/gui/<br/>[F6] Voice & 2D Floorplan")

    ROOT --> DOCS & CONTRACTS & ARTIFACTS
    CONTRACTS --> P1 & P2 & P3 & P4

    classDef neutral fill:#F1F5F9,stroke:#94A3B8,stroke-width:1.5px,color:#334155
    classDef cold fill:#EBF4FA,stroke:#6B9AC4,stroke-width:1.5px,color:#1E3A5F
    classDef deepCold fill:#E2EDF5,stroke:#4A7BA7,stroke-width:1.5px,color:#1B365D
    classDef focus fill:#FDF3E7,stroke:#D97706,stroke-width:2.5px,color:#7C2D12

    class ROOT deepCold
    class DOCS,ARTIFACTS neutral
    class CONTRACTS focus
    class P1,P2,P3 cold
    class P4 deepCold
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

---

## Feature 1 delivered: data pipeline & thermal environment

F1 is merged and usable by F2-F6:

| Module | Contents |
| :--- | :--- |
| `src/data/alibaba_preprocessor.py` | Download + parse the Alibaba PAI GPU trace |
| `src/data/trace_loader.py` | Clean, cache, time-split into episode job streams |
| `src/env/physics_model.py` | RC thermal physics for GPUs / racks / data center |
| `src/env/thermal_env.py` | `ThermalGPUEnv` (Gymnasium), discrete state for tabular RL |
| `src/env/adaptive_controller.py` | Mid-episode heat waves, cooling failures, load spikes |
| `src/config.py` | YAML config, seeding, `StepLogger` |
| `src/baselines.py` | Random / round-robin / coolest-first baselines + `evaluate()` |

Full API reference, reward definition and baselines table: **[docs/F1_API.md](docs/F1_API.md)**.

```python
from src.config import make_env

env, cfg = make_env("configs/default.yaml")
obs, info = env.reset(seed=cfg["seed"])
```

`info` from `reset()` / `step()` carries the keys required by
[INTEGRATION.md](INTEGRATION.md) section 1.1 — `rack_temps`, `rack_utils`,
`cooling_power_kw`, `compute_power_kw`, `queue_length`, `sla_violations`, `pue`,
`step_index` — plus the richer F1 telemetry (`reward_terms`, `racks`,
`conditions`, `discrete_state`, ...). Run `python -m pytest -q` to verify (110 tests).
