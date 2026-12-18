# F1 — Data pipeline, thermal physics & Gymnasium environment

*Reference for Features 2-6. The API below is frozen: talk to the F1
owner before changing any signature or `info` key.*

Thermal-aware GPU data center simulator and reinforcement-learning environment.
An agent places incoming jobs on GPUs and sets rack cooling, trading off
energy, overheating (throttling and hard shutdowns) and job waiting time.
Workloads come from the Alibaba PAI GPU trace or a synthetic generator, and
conditions can change mid-episode (heat waves, cooling failures, load spikes).

## Install

```bash
pip install -r requirements.txt
python -m pytest -q
```

Python 3.11+. Optional: `pip install pyarrow` to cache the trace as Parquet.

## Quick start

```python
from src.env import ThermalGPUEnv, EnvConfig

env = ThermalGPUEnv(EnvConfig())
obs, info = env.reset(seed=0)
done = False
while not done:
    action = env.action_space.sample()          # your agent here
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
print(info["jobs_completed"], info["total_energy_kwh"], info["total_violations"])
```

From a config file (recommended, so runs are reproducible):

```python
from src.config import make_env

env, cfg = make_env("configs/default.yaml")     # or trace.yaml / adaptive.yaml
obs, info = env.reset(seed=cfg["seed"])
```

## Environment API

The API is **frozen**: Features 2–6 build on it. Talk to the Feature 1 owner
before changing it.

### Action: `MultiDiscrete([n_targets + 1, n_cooling, ...])`

| Index | Meaning |
|---|---|
| `a[0]` | Where to place the job at the head of the queue. `placement="rack"` (default): `0..n_racks-1` puts it on the coolest free GPU in that rack. `placement="gpu"`: `0..n_gpus-1` puts it on that GPU. The last value (`env.defer_action`) leaves it queued. |
| `a[1:]` | Cooling level index into `cooling_levels` (default `0.25, 0.5, 0.75, 1.0`). One value for the whole room, or one per rack with `per_rack_cooling: true`. |

Placing on a full or offline target is an **invalid action**: the job stays
queued and a small penalty applies. Out-of-range actions raise `ValueError`.

Tabular agents can use a single integer action instead:
`env.n_flat_actions`, `env.flat_to_action(i)`, `env.action_to_flat(a)`.

### Observation: `Box(0, 1, (obs_dim,), float32)`

`env.obs_layout` maps each name to its slice or index:

| Name | Size | Value |
|---|---|---|
| `gpu_temp` | n_gpus | (T − ambient) / (t_max − ambient) |
| `gpu_util` | n_gpus | requested utilization of the running job |
| `gpu_status` | n_gpus | 0 ok, 0.5 throttled, 1 offline |
| `rack_cooling` | n_racks | current cooling level |
| `queue_len` | 1 | jobs waiting / 50 |
| `head_duration`, `head_util` | 1 each | next job's length / 240 steps, its utilization |
| `ambient` | 1 | room temperature / 50 °C |
| `time` | 1 | step / max_steps |

### Discrete state (for tabular RL)

`env.discrete_state()` returns a tuple; `env.discrete_state_index()` returns
an int in `[0, env.n_discrete_states)`. Each rack contributes its max-temp
bin (`<60, <75, <83, ≥83 °C`) and load bin (`empty, ≤50%, <100%, full`),
followed by a queue bin (`0, 1–2, 3–5, 6+`) and the current cooling index or
indices. The bin edges are set in `EnvConfig`.

`StateDiscretizer` (`src/env/state_discretizer.py`) is the tabular wrapper
for F2/F4/F5. It only calls the env methods above, so it always agrees with
them:

```python
from src.env import StateDiscretizer

disc = StateDiscretizer(env)
q = defaultdict(lambda: np.zeros(env.n_flat_actions))   # from collections
s = disc.index()        # == env.discrete_state_index(), in [0, disc.n_states)
code = disc.encode()    # == env.discrete_state()
```

`disc.sizes` is `env.discrete_state_sizes`, and the module-level
`discretize(env)` returns the index. The default config has 1,048,576
states (16 temp/load combinations per rack for 4 racks, × 4 queue bins × 4
cooling levels), most of them never visited, so keep the Q-table in a dict
as above, or use a coarser `EnvConfig` (fewer racks or bins) for a dense
array.

### CompactStateDiscretizer (768 states)

`CompactStateDiscretizer` (in `src/env/state_discretizer.py`) aggregates
`env.discrete_state()` into five components. `env.discrete_state()` itself is
unchanged.

| Component | Values | From `discrete_state()` |
|---|---|---|
| `hot` | 0–3 | max rack temp bin, clamped to 0–3 |
| `load` | 0–3 | round(mean of the rack load bins), clamped |
| `queue` | 0–3 | queue bin, clamped |
| `cooling` | 0–3 | round(mean of the cooling indices), clamped |
| `zone` | 0–2 | 2 if several racks share the hottest bin or it is 0; else 0 if that rack is in the first half (`< max(1, n_racks // 2)`), 1 otherwise |

`index = (((hot·4 + load)·4 + queue)·4 + cooling)·3 + zone`, so `SIZES = (4, 4, 4, 4, 3)`
and `N_STATES = 768`. `round` is Python's (halves go to the even number).

```python
from src.env.state_discretizer import CompactStateDiscretizer

c = CompactStateDiscretizer.from_env(env)   # uses env.cfg.n_racks
s = c.encode()                             # current state -> int in [0, 768)
c.components()                             # (hot, load, queue, cooling, zone)
c.decode(s)                                # same tuple, from the index
c.encode(some_discrete_state_tuple)        # any saved tuple (length 2n+2 or 3n+1)
```

It mirrors F4's encoding (`SemiMDPWrapper.encode_discrete_state`) exactly, and
F4 can import it instead of keeping its own `NUM_STATES = 3072` in
`src/hrl/low_level_executor.py`. The five components span indices 0–767; F4's
table is allocated at 3,072 rows (`CompactStateDiscretizer.F4_TABLE_SIZE`),
so the upper three quarters are never visited, and an existing checkpoint can
be sliced with `q[:, :768]`.

### Reward

```
reward = −( energy_kWh·w_energy + throttled_GPUs·w_throttle + violations·w_violation
          + queued_jobs·w_wait + dropped_jobs·w_drop + invalid·w_invalid )
         + completed_jobs·w_complete
```

The weights are in `RewardWeights` (or the `reward:` section of the config).
Each term for the current step is in `info["reward_terms"]`.

**Optional tariff (off by default).** `EnvConfig(tariff=TariffConfig(...))`
or a top-level `tariff:` config section makes energy cost more at peak
times: the energy term of the step taken at time `t` is multiplied by
`peak_multiplier` when `t % cycle_steps < peak_steps`. `info` reports the rate
used (`tariff_multiplier`) and the next action's rate
(`next_tariff_multiplier`), so reward and info always agree. Nothing else
changes; `total_energy_kwh` still counts kWh. With the default
`peak_multiplier: 1.0` there is no peak and rewards are bit-identical to
before. Example (commented out in `configs/adaptive.yaml`):

```yaml
tariff:
  peak_multiplier: 2.2   # >= 1.0
  peak_steps: 40
  cycle_steps: 80
```

### Episode end

* `truncated` once `max_steps` is reached (default 1440 = one day at 60 s steps).
* `terminated` when the workload has no more jobs and none are queued or running
  (trace replay only).

### `info`

Every `reset()` and `step()` returns these 8 team contract keys
(INTEGRATION.md 1.1, `REQUIRED_INFO_KEYS` in `src/interfaces/env_contract.py`):

| Key | Type | Value |
|---|---|---|
| `rack_temps` | `np.ndarray (n_racks,)` | hottest GPU in each rack, °C |
| `rack_utils` | `np.ndarray (n_racks,)` | mean GPU utilization per rack, 0–1 |
| `cooling_power_kw` | `float` | cooling power during the last step (after `reset()`: at the initial cooling level) |
| `compute_power_kw` | `float` | GPU power during the last step (0.0 after `reset()`) |
| `queue_length` | `int` | jobs waiting |
| `sla_violations` | `int` | GPUs that hit `t_max` during the last step |
| `pue` | `float` | episode PUE so far |
| `step_index` | `int` | steps taken in this episode (same as `t`) |

Also: `t`, `reward_terms`, `invalid_action`, `queue_len`, `running`,
`jobs_completed`, `jobs_dropped`, `jobs_preempted`, `mean_wait`,
`total_energy_kwh`, `total_violations` (episode total), `stats` (the physics
`StepStats` for this step), `conditions` (ambient temperature, cooling
efficiency, maintenance GPUs, active events), `racks` (one `rack_view` per
rack), `discrete_state`, and the tariff keys: `tariff_multiplier` /
`tariff_is_peak` (the rate this step's energy was billed at; 1.0 / `False`
after `reset()` and while the tariff is off) and `next_tariff_multiplier`
(the rate at the new `t`, i.e. what the next action will pay).

### `get_state_snapshot()`

`env.get_state_snapshot()` returns a `StateSnapshot` dict (see
`src/interfaces/env_contract.py`) with the full continuous state, for the
GUI, MARL and drift detection. It changes nothing and can be called at any
time:

`step_index`, `t`, `max_steps`, `ambient_temp`, `rack_temps`,
`rack_inlet_temps`, `rack_cooling_levels`, `rack_utils`, `free_gpus`,
`throttled_gpus`, `offline_gpus` (room totals), `cooling_power_kw`,
`compute_power_kw`, `pue`, `queue_length`, `running_jobs`, `jobs_completed`,
`total_violations`, `sla_violations`, `conditions`, `discrete_state`,
`tariff_multiplier`, `tariff_is_peak`, `next_tariff_multiplier`.

Every key that is also in `info` holds the same value as the `info` from the
last `reset()`/`step()`, power and `sla_violations` included (last step,
not instantaneous).

### `get_render_state()` (GUI)

`env.get_render_state()` is `get_state_snapshot()` plus a few ready-to-draw
values. Read-only, like the snapshot:

| Key | Value |
|---|---|
| `rack_gpu_grid` | per rack, one 0/1 per GPU: 1 = free, 0 = busy, offline or in maintenance |
| `rack_faults` | per rack, `True` when every GPU in it has tripped offline |
| `zone_airflow` | two floats: mean `cooling_level × cooling_efficiency` of the first and second half of the racks |
| `tariff_is_peak` | `False` (no tariff yet) |
| `sla_success_rate` | **a proxy, not a real SLA metric**: completed / arrived jobs so far (0.0 when none have arrived). Queued and running jobs count against it, and jobs have no deadlines. |
| `throttled_racks` | racks with at least one throttled GPU |
| `active_hrl_mode` | always `None` here; an HRL wrapper can fill it in |
| `drift_active` | an adaptive event is active at `env.t`, or drift injected with `inject_drift` is in force (a non-zero ambient offset, an efficiency below 1, or a spike rate above 0) |

### `inject_drift(config)` (drift experiments)

Applies drift immediately; it lasts until the next `reset()`. Unknown keys
or bad values raise `ValueError` and nothing is applied.

| Key | Effect |
|---|---|
| `ambient_offset` (or `ambient_heatwave`) | room = configured `thermal.ambient_temp` + delta, via `set_ambient`. Not cumulative: injecting +5 twice gives +5. Adaptive day/night and `ambient_shift` still add on top. |
| `rack_fault` | rack index; its cooling efficiency becomes 0.45 |
| `cooling_efficiency` | one float for every rack, or one per rack (0–1) |
| `load_spike_rate` | extra jobs per step, added to any adaptive `load_spike`. Spike jobs last 20 steps on average (`AdaptiveConfig.spike_mean_duration`; this default is used when `cfg.adaptive` is None). |

```python
env.inject_drift({"ambient_offset": 8.0, "rack_fault": 2})
```

Injected efficiencies replace the adaptive scheduler's value for that rack.
Without any call to `inject_drift`, the env behaves exactly as before.

### Contracts (`src/interfaces/`)

`ThermalEnvContract` (env_contract.py) is a runtime-checkable Protocol that
`ThermalGPUEnv` satisfies: `isinstance(env, ThermalEnvContract)`. Wrappers
should satisfy it too. `AgentContract` (agent_contract.py) is what F2–F5
agents implement (`select_action`, `update`, `save`, `load`,
`get_metadata`). To benchmark a baseline through it, wrap it:
`as_agent(CoolestFirstPolicy(), env)`; the policy itself is unchanged.

### Hooks for each feature

| Feature | What to use |
|---|---|
| F2 Tabular RL | `discrete_state_index()`, `n_discrete_states`, `flat_to_action()`, `src.baselines` |
| F3 MARL | `per_rack_cooling: true`, `env.rack_view(rack_id)`, `info["racks"]` |
| F4 HRL | `env.apply_cooling(idx)` and `env.place_job(target)` can be called separately, then `env.advance()`. `step()` is just those three calls. |
| F5 Online RL / drift | `env.inject_drift({...})`, `env.set_ambient(T)`, `info["conditions"]`, the `adaptive:` config. Cooling efficiency is deliberately hidden from the observation, so agents must detect a failure from temperatures. |
| F6 GUI | `env.get_render_state()` or `env.get_state_snapshot()` for a ready-made state dict, or `env.dc` (racks and GPUs with live temperatures) for anything else; `StepLogger` CSV, `info["racks"]` |

## Physics (src/env/physics_model.py)

Each GPU is a lumped thermal mass, integrated exactly so the model stays
stable at any `dt`:

```
C·dT/dt = P(util) − (k_passive + k_cooling·cooling)·(T − T_inlet)
P(util) = P_idle + (P_max − P_idle)·util
```

* At 83 °C a GPU throttles: it runs at half speed (a running job progresses
  half as fast) until it cools below 78 °C.
* At 95 °C it trips offline: its job is dropped and re-queued (penalized), and
  the GPU stays offline until it cools down.
* Rack cooling power = `cooling_max_power · level³` (fan law). Some hot air
  recirculates into the rack's inlet. Energy and PUE are tracked.

All constants are in `ThermalParams` / the `thermal:` config section.

## Alibaba trace (Tasks 1.3–1.5)

```bash
python scripts/download_trace.py --check     # -> data/raw/pai_{task,job}_table.csv
```

Raw data and caches live in `data/raw/` and `data/cache/` and are git-ignored.
**Do not commit them.**

How the trace is turned into simulator jobs:
1. **Parse** (`src.data.parse_trace`): task rows are grouped into one
   row per job. GPU = Σ plan_gpu·inst_num / 100, CPU and memory likewise. The
   submit time comes from the job table. Rows with missing times, zero or
   negative duration, or negative requests are dropped and counted in a
   `ParseReport`.
2. **Preprocess** (`preprocess`): keep GPU jobs, convert to steps, cap requests
   at the cluster size, optionally compress time (`time_scale`).
3. **Split** (`time_split`): by submit time, so every test job comes after
   every train job (no leakage).
4. **Cache** (`load_jobs`): the cache is rebuilt automatically when the raw
   files or the options change.
5. **Replay** (`TraceWorkload`): fractional requests (0.5 GPU) become one job
   at 50% utilization, and multi-GPU jobs are split into single-GPU jobs (gang
   scheduling is not modelled). `keep_prob` thins the real ~6,500-GPU cluster's
   jobs down to ours, and `random_start` + `window` give each episode a
   different slice of the trace.

What the real trace looks like: 1.26M task rows become 759k jobs over about
63 days. Rows with no end time (tasks still running when the trace was
captured) are dropped. Keeping GPU jobs up to a day long leaves 714k jobs,
with a median length of ~10 min and a median request of 1 GPU (99th
percentile: 30 GPUs).

`keep_prob` tuning (32 GPUs, coolest-first, 6 random training days):

| keep_prob | Avg busy | Avg wait | Final queue | Return |
|---|---|---|---|---|
| 0.005 | 22% | 4 steps | 2.5 | −154 |
| 0.008 | 36% | 9 | 5.3 | −207 |
| **0.010** (default) | **45%** | **14** | **9.5** | **−247** |
| 0.011 | 48% | 20 | 13.5 | −275 |
| 0.013 | 59% | 47 | 17.0 | −414 |

Waits rise sharply above ~0.011, because bursts of large multi-GPU jobs
pile up. With 0.010 a random policy scores −544, so smart placement and
cooling clearly pay off.

Trace: [alibaba/clusterdata cluster-trace-gpu-v2020](https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020).
Please cite Weng et al., *MLaaS in the Wild*, NSDI '22.

## Adaptive environment (Task 1.6, Bonus 4)

Add an `adaptive:` section (see `configs/adaptive.yaml`) or pass `EnvConfig(adaptive=AdaptiveConfig(...))`:

| Event | Effect |
|---|---|
| `ambient_shift` | room temperature += magnitude °C |
| `cooling_failure` | a rack (or every rack) loses `magnitude` (0–1) of its cooling effectiveness; power is still drawn |
| `load_spike` | `magnitude` extra jobs per step |
| `gpu_offline` | a GPU goes into maintenance; its job is preempted (no drop penalty) |

There is also a day/night ambient cycle (`day_night_amplitude`), random events
whose rate and size scale with `difficulty` (0–1), and a curriculum preset
`AdaptiveConfig.curriculum(d)`. Events are drawn at `reset(seed)`, so a seed
always gives the same scenario. With no events, the environment is
bit-identical to the static one.

## Logging (Task 1.7)

Set `logging: {csv_path: runs/x.csv}` in the config, or wrap the env yourself:
`StepLogger(env, "runs/x.csv")`. It writes one row per step with the reward
terms, temperatures, energy, PUE, queue and cooling levels.
`src.config.seed_everything(seed)` seeds Python, NumPy (and torch if
installed).

## Baselines (Task 1.8)

```bash
python scripts/run_baselines.py --config configs/default.yaml --seeds 0 1 2
```

`RandomPolicy`, `RoundRobinPolicy`, `CoolestFirstPolicy` (cooling either
fixed or reactive to the hottest GPU). All share the `policy(env) -> action`
interface, and `evaluate(env, policy, seeds)` averages the metrics. Default
config, seeds 0–1:

| Policy | Return | Jobs done | Throttle GPU-steps | kWh | PUE |
|---|---|---|---|---|---|
| random | −218.7 | 682 | 1312 | 196.8 | 1.42 |
| round_robin | −147.5 | 684 | 0 | 204.9 | 1.48 |
| coolest_first | **−147.3** | 684 | 0 | 204.8 | 1.48 |
| coolest_first, max cooling | −225.4 | 684 | 0 | 282.9 | 2.04 |

RL agents should beat **−147** by adjusting cooling to the load.

## Layout (F1 files inside the team repository)

```
src/data/
  alibaba_preprocessor.py   trace download + parsing      (Task 1.3)
  trace_loader.py           preprocessing, split, cache   (Task 1.4)
src/env/
  physics_model.py          GPU / Rack / DataCenter RC physics (Task 1.1)
  thermal_env.py            ThermalGPUEnv (Gymnasium)          (Task 1.2)
  state_discretizer.py      StateDiscretizer for tabular RL
  workload.py               Job, SyntheticWorkload, TraceWorkload
  adaptive_controller.py    mid-episode events (Bonus 4)       (Task 1.6)
src/config.py               YAML config, seeding, StepLogger
src/baselines.py            baseline policies + evaluate()
configs/                    default.yaml, trace.yaml, adaptive.yaml
scripts/                    download_trace.py, run_baselines.py, make_sample_trace.py
tests/                      pytest suite (tests/data has a made-up trace sample)
```

Import paths are absolute from the repository root, e.g.
`from src.env import ThermalGPUEnv, EnvConfig` and
`from src.data import parse_trace, load_jobs`.
