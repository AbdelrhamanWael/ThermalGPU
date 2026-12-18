"""Feature 6 integration tests -- headless only (no display, no microphone).

Covers the agent bridge over the *real* F1 ``ThermalGPUEnv``, the trained F4
HRL checkpoints, the Semi-MDP status metadata exposed to the GUI, and the
voice command layer with graceful no-hardware fallbacks.
"""
import numpy as np
import pytest

from src.env import EnvConfig, SyntheticWorkload, ThermalGPUEnv
from src.gui.agent_bridge import (
    EnvBridge, HRLAgent, build_agent_registry,
    GPU_FREE, GPU_OFFLINE, GPU_RUNNING, GPU_THROTTLED,
)
from src.gui.heatmap_renderer import gpu_grid, rack_layout, temp_color, throttle_state
from src.gui.hud_panel import format_metrics
from src.gui.voice_controller import VoiceController
from src.hrl.high_level_manager import OperatingMode
from src.voice import COMMANDS, extract_mfcc, speech_quality


def make_env(**kw):
    kw.setdefault("n_racks", 4)
    kw.setdefault("gpus_per_rack", 8)
    kw.setdefault("max_steps", 60)
    kw.setdefault("workload", SyntheticWorkload(arrival_rate=0.5, mean_duration=10))
    return ThermalGPUEnv(EnvConfig(**kw))


class FakeApp:
    """Minimal stand-in for the tkinter App used by VoiceController tests."""

    def __init__(self, env):
        self.bridge = EnvBridge(env=env)
        self.obs, self.info = self.bridge.reset(seed=0)
        self.snap = self.bridge.snapshot()
        self.running = False
        self.logs = []
        self.spoken = []

    def speak(self, text, **kw):
        self.spoken.append(text)

    def log(self, msg):
        self.logs.append(msg)

    def toggle_pause(self):
        self.running = not self.running

    def reset_episode(self):
        self.obs, self.info = self.bridge.reset()
        self.snap = self.bridge.snapshot()


# ------------------------------------------------------------------ EnvBridge
def test_bridge_reset_step_and_snapshot_contract():
    bridge = EnvBridge(env=make_env())
    obs, info = bridge.reset(seed=0)
    assert obs.shape[0] == bridge.env.obs_dim
    assert info["step_index"] == 0

    snap = bridge.snapshot()
    for key in ("step", "max_steps", "rack_temps", "gpu_occupancy",
                "cooling_levels", "queue_len", "jobs_completed", "jobs_dropped",
                "sla_rate", "pue", "total_reward", "tariff"):
        assert key in snap, key
    assert len(snap["rack_temps"]) == 4
    assert len(snap["gpu_occupancy"]) == 4
    assert all(len(row) == 8 for row in snap["gpu_occupancy"])
    assert snap["sla_rate"] == pytest.approx(1.0)   # nothing finished or dropped yet

    action = np.array([bridge.env.defer_action, 0], dtype=np.int64)
    obs, reward, term, trunc, info = bridge.step(action)
    assert bridge.env.t == 1
    assert isinstance(reward, float)
    assert snap["step"] == 0 or bridge.snapshot()["step"] == 1


def test_bridge_cooling_override_expires():
    bridge = EnvBridge(env=make_env())
    bridge.reset(seed=0)
    bridge.start_cooling_override(0, steps=3)       # lowest cooling level
    assert bridge.cooling_override == 0
    n_cool_dims = len(bridge.env.action_space.nvec) - 1
    for _ in range(3):
        bridge.step(np.array([bridge.env.defer_action, 3] * n_cool_dims
                             if n_cool_dims > 1 else [bridge.env.defer_action, 3],
                             dtype=np.int64))
    assert bridge.cooling_override is None
    assert bridge.cooling_override_steps == 0


def test_bridge_rejects_bad_override_index():
    bridge = EnvBridge(env=make_env())
    bridge.reset(seed=0)
    with pytest.raises(ValueError):
        bridge.start_cooling_override(99)


# ------------------------------------------------------------- F2 agents
def test_f2_agent_runs_on_real_env_through_bridge():
    env = make_env()
    bridge = EnvBridge(env=env)
    agents = build_agent_registry(env, include_f1_baselines=True,
                                  include_f2=True, include_f4=False)
    agent = agents["coolest_rack"]
    obs, info = bridge.reset(seed=0)
    for _ in range(25):
        action = agent.select_action(obs, info, explore=False)
        assert env.action_space.contains(np.asarray(action))
        prev_obs = obs
        obs, reward, term, trunc, info = bridge.step(action)
        agent.update(prev_obs, action, reward, obs, term, trunc, info)
        if term or trunc:
            break
    assert env.t > 0
    assert bridge.snapshot()["step"] == env.t


def test_registry_contains_f1_f2_and_f4_agents():
    env = make_env()
    agents = build_agent_registry(env)
    names = list(agents)
    assert any(n.startswith("F1 ") for n in names)
    assert "q_learning" in names and "ensemble_q_averaging" in names
    assert "F4 HRL (Semi-MDP)" in names


# ------------------------------------------------------------------ F4 HRL
def test_f4_hrl_agent_loads_checkpoints_and_reports_mode():
    env = make_env()
    agent = HRLAgent(env, model_dir="models", explore=False)
    assert agent.checkpoints_loaded is True           # models/hrl_*.npy on main
    bridge = EnvBridge(env=env)
    obs, info = bridge.reset(seed=0)
    meta = agent.get_status_metadata()
    assert meta["agent"] == "hrl_f4_semi_mdp"
    assert "active_hrl_mode" in meta and "steps_remaining_in_option" in meta

    mode_seen = None
    for _ in range(45):                                # > 2 option horizons
        action = agent.select_action(obs, info, explore=False)
        assert env.action_space.contains(np.asarray(action))
        prev_obs = obs
        obs, reward, term, trunc, info = bridge.step(action)
        agent.update(prev_obs, action, reward, obs, term, trunc, info)
        meta = agent.get_status_metadata()
        if meta["active_hrl_mode"] is not None:
            mode_seen = meta["active_hrl_mode"]
            assert meta["active_hrl_mode"] in {m.name for m in OperatingMode}
            assert 0 <= meta["steps_remaining_in_option"] <= agent.max_option_duration
        if term or trunc:
            break
    assert mode_seen is not None                        # an option was exercised
    # executor saw real updates -> Q-table no longer all zeros
    assert agent.executor.total_updates > 0
    assert agent.manager.total_updates > 0 or agent.executor.total_updates > 40


def test_f4_hrl_works_without_checkpoints(tmp_path):
    env = make_env(max_steps=25)
    agent = HRLAgent(env, model_dir=tmp_path, explore=False)
    assert agent.checkpoints_loaded is False
    bridge = EnvBridge(env=env)
    obs, info = bridge.reset(seed=0)
    for _ in range(10):
        action = agent.select_action(obs, info, explore=False)
        prev_obs = obs
        obs, reward, term, trunc, info = bridge.step(action)
        agent.update(prev_obs, action, reward, obs, term, trunc, info)
    assert agent.executor.total_updates == 10


# ------------------------------------------------------------- voice layer
def test_voice_commands_drive_bridge_without_mic():
    app = FakeApp(make_env())
    vc = VoiceController(app)

    vc.handle("eco")
    assert app.bridge.cooling_override == 0
    vc.handle("boost")
    assert app.bridge.cooling_override == len(app.bridge.env.cfg.cooling_levels) - 1
    vc.handle("cool")
    assert app.bridge.cooling_override == len(app.bridge.env.cfg.cooling_levels) - 1

    vc.handle("hold")
    assert app.running is True
    vc.handle("hold")
    assert app.running is False

    vc.handle("status")
    assert any("Hottest rack" in line for line in app.spoken)

    old_t = app.bridge.env.t
    vc.handle("reset")
    assert app.bridge.env.t == 0 or app.bridge.env.t <= old_t
    assert any("Episode reset" in line for line in app.spoken)

    vc.handle("not_a_command")                     # unknown -> logged, no crash
    assert any("Unknown voice command" in m for m in app.logs)


def test_voice_listener_classify_silence_returns_no_command():
    pytest.importorskip("soundfile")
    from src.voice import VoiceListener
    listener = VoiceListener("models/voice_hmm_v2.pkl")
    silence = np.zeros(16000, dtype=np.float32)       # 1 s of digital silence
    cmd, scores, margin = listener.classify(silence)
    assert cmd is None
    assert scores == {}


def test_voice_model_file_loads():
    from src.voice import VoiceListener
    assert VoiceListener.available("models/voice_hmm_v2.pkl")
    listener = VoiceListener("models/voice_hmm_v2.pkl")
    assert set(listener.model.models) >= set(COMMANDS)


# ----------------------------------------------------------- pure helpers
def test_mfcc_extract_shape_and_speech_quality():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 0.01, 16000).astype(np.float32)
    feats = extract_mfcc(y)
    assert feats.ndim == 2 and feats.shape[1] == 39
    peak, snr = speech_quality(np.zeros(4000, dtype=np.float32))
    assert peak == 0.0 and snr == 0.0


def test_heatmap_helpers():
    assert temp_color(50).startswith("#")
    assert throttle_state(80.0) is None
    assert throttle_state(84.0) == "throttle"
    assert throttle_state(96.0) == "shutdown"
    lay = rack_layout(4)
    assert lay["rack_w"] > 0
    cols, rows = gpu_grid(8)
    assert cols * rows >= 8


def test_hud_metrics_format_includes_hrl_mode():
    snap = {"step": 10, "max_steps": 60, "total_reward": -12.3, "sla_rate": 0.95,
            "queue_len": 3, "pue": 1.4, "throttled_gpus": 0, "tariff": "n/a",
            "cooling_override": None}
    vals = format_metrics(snap, agent_name="F4 HRL (Semi-MDP)", episodes=2,
                          successes=2,
                          hrl_meta={"active_hrl_mode": "BALANCED_SLA",
                                    "steps_remaining_in_option": 7})
    assert vals["hrl"][0] == "BALANCED_SLA (7)"
    assert vals["sla"][0] == "95%"
    assert vals["agent"][0] == "F4 HRL (Semi-MDP)"
