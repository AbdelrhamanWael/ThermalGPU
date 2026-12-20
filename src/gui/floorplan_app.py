"""ThermalGPU 2D Data Center Floorplan GUI (tkinter, CPU only).

Drives the *official* F1 ``ThermalGPUEnv`` through ``EnvBridge`` and any
``AgentContract``-compatible agent (F1 baselines, F2 tabular/ensembles, F4 HRL)
selected from the dropdown. Voice commands (``cool``, ``eco``, ``boost``,
``hold``, ``status``, ``reset``) map to cooling overrides and GUI controls;
when no microphone/model is available the on-screen buttons still work.

Run:  python app.py        (from the repository root)
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from tkinter import ttk
from dataclasses import replace
from typing import Any, Mapping, Optional

from src.env import AdaptiveConfig, EnvConfig, Event, ThermalGPUEnv
from src.env.auto_difficulty import AutoDifficultyConfig, AutoDifficultyController
from src.gui.agent_bridge import EnvBridge, build_agent_registry
from src.gui.heatmap_renderer import (
    GPU_COLORS, GPU_RUNNING, GPU_THROTTLED, GPU_OFFLINE,
    gpu_grid, rack_layout, temp_color, throttle_state,
)
from src.gui.hud_panel import METRICS, format_metrics
from src.gui.voice_controller import HELP, VoiceController
from src.voice import COMMANDS, DEFAULT_MODEL_PATH

BG, PANEL, TXT = "#12151c", "#1c212b", "#e6e9ef"
LISTEN_SECONDS = 3.0
THERMAL_ALERT_COOLDOWN_SECONDS = 30.0

ENV_PRESETS: dict[str, Optional[AdaptiveConfig]] = {
    "Static": None,
    "Adaptive (Random)": AdaptiveConfig(
        day_night_amplitude=6.0,
        random_events=True,
        difficulty=0.5,
        base_event_rate=0.015,
    ),
    "Adaptive (Fault)": AdaptiveConfig(
        day_night_amplitude=6.0,
        random_events=False,
        events=(Event(type="cooling_failure", start=40, duration=320, magnitude=0.55, target=2),),
    ),
    "Auto-Difficulty": AdaptiveConfig(
        day_night_amplitude=6.0,
        random_events=True,
        difficulty=0.30,
        base_event_rate=0.015,
    ),
}


class App(tk.Tk):
    def __init__(self, bridge: Optional[EnvBridge] = None,
                 agents: Optional[Mapping[str, Any]] = None,
                 voice_model: str = DEFAULT_MODEL_PATH,
                 seed: Optional[int] = None,
                 env_preset: str = "Static") -> None:
        super().__init__()
        self.title("ThermalGPU - Data Center Floorplan")
        self.configure(bg=BG)
        self.bridge = bridge or EnvBridge(seed=seed)
        self._base_cfg: EnvConfig = self.bridge.env.cfg
        self._initial_env_preset = env_preset if env_preset in ENV_PRESETS else "Static"
        self._auto_diff: Optional[AutoDifficultyController] = (
            AutoDifficultyController(AutoDifficultyConfig(initial_difficulty=0.30, window_size=2))
            if self._initial_env_preset == "Auto-Difficulty"
            else None
        )
        env = self.bridge.env
        self.agents = dict(agents) if agents is not None else build_agent_registry(env)
        if not self.agents:
            raise ValueError("agent registry is empty")
        self.speaker = self._make_speaker()
        self.vc = VoiceController(self)
        self.listener = None
        try:
            from src.voice import VoiceListener
            if VoiceListener.available(voice_model):
                # VoiceListener prints the resolved checkpoint path. The default
                # is models/voice_hmm_v3.pkl (DEFAULT_MODEL_PATH), not v2.
                self.listener = VoiceListener(voice_model)
        except Exception as e:  # pragma: no cover - hardware dependent
            print(f"[voice recognizer not loaded: {e}]  -> use the command buttons")
        self.running = False
        self.listening = False
        self._tick_after_id: Optional[str] = None
        self.episodes = self.successes = 0
        self.prev_thermal_alert_racks: set[int] = set()
        self.prev_cooling_faults: set[int] = set()
        self.last_thermal_alert_time: dict[int, float] = {}
        self.pending_thermal_alert_racks: set[int] = set()
        self.prev_tariff = None
        self.obs, self.info = self.bridge.reset(seed=seed)
        self._reset_agents()
        self.snap = self.bridge.snapshot()
        self._build()
        self.draw()
        self._schedule_tick(100)

    # ------------------------------------------------------------ plumbing
    @staticmethod
    def _make_speaker():
        from src.voice import Speaker
        return Speaker()

    def _reset_agents(self) -> None:
        for agent in self.agents.values():
            reset = getattr(agent, "reset", None)
            if callable(reset):
                try:
                    reset()
                except TypeError:
                    reset(seed=None)

    def _current_agent(self):
        return self.agents[self.agent_var.get()]

    def _hrl_meta(self) -> Optional[dict]:
        agent = self._current_agent()
        fn = getattr(agent, "get_status_metadata", None)
        return fn() if callable(fn) else None

    # ------------------------------------------------------------ UI build
    def _build(self) -> None:
        top = tk.Frame(self, bg=PANEL)
        top.pack(fill="x", padx=8, pady=6)
        self.metric: dict[str, tk.Label] = {}
        for key, label in METRICS:
            f = tk.Frame(top, bg=PANEL)
            f.pack(side="left", padx=10, pady=4)
            tk.Label(f, text=label, bg=PANEL, fg="#8a93a6",
                     font=("Segoe UI", 9)).pack()
            self.metric[key] = tk.Label(f, text="-", bg=PANEL, fg=TXT,
                                        font=("Segoe UI", 13, "bold"))
            self.metric[key].pack()

        n_racks = self.bridge.env.cfg.n_racks
        lay = rack_layout(n_racks)
        self.canvas = tk.Canvas(self, width=920, height=lay["canvas_height"],
                                bg=BG, highlightthickness=0)
        self.canvas.pack(padx=8)

        ctl = tk.Frame(self, bg=BG)
        ctl.pack(fill="x", padx=8, pady=4)
        tk.Label(ctl, text="Agent:", bg=BG, fg=TXT).pack(side="left")
        self.agent_var = tk.StringVar(value=list(self.agents)[0])
        cb = ttk.Combobox(ctl, textvariable=self.agent_var, values=list(self.agents),
                          state="readonly", width=26)
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.reset_episode())
        tk.Label(ctl, text="Env:", bg=BG, fg=TXT).pack(side="left", padx=(6, 2))
        self.env_var = tk.StringVar(value=self._initial_env_preset)
        env_cb = ttk.Combobox(ctl, textvariable=self.env_var, values=list(ENV_PRESETS),
                              state="readonly", width=18)
        env_cb.pack(side="left", padx=(0, 6))
        env_cb.bind("<<ComboboxSelected>>", lambda e: self._on_env_changed())
        for txt, fn in [("Start / Pause", self.toggle_pause), ("Step", self.single_step),
                        ("Reset", self.reset_episode)]:
            ttk.Button(ctl, text=txt, command=fn).pack(side="left", padx=3)
        tk.Label(ctl, text="Speed:", bg=BG, fg=TXT).pack(side="left", padx=(14, 2))
        self.speed_display = tk.Label(ctl, text="150 ms/tick",
                                      bg=BG, fg="#8a93a6", width=13, anchor="w")
        self.speed_display.pack(side="left", padx=(2, 0))
        self.speed = tk.Scale(ctl, from_=20, to=600, orient="horizontal", length=120,
                              bg=BG, fg=TXT, highlightthickness=0, showvalue=False,
                              command=self._speed_changed)
        self.speed.set(150)
        self.speed.pack(side="left")
        self.decision_lbl = tk.Label(ctl, text="", bg=BG, fg="#35c4ff",
                                     font=("Consolas", 9))
        self.decision_lbl.pack(side="left", padx=14)
        self.mute = tk.BooleanVar(value=False)
        tk.Checkbutton(ctl, text="Mute voice", variable=self.mute, bg=BG, fg=TXT,
                       selectcolor=BG,
                       command=lambda: setattr(self.speaker, "enabled",
                                               not self.mute.get())).pack(side="right")

        vox = tk.LabelFrame(self, text=" Voice control ", bg=BG, fg=TXT)
        vox.pack(fill="x", padx=8, pady=4)
        self.mic_btn = ttk.Button(
            vox, text=f"🎤 Listen ({LISTEN_SECONDS:g} s)", command=self.listen_once,
            state="normal" if self.listener else "disabled")
        self.mic_btn.pack(side="left", padx=6, pady=4)
        for c in COMMANDS:
            ttk.Button(vox, text=c, width=7,
                       command=lambda c=c: self.vc.handle(c)).pack(side="left", padx=2)
        self.heard = tk.Label(vox, text="heard: -", bg=BG, fg="#8a93a6")
        self.heard.pack(side="left", padx=10)
        tk.Label(vox, text=" | ".join(f"{k}: {v}" for k, v in HELP.items()),
                 bg=BG, fg="#5a6478", font=("Segoe UI", 8)).pack(side="left", padx=10)

        self.logbox = tk.Text(self, height=5, bg=PANEL, fg=TXT, relief="flat")
        self.logbox.pack(fill="x", padx=8, pady=(2, 8))

    # ------------------------------------------------------------ helpers
    def log(self, msg: str) -> None:
        self.logbox.insert("end", msg + "\n")
        self.logbox.see("end")

    def speak(self, text: str, *, thermal: bool = False, **kw) -> bool:
        accepted = (self.speaker.say_thermal(text) if thermal
                    else self.speaker.say(text, **kw))
        if accepted:
            self.log("🔊 " + text)
        return accepted

    # ------------------------------------------------------------ drawing
    def draw(self) -> None:
        c, s = self.canvas, self.snap
        c.delete("all")
        env = self.bridge.env
        n_racks = env.cfg.n_racks
        gpus_per_rack = env.cfg.gpus_per_rack
        lay = rack_layout(n_racks)
        cols, rows = gpu_grid(gpus_per_rack)
        x0_base, y0, rw, rh = lay["x0"], lay["y0"], lay["rack_w"], lay["h"]

        # zone brackets (Zone A / Zone B split for >= 4 racks, else halves)
        halves = [("ZONE A", 0, n_racks // 2 or 1), ("ZONE B", n_racks // 2 or 1, n_racks)]
        for name, r0, r1 in halves:
            if r1 <= r0:
                continue
            zx0 = x0_base + r0 * (rw + lay["gap"]) - 6
            zx1 = x0_base + r1 * (rw + lay["gap"]) - lay["gap"] + rw + 6
            c.create_rectangle(zx0, 52, zx1, y0 + rh + 62, outline="#3a4357",
                               dash=(4, 3))
            c.create_text((zx0 + zx1) / 2, 64, text=name, fill="#8a93a6",
                          font=("Segoe UI", 10, "bold"))

        cell_w = (rw - 36) / cols
        cell_h = 50
        for r in range(n_racks):
            x0 = x0_base + r * (rw + lay["gap"])
            t = s["rack_temps"][r]
            state = throttle_state(t)
            c.create_rectangle(x0, y0, x0 + rw, y0 + rh, fill=temp_color(t),
                               outline="#ff3b3b" if state else "#2a3140",
                               width=4 if state else 1)
            c.create_text(x0 + rw / 2, y0 - 22, text=f"RACK {r}", fill=TXT,
                          font=("Segoe UI", 11, "bold"))
            c.create_text(x0 + rw / 2, y0 - 6, text=f"{t:.1f} °C", fill=TXT,
                          font=("Segoe UI", 11))
            if state:
                c.create_text(x0 + rw / 2, y0 + 14,
                              text="THROTTLING" if state == "throttle" else "SHUTDOWN RISK",
                              fill="white", font=("Segoe UI", 9, "bold"))
            # GPU occupancy grid
            occ = s["gpu_occupancy"][r]
            for i, v in enumerate(occ[:gpus_per_rack]):
                cx = x0 + 18 + (i % cols) * (cell_w + 8)
                cy = y0 + 34 + (i // cols) * (cell_h + 10)
                col = GPU_COLORS.get(v, GPU_COLORS[GPU_RUNNING])
                c.create_rectangle(cx, cy, cx + cell_w, cy + cell_h,
                                   fill=col, outline="#0b0d12")
                c.create_text(cx + cell_w / 2, cy + cell_h / 2, text=f"GPU{i}",
                              fill="#0b0d12" if v == 0 else "#ffffff",
                              font=("Segoe UI", 8))
            # cooling airflow bar
            by = y0 + rh + 14
            lvl = max(0.0, min(1.0, s["cooling_levels"][r]))
            c.create_rectangle(x0, by, x0 + rw, by + 14, fill="#232a36", outline="")
            c.create_rectangle(x0, by, x0 + rw * lvl, by + 14, fill="#35c4ff",
                               outline="")
            eff = s["cooling_efficiency"][r]
            label = f"airflow {lvl * 100:.0f}%" + (f"  ⚠ fault {eff * 100:.0f}%"
                                                   if eff < 1.0 else "")
            c.create_text(x0 + rw / 2, by + 27, text=label, fill="#8a93a6",
                          font=("Segoe UI", 8))
            if r < n_racks - 1:                        # heat diffusion arrows
                dx = x0 + rw
                d = abs(t - s["rack_temps"][r + 1])
                if d > 3:
                    arrow = "→" if t > s["rack_temps"][r + 1] else "←"
                    c.create_text(dx + lay["gap"] / 2, y0 + rh / 2, text=arrow,
                                  fill="#ff8a3d", font=("Segoe UI", 16, "bold"))

        # legend
        lx = 40
        for lab, col in [("free", GPU_COLORS[0]), ("running", GPU_COLORS[1]),
                         ("throttled", GPU_COLORS[GPU_THROTTLED]),
                         ("offline", GPU_COLORS[GPU_OFFLINE])]:
            c.create_rectangle(lx, 14, lx + 14, 28, fill=col, outline="")
            c.create_text(lx + 20, 21, text=lab, anchor="w", fill=TXT,
                          font=("Segoe UI", 9))
            lx += 100

        override_txt = ("" if s.get("cooling_override") is None else
                        f"  (voice override -> {s['cooling_levels_cfg'][s['cooling_override']]})")
        c.create_text(560, 21, text=f"cooling idx {env.cooling_idx}{override_txt}",
                      anchor="w", fill="#35c4ff", font=("Segoe UI", 10, "bold"))

        vals = format_metrics(s, agent_name=self.agent_var.get(),
                              episodes=self.episodes, successes=self.successes,
                              hrl_meta=self._hrl_meta())
        for key, (text, color) in vals.items():
            self.metric[key].config(text=text, fg=color)
        self._update_decision_panel()

    # ------------------------------------------------------- simulation loop
    def toggle_pause(self) -> None:
        self.running = not self.running

    def _schedule_tick(self, delay: Optional[int] = None) -> None:
        """Maintain exactly one timer in the run loop."""
        if self._tick_after_id is None:
            interval = max(1, int(self.speed.get())) if delay is None else max(1, int(delay))
            self._tick_after_id = self.after(interval, self._tick)

    def _speed_changed(self, value=None) -> None:
        """Show the selected speed and reschedule the sole pending timer."""
        selected = self.speed.get() if value is None else float(value)
        interval = max(20, min(600, int(selected)))
        self.speed_display.config(text=f"{interval} ms/tick")
        if self._tick_after_id is not None:
            self.after_cancel(self._tick_after_id)
            self._tick_after_id = None
            self._schedule_tick(interval)

    def _rebind_agents(self, env: ThermalGPUEnv) -> None:
        for agent in self.agents.values():
            bind_fn = getattr(agent, "bind_env", None)
            if callable(bind_fn):
                try:
                    bind_fn(env)
                except Exception:
                    pass
            elif hasattr(agent, "env"):
                try:
                    agent.env = env
                except Exception:
                    pass
            wrapper = getattr(agent, "wrapper", None)
            if wrapper is not None and hasattr(wrapper, "env"):
                try:
                    wrapper.env = env
                except Exception:
                    pass

    def _on_env_changed(self, preset: Optional[str] = None) -> None:
        if preset is not None and preset in ENV_PRESETS:
            self.env_var.set(preset)
        chosen = self.env_var.get()
        adaptive = ENV_PRESETS.get(chosen)
        if chosen == "Auto-Difficulty":
            self._auto_diff = AutoDifficultyController(
                AutoDifficultyConfig(initial_difficulty=0.30, window_size=2)
            )
            adaptive = self._auto_diff.build_adaptive_config(adaptive)  # type: ignore[arg-type]
        else:
            self._auto_diff = None
        new_cfg = replace(self._base_cfg, adaptive=adaptive)
        self.bridge.env = ThermalGPUEnv(new_cfg)
        self._rebind_agents(self.bridge.env)
        self.reset_episode(reset_metrics=True)
        self.log(f"Environment switched to: {chosen}")

    def reset_episode(self, *, reset_metrics: bool = True) -> None:
        self.obs, self.info = self.bridge.reset()
        self._reset_agents()
        if reset_metrics:
            self.episodes = self.successes = 0
        self.prev_thermal_alert_racks = set()
        self.prev_cooling_faults = set()
        self.last_thermal_alert_time.clear()
        self.pending_thermal_alert_racks.clear()
        self.prev_tariff = None
        self.snap = self.bridge.snapshot()
        self.draw()

    def refresh_view(self) -> None:
        """Refresh telemetry after an out-of-band GUI command."""
        self.snap = self.bridge.snapshot()
        self.draw()

    def _member_detail(self, agent) -> str:
        """Live Decision Panel: ensemble members' greedy suggestions."""
        member_fn = getattr(agent, "member_actions", None)
        if not callable(member_fn):
            return ""
        try:
            flats = [int(f) for f in member_fn(self.obs, self.info)]
            acts = [agent.flat_action(f).tolist() for f in flats]
            weights = getattr(agent, "weights", None)
            wtxt = "" if weights is None else f" w={weights}"
            return f"members: {acts}{wtxt}"
        except Exception:
            return ""

    def _update_decision_panel(self) -> None:
        """Show current ensemble suggestions or the selected HRL option."""
        agent = self._current_agent()
        detail = self._member_detail(agent)
        if detail:
            text = detail
        else:
            get_meta = getattr(agent, "get_status_metadata", None)
            if callable(get_meta):
                meta = get_meta() or {}
                if "scheduler_action" in meta and "cooling_action" in meta:
                    sa = meta.get("scheduler_action")
                    ca = meta.get("cooling_action")
                    text = f"MARL | Scheduler: {sa} | Cooling: {ca}"
                elif "drift_detected" in meta:
                    eps = meta.get("epsilon", 0.0)
                    alpha = meta.get("alpha", 0.0)
                    drift = "DRIFT!" if meta.get("drift_detected") else "stable"
                    text = f"Online RL | eps={eps:.2f} alpha={alpha:.2f} {drift}"
                else:
                    mode = meta.get("active_hrl_mode")
                    remaining = meta.get("steps_remaining_in_option")
                    text = (f"HRL Mode: {mode} ({remaining})" if mode else "HRL Mode: idle")
            else:
                text = f"Agent: {self.agent_var.get()}"
        self.decision_lbl.config(text=text)

    def single_step(self) -> None:
        agent = self._current_agent()
        action = agent.select_action(self.obs, self.info, explore=False)
        try:
            self.decision_lbl.config(text=self._member_detail(agent))
        except Exception:
            pass
        prev_obs = self.obs
        obs, reward, terminated, truncated, info = self.bridge.step(action)
        update = getattr(agent, "update", None)
        if callable(update):
            try:
                update(prev_obs, action, reward, obs, terminated, truncated, info)
            except TypeError:      # agents with a narrower update signature
                update(prev_obs, action, reward, obs, terminated, truncated)
        self.obs, self.info = obs, info
        self.snap = self.bridge.snapshot()
        self._alerts()
        if terminated or truncated:
            self.episodes += 1
            ok = int(info.get("jobs_dropped", 0)) == 0
            self.successes += int(ok)
            completed = len(self.bridge.env.completed)
            dropped = int(self.bridge.env.jobs_dropped)
            finished = completed + dropped
            ep_sla = float(completed / finished) if finished > 0 else 1.0
            self.log("Episode finished: " + ("success." if ok else "jobs were dropped."))
            if self._auto_diff is not None:
                old_d = self._auto_diff.difficulty
                new_d = self._auto_diff.record_episode(self.bridge.total_reward, ep_sla)
                base_adaptive = ENV_PRESETS["Auto-Difficulty"]
                if base_adaptive is not None:
                    new_adaptive = self._auto_diff.build_adaptive_config(base_adaptive)
                    self.bridge.env = ThermalGPUEnv(replace(self._base_cfg, adaptive=new_adaptive))
                    self._rebind_agents(self.bridge.env)
                self.log(f"Auto-difficulty: {old_d:.2f} -> {new_d:.2f}")
            # Preserve the aggregate success counters across automatic episodes.
            self.reset_episode(reset_metrics=False)
            return
        self.draw()

    def _alerts(self) -> None:
        s = self.snap
        racks = self.bridge.env.dc.racks
        thermal_events = set()
        thermal_trips = set()
        for r, rack in enumerate(racks):
            tripped = any(g.offline and not g.maintenance for g in rack.gpus)
            throttled = any(g.throttled for g in rack.gpus)
            if throttled or tripped:
                thermal_events.add(r)
            if tripped:
                thermal_trips.add(r)
        now = time.monotonic()
        alerts = []
        for r in sorted(thermal_events):
            last_alert = self.last_thermal_alert_time.get(r)
            is_new = r not in self.prev_thermal_alert_racks
            cooldown_done = (last_alert is None
                             or now - last_alert >= THERMAL_ALERT_COOLDOWN_SECONDS)
            should_alert = (is_new or r in self.pending_thermal_alert_racks
                            or (last_alert is not None and cooldown_done))
            if not should_alert:
                continue
            if not cooldown_done:
                self.pending_thermal_alert_racks.add(r)
                continue
            temperature = s["rack_temps"][r]
            crit = r in thermal_trips
            if crit:
                message = (f"Critical! Rack {r} is offline after a thermal trip "
                           f"at {temperature:.0f} degrees")
            else:
                message = f"Warning. Rack {r} is throttling at {temperature:.0f} degrees"
            alerts.append((r, message))
        self.pending_thermal_alert_racks.difference_update(
            self.pending_thermal_alert_racks - thermal_events
        )
        if alerts:
            if self.listening:
                self.pending_thermal_alert_racks.update(r for r, _ in alerts)
            else:
                accepted = self.speak(" ".join(message for _, message in alerts), thermal=True)
                if accepted:
                    for r, _ in alerts:
                        self.last_thermal_alert_time[r] = now
                        self.pending_thermal_alert_racks.discard(r)
                else:
                    self.pending_thermal_alert_racks.update(r for r, _ in alerts)
        self.prev_thermal_alert_racks = thermal_events

        # Tariff and cooling-fault changes remain visible in the GUI log, but
        # do not speak automatically: spoken output is reserved for thermal
        # safety events and explicit voice commands.
        if s["tariff"] != self.prev_tariff and self.prev_tariff is not None:
            self.log(f"{s['tariff']} electricity pricing")
        self.prev_tariff = s["tariff"]
        cooling_faults = {r for r, e in enumerate(s["cooling_efficiency"]) if e < 1.0}
        for r in sorted(cooling_faults - self.prev_cooling_faults):
            self.log(f"Cooling fault detected on rack {r}")
        self.prev_cooling_faults = cooling_faults

    def _tick(self) -> None:
        # The timer that invoked us has already fired; callbacks below may
        # safely schedule exactly one successor.
        self._tick_after_id = None
        if self.running:
            try:
                self.single_step()
            except Exception as e:      # keep the GUI alive on agent errors
                self.running = False
                self.log(f"agent error (paused): {e}")
        self._schedule_tick()

    # ------------------------------------------------------------ voice
    def listen_once(self) -> None:
        if self.listening:
            return
        self.listening = True
        self.pending_thermal_alert_racks.update(self.prev_thermal_alert_racks)
        # Stop current TTS and flush queued speech before microphone capture.
        self.speaker.suspend_for_listening()
        self.mic_btn.config(state="disabled", text="🎤 speak now...")

        def work():
            cmd, margin, silent = None, 0.0, False
            try:
                cmd, scores, margin = self.listener.listen(LISTEN_SECONDS)
                silent = cmd is None and not scores
            except Exception as e:
                self.after(0, lambda e=e: self.log(f"mic error: {e}"))
            self.after(0, lambda: self._after_listen(cmd, margin, silent))

        threading.Thread(target=work, daemon=True).start()

    def _after_listen(self, cmd, margin, silent=False) -> None:
        self.listening = False
        self.speaker.resume_after_listening()
        self.mic_btn.config(state="normal", text=f"🎤 Listen ({LISTEN_SECONDS:g} s)")
        if cmd:
            self.heard.config(text=f"heard: {cmd}  (margin {margin:.2f})")
            self.vc.handle(cmd)
        else:
            self.heard.config(
                text="heard: nothing - speak louder / closer to the mic" if silent
                else "heard: ? (not confident)")
            self.log("Voice command was not recognized confidently")
        # Recheck after command feedback is queued so it speaks before any
        # deferred background thermal reminder.
        self._alerts()


def main() -> None:
    import argparse
    from src.env import EnvConfig, TariffConfig

    parser = argparse.ArgumentParser(description="ThermalGPU 2D Floorplan GUI")
    parser.add_argument("--tariff", action="store_true",
                        help="Enable dynamic peak/off-peak electricity tariff in EnvConfig")
    parser.add_argument("--env", choices=list(ENV_PRESETS), default="Static",
                        help="Initial environment preset")
    parser.add_argument("--seed", type=int, default=None, help="Optional RNG seed")
    args = parser.parse_args()

    adaptive = ENV_PRESETS[args.env]
    cfg = EnvConfig(
        tariff=TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80) if args.tariff else TariffConfig(),
        adaptive=adaptive,
    )
    bridge = EnvBridge(config=cfg, seed=args.seed)
    App(bridge=bridge, seed=args.seed, env_preset=args.env).mainloop()


if __name__ == "__main__":
    main()
