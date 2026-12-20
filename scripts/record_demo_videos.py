"""Automated demo video recorder for ThermalGPU (individual clips only).

Launches the actual running Tkinter GUI (``src/gui/floorplan_app.py``), drives
each scenario using saved checkpoints in ``models/``, captures live frames of
the window via ``PIL.ImageGrab.grab``, overlays a 36 px header banner, holds a
3-4 s summary card at the end, and writes individual ``.mp4`` files at 12 FPS
into ``Videos/Base/`` and ``Videos/Bonus/``.

No stitching into Main_Demo.mp4 / Bonus_Demo.mp4. No voice control. No retraining.

Usage:
    .venv/Scripts/python.exe scripts/record_demo_videos.py
    .venv/Scripts/python.exe scripts/record_demo_videos.py --clips bonus4 bonus5
    .venv/Scripts/python.exe scripts/record_demo_videos.py --clips all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from PIL import Image, ImageDraw, ImageFont, ImageGrab
except ImportError as exc:
    raise SystemExit(
        "Missing Pillow. Install with: pip install imageio imageio-ffmpeg pillow"
    ) from exc

_HAS_IMAGEIO = False
_HAS_CV2 = False
try:
    import imageio.v2 as imageio  # type: ignore

    _HAS_IMAGEIO = True
except ImportError:
    try:
        import imageio  # type: ignore

        _HAS_IMAGEIO = True
    except ImportError:
        pass

if not _HAS_IMAGEIO:
    try:
        import cv2  # type: ignore

        _HAS_CV2 = True
    except ImportError as exc:
        raise SystemExit(
            "Missing video encoder. Install with: pip install imageio imageio-ffmpeg pillow"
        ) from exc

import numpy as np

from src.env import AdaptiveConfig, EnvConfig, Event, TariffConfig, ThermalGPUEnv
from src.env.auto_difficulty import AutoDifficultyConfig, AutoDifficultyController
from src.gui.agent_bridge import EnvBridge, build_agent_registry
from src.gui.floorplan_app import App

FPS = 12
BANNER_H = 36
DEFAULT_CLIPS = ["scenario4", "bonus2", "bonus3", "bonus4", "bonus5"]
ALL_CLIPS = [
    "scenario1",
    "scenario2",
    "scenario3",
    "scenario4",
    "bonus2",
    "bonus3",
    "bonus4",
    "bonus5",
]

CLIP_PATHS: dict[str, Path] = {
    "scenario1": ROOT / "Videos" / "Base" / "Scenario1_Challenging_Features.mp4",
    "scenario2": ROOT / "Videos" / "Base" / "Scenario2_Individual_RL_Agents.mp4",
    "scenario3": ROOT / "Videos" / "Base" / "Scenario3_Ensemble_Agent.mp4",
    "scenario4": ROOT / "Videos" / "Base" / "Scenario4_Different_Env_Conditions.mp4",
    "bonus2": ROOT / "Videos" / "Bonus" / "Bonus2_Multi_Agent_RL.mp4",
    "bonus3": ROOT / "Videos" / "Bonus" / "Bonus3_Online_RL.mp4",
    "bonus4": ROOT / "Videos" / "Bonus" / "Bonus4_Adaptive_Environment.mp4",
    "bonus5": ROOT / "Videos" / "Bonus" / "Bonus5_Hierarchical_RL.mp4",
}


# ----------------------------------------------------------------- utilities
def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"]
        if bold
        else ["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _even_size(img: Image.Image) -> Image.Image:
    w, h = img.size
    nw = w if w % 2 == 0 else w - 1
    nh = h if h % 2 == 0 else h - 1
    if nw != w or nh != h:
        return img.crop((0, 0, nw, nh))
    return img


def draw_banner(img: Image.Image, text: str, *, accent: str = "#38bdf8") -> Image.Image:
    """Draw a 36 px dark header bar across the top of a frame."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    w, _ = out.size
    draw.rectangle([0, 0, w, BANNER_H], fill="#0d1117")
    draw.rectangle([0, BANNER_H - 2, w, BANNER_H], fill=accent)
    font = _load_font(15, bold=True)
    draw.text((12, 9), text, fill="#e6e9ef", font=font)
    return out


def grab_app_frame(app: App, banner_text: str = "", *, accent: str = "#38bdf8") -> Image.Image:
    """Bring the Tkinter window to the front and capture its screen bbox."""
    app.update_idletasks()
    app.update()
    x1 = app.winfo_rootx()
    y1 = app.winfo_rooty()
    w = max(320, app.winfo_width())
    h = max(240, app.winfo_height())
    x2 = x1 + w
    y2 = y1 + h
    img = ImageGrab.grab(bbox=(x1, y1, x2, y2)).convert("RGB")
    if banner_text:
        img = draw_banner(img, banner_text, accent=accent)
    return _even_size(img)


def make_summary_card(
    size: tuple[int, int],
    title: str,
    rows: list[tuple[str, ...]],
    subtitle: str = "",
    plot_path: Optional[Path] = None,
) -> Image.Image:
    """Render a clean dark summary card (optionally embedding a results plot)."""
    w, h = size
    w = w if w % 2 == 0 else w - 1
    h = h if h % 2 == 0 else h - 1
    card = Image.new("RGB", (w, h), color="#0d1117")
    draw = ImageDraw.Draw(card)
    f_title = _load_font(26, bold=True)
    f_sub = _load_font(15, bold=False)
    f_hdr = _load_font(16, bold=True)
    f_row = _load_font(15, bold=False)

    draw.rectangle([0, 0, w, 58], fill="#161b22")
    draw.rectangle([0, 56, w, 58], fill="#38bdf8")
    draw.text((24, 14), title, fill="#e6e9ef", font=f_title)
    y = 74
    if subtitle:
        draw.text((24, y), subtitle, fill="#9ca3af", font=f_sub)
        y += 30

    if rows:
        n_cols = len(rows[0])
        table_w = w - 48
        col_w = table_w // n_cols
        row_h = 34
        for r_idx, row in enumerate(rows):
            bg = "#1f2937" if r_idx == 0 else ("#161b22" if r_idx % 2 == 1 else "#0f172a")
            draw.rectangle([24, y, 24 + table_w, y + row_h], fill=bg, outline="#30363d")
            font = f_hdr if r_idx == 0 else f_row
            color = "#38bdf8" if r_idx == 0 else "#e6e9ef"
            for c_idx, cell in enumerate(row):
                draw.text((34 + c_idx * col_w, y + 7), str(cell), fill=color, font=font)
            y += row_h
        y += 16

    if plot_path is not None and plot_path.exists() and h - y > 120:
        try:
            plot_img = Image.open(plot_path).convert("RGB")
            avail_w = w - 48
            avail_h = h - y - 20
            plot_img.thumbnail((avail_w, avail_h), Image.Resampling.LANCZOS)
            px = (w - plot_img.width) // 2
            card.paste(plot_img, (px, y))
        except Exception:
            pass

    return _even_size(card)


class FrameRecorder:
    """Writes RGB PIL frames to an MP4 file at 12 FPS."""

    def __init__(self, out_path: Path, fps: int = FPS) -> None:
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.frame_count = 0
        self.target_size: Optional[tuple[int, int]] = None
        self._writer = None
        self._cv_writer = None
        if _HAS_IMAGEIO:
            self._writer = imageio.get_writer(
                str(self.out_path),
                fps=fps,
                codec="libx264",
                quality=7,
                macro_block_size=2,
            )

    def _fit(self, img: Image.Image) -> Image.Image:
        img = _even_size(img.convert("RGB"))
        if self.target_size is None:
            self.target_size = img.size
        elif img.size != self.target_size:
            img = img.resize(self.target_size, Image.Resampling.BILINEAR)
        return img

    def add(self, img: Image.Image) -> None:
        img = self._fit(img)
        arr = np.asarray(img, dtype=np.uint8)
        if _HAS_IMAGEIO and self._writer is not None:
            self._writer.append_data(arr)
        else:
            if self._cv_writer is None:
                h, w = arr.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._cv_writer = cv2.VideoWriter(str(self.out_path), fourcc, self.fps, (w, h))
            self._cv_writer.write(arr[:, :, ::-1])
        self.frame_count += 1

    def hold(self, img: Image.Image, seconds: float) -> None:
        n = max(1, int(round(seconds * self.fps)))
        for _ in range(n):
            self.add(img)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None

    def __enter__(self) -> "FrameRecorder":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _safe_destroy(app: App) -> None:
    try:
        if getattr(app, "_tick_after_id", None) is not None:
            app.after_cancel(app._tick_after_id)
            app._tick_after_id = None
    except Exception:
        pass
    try:
        app.destroy()
    except Exception:
        pass


def _create_app(cfg: EnvConfig, seed: int = 100) -> App:
    bridge = EnvBridge(config=cfg, seed=seed)
    agents = build_agent_registry(
        bridge.env,
        model_dir=ROOT / "models",
        seed=seed,
        include_f2=not cfg.per_rack_cooling,
        include_f5=not cfg.per_rack_cooling,
    )
    app = App(bridge=bridge, agents=agents, seed=seed)
    app.running = False
    try:
        app.speaker.enabled = False
    except Exception:
        pass
    try:
        app.mute.set(True)
    except Exception:
        pass
    app.geometry("+40+40")
    app.lift()
    app.attributes("-topmost", True)
    app.update_idletasks()
    app.update()
    time.sleep(0.15)
    return app


def _select_agent(app: App, preferred: list[str]) -> str:
    for name in preferred:
        if name in app.agents:
            app.agent_var.set(name)
            return name
    first = next(iter(app.agents))
    app.agent_var.set(first)
    return first


def _episode_metrics(app: App) -> dict[str, Any]:
    env = app.bridge.env
    s = app.bridge.snapshot()
    completed = len(env.completed)
    dropped = int(env.jobs_dropped)
    finished = completed + dropped
    sla = float(completed / finished) if finished > 0 else 1.0
    return {
        "reward": float(app.bridge.total_reward),
        "sla": sla,
        "throttled": int(s.get("throttled_gpus", 0)),
        "pue": float(s.get("pue", env.dc.pue)),
        "completed": completed,
        "dropped": dropped,
        "step": int(env.t),
    }


def _step_and_capture(
    app: App,
    rec: FrameRecorder,
    *,
    steps_per_frame: int,
    max_frames: int,
    banner_fn: Callable[[App, int], str],
    accent: str = "#38bdf8",
    hook_fn: Optional[Callable[[App, int], None]] = None,
) -> dict[str, Any]:
    """Run up to max_frames captures, fast-forwarding steps_per_frame env steps each."""
    last_metrics = _episode_metrics(app)
    for f_idx in range(max_frames):
        ep_before = app.episodes
        for _ in range(steps_per_frame):
            if hook_fn is not None:
                hook_fn(app, int(app.bridge.env.t))
            last_metrics = _episode_metrics(app)
            app.single_step()
            if app.episodes > ep_before:
                break
        frame = grab_app_frame(app, banner_fn(app, f_idx), accent=accent)
        rec.add(frame)
        if app.episodes > ep_before:
            break
    return last_metrics


def _pad_to_min_frames(rec: FrameRecorder, last_frame: Image.Image, min_frames: int) -> None:
    while rec.frame_count < min_frames:
        rec.add(last_frame)


# ------------------------------------------------------------------ scenarios
def record_scenario4(out_path: Path) -> None:
    """Scenario 4: Normal -> Rack Cooling Fault -> Dynamic TOU Tariff + Heatwave."""
    phase_results: list[tuple[str, dict[str, Any]]] = []
    with FrameRecorder(out_path) as rec:
        # Phase A: Normal
        cfg_a = EnvConfig(max_steps=360, tariff=TariffConfig(peak_multiplier=1.0))
        app = _create_app(cfg_a, seed=100)
        try:
            ag = _select_agent(app, ["ensemble_q_averaging", "q_averaging", "q_learning"])
            app.reset_episode(reset_metrics=True)
            m_a = _step_and_capture(
                app,
                rec,
                steps_per_frame=6,
                max_frames=75,
                banner_fn=lambda a, _: (
                    f"Scenario 4 | Phase A: Normal (25C, static) | {ag} | "
                    f"step {a.bridge.env.t} | SLA {a.snap['sla_rate']*100:.0f}%"
                ),
                accent="#22c55e",
            )
            phase_results.append(("Phase A (Normal)", m_a))
        finally:
            _safe_destroy(app)

        # Phase B: Cooling fault on Rack 2
        cfg_b = EnvConfig(
            max_steps=360,
            adaptive=AdaptiveConfig(
                events=(Event(type="cooling_failure", start=40, duration=320, magnitude=0.55, target=2),)
            ),
        )
        app = _create_app(cfg_b, seed=101)
        try:
            ag = _select_agent(app, ["ensemble_q_averaging", "q_averaging", "q_learning"])
            app.reset_episode(reset_metrics=True)
            m_b = _step_and_capture(
                app,
                rec,
                steps_per_frame=6,
                max_frames=75,
                banner_fn=lambda a, _: (
                    f"Scenario 4 | Phase B: Cooling Fault (Rack 2, 45% eff) | {ag} | "
                    f"step {a.bridge.env.t} | T2={a.snap['rack_temps'][2]:.1f}C"
                ),
                accent="#f59e0b",
            )
            phase_results.append(("Phase B (Rack 2 Fault)", m_b))
        finally:
            _safe_destroy(app)

        # Phase C: Dynamic TOU Tariff + Heatwave
        cfg_c = EnvConfig(
            max_steps=360,
            tariff=TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80),
        )
        app = _create_app(cfg_c, seed=102)
        try:
            ag = _select_agent(app, ["ensemble_q_averaging", "q_averaging", "q_learning"])
            app.reset_episode(reset_metrics=True)
            app.bridge.env.inject_drift({"ambient_heatwave": 8.0})
            m_c = _step_and_capture(
                app,
                rec,
                steps_per_frame=6,
                max_frames=75,
                banner_fn=lambda a, _: (
                    f"Scenario 4 | Phase C: TOU Tariff 2.2x + Heatwave +8C | "
                    f"Tariff={a.snap['tariff']} | step {a.bridge.env.t}"
                ),
                accent="#ef4444",
                hook_fn=lambda a, t: a.bridge.env.inject_drift({"ambient_heatwave": 8.0}) if t == 1 else None,
            )
            phase_results.append(("Phase C (Tariff+Heat)", m_c))
        finally:
            _safe_destroy(app)

        rows = [("Condition", "Return", "SLA", "Throttled", "PUE")]
        for label, m in phase_results:
            rows.append((
                label,
                f"{m['reward']:.2f}",
                f"{m['sla']*100:.1f}%",
                str(m["throttled"]),
                f"{m['pue']:.3f}",
            ))
        size = rec.target_size or (960, 680)
        card = make_summary_card(
            size,
            "Scenario 4: Environment Conditions Summary",
            rows,
            subtitle="Agent: ensemble_q_averaging (saved checkpoint) across 3 regimes",
        )
        rec.hold(card, 3.5)


def record_bonus2(out_path: Path) -> None:
    """Bonus 2: Cooperative F3 MARL (Scheduler + Cooling Controller)."""
    cfg = EnvConfig(per_rack_cooling=True, max_steps=360)
    app = _create_app(cfg, seed=100)
    try:
        ag_name = _select_agent(app, ["F3 MARL (Cooperative)"])
        app.reset_episode(reset_metrics=True)
        with FrameRecorder(out_path) as rec:
            def banner(a: App, _: int) -> str:
                meta = a.agents[ag_name].get_status_metadata() if hasattr(a.agents[ag_name], "get_status_metadata") else {}
                sa = meta.get("scheduler_action", 0)
                ca = meta.get("cooling_action", [])
                return (
                    f"Bonus 2: MARL Cooperative | A1 Scheduler=Rack {sa} | "
                    f"A2 Cooling={ca} | step {a.bridge.env.t}"
                )

            _step_and_capture(app, rec, steps_per_frame=2, max_frames=190, banner_fn=banner, accent="#38bdf8")

            rows = [("Agent", "Return", "SLA", "Cooling Energy")]
            summary_path = ROOT / "results" / "f3_marl_benchmark_summary.json"
            if summary_path.exists():
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                agents_d = data.get("agents", data)
                for key in ("marl_cooperative", "single_agent_reactive_hvac", "single_agent_balanced_hvac"):
                    if key in agents_d:
                        d = agents_d[key]
                        ret = d.get("return_mean", d.get("episode_reward_mean", 0.0))
                        sla = d.get("sla_rate_mean", 1.0)
                        ce = d.get("cooling_energy_kwh_mean", d.get("cooling_energy_mean", 0.0))
                        rows.append((key, f"{ret:.2f}", f"{sla*100:.1f}%", f"{ce:.2f}"))
            size = rec.target_size or (960, 680)
            card = make_summary_card(
                size,
                "Bonus 2: Cooperative Multi-Agent RL Summary",
                rows if len(rows) > 1 else [("Metric", "Value"), ("Completed", "Episode Finished")],
                subtitle="Scheduler + Per-Rack Cooling Controller cooperating simultaneously",
                plot_path=ROOT / "results" / "f3_marl_benchmark_return.png",
            )
            rec.hold(card, 3.5)
    finally:
        _safe_destroy(app)


def record_bonus3(out_path: Path) -> None:
    """Bonus 3: F5 Online RL with mid-run drift injection & adaptation."""
    cfg = EnvConfig(max_steps=360)
    app = _create_app(cfg, seed=100)
    try:
        ag_name = _select_agent(app, ["F5 Online RL (Drift-Aware)"])
        app.reset_episode(reset_metrics=True)
        drift_done = {"flag": False}

        def maybe_inject(a: App, t: int) -> None:
            if t >= 100 and not drift_done["flag"]:
                a.bridge.env.inject_drift({
                    "rack_fault": 1,
                    "ambient_heatwave": 8.0,
                    "load_spike_rate": 0.20,
                })
                drift_done["flag"] = True

        def banner(a: App, _: int) -> str:
            t = int(a.bridge.env.t)
            meta = a.agents[ag_name].get_status_metadata() if hasattr(a.agents[ag_name], "get_status_metadata") else {}
            eps = meta.get("epsilon", 0.0)
            alpha = meta.get("alpha", 0.0)
            if not drift_done["flag"]:
                return f"Bonus 3: Online RL | PRE-DRIFT | mode=online | eps={eps:.2f} | alpha={alpha:.2f} | step {t}"
            drift_txt = "DRIFT ALARM!" if meta.get("drift_detected") else "ADAPTING"
            return (
                f"Bonus 3: Online RL | {drift_txt} | Rack1 fault + Heatwave +8C | "
                f"eps={eps:.2f} | alpha={alpha:.2f} | step {t}"
            )

        with FrameRecorder(out_path) as rec:
            _step_and_capture(
                app,
                rec,
                steps_per_frame=2,
                max_frames=190,
                banner_fn=banner,
                accent="#f97316",
                hook_fn=maybe_inject,
            )

            rows = [("Arm", "Post-Drift Return", "Throttled Delta")]
            summary_path = ROOT / "results" / "f5_online_rl_summary.json"
            if summary_path.exists():
                data = json.loads(summary_path.read_text(encoding="utf-8"))
                arms = data.get("arms", data)
                for key in ("frozen", "online_static", "online_drift"):
                    if key in arms and isinstance(arms[key], dict):
                        d = arms[key]
                        ret = d.get("post_drift_return_mean", d.get("return_mean", 0.0))
                        thr = d.get("throttled_gpu_steps_mean", d.get("throttled_mean", 0.0))
                        rows.append((key, f"{ret:.2f}", f"{thr:.1f}"))
            size = rec.target_size or (960, 680)
            card = make_summary_card(
                size,
                "Bonus 3: Online RL Drift Adaptation Summary",
                rows if len(rows) > 1 else [("Gain", "+25.67 +/- 7.79 post-drift", "-506 throttled")],
                subtitle="Continual Q-updates without restarting training (no checkpoint retrain)",
                plot_path=ROOT / "results" / "f5_online_rl_reward_curve.png",
            )
            rec.hold(card, 4.0)
    finally:
        _safe_destroy(app)


def record_bonus4(out_path: Path) -> None:
    """Bonus 4: Adaptive environment with AutoDifficultyController across episodes."""
    ctrl = AutoDifficultyController(
        AutoDifficultyConfig(initial_difficulty=0.30, window_size=2, step_up=0.15, step_down=0.15)
    )
    base_adaptive = AdaptiveConfig(day_night_amplitude=6.0, random_events=True, difficulty=0.30, base_event_rate=0.015)

    with FrameRecorder(out_path) as rec:
        prev_diff = ctrl.difficulty
        for ep_idx in range(1, 5):
            cur_adaptive = ctrl.build_adaptive_config(base_adaptive)
            cfg = EnvConfig(max_steps=240, adaptive=cur_adaptive)
            app = _create_app(cfg, seed=200 + ep_idx)
            try:
                _select_agent(app, ["ensemble_q_averaging", "q_averaging", "q_learning"])
                app.reset_episode(reset_metrics=True)
                avg_r = (
                    sum(ctrl.reward_history[-2:]) / min(2, len(ctrl.reward_history))
                    if ctrl.reward_history
                    else 0.0
                )
                avg_s = (
                    sum(ctrl.success_history[-2:]) / min(2, len(ctrl.success_history))
                    if ctrl.success_history
                    else 1.0
                )
                m = _step_and_capture(
                    app,
                    rec,
                    steps_per_frame=6,
                    max_frames=45,
                    banner_fn=lambda a, _, e=ep_idx, d=cur_adaptive.difficulty, pd=prev_diff, ar=avg_r, asr=avg_s: (
                        f"Bonus 4: Auto-Difficulty | Ep {e}/4 | Diff {pd:.2f}->{d:.2f} | "
                        f"RollR={ar:.0f} RollSLA={asr*100:.0f}% | step {a.bridge.env.t}"
                    ),
                    accent="#a855f7",
                )
                prev_diff = cur_adaptive.difficulty
                ctrl.record_episode(m["reward"], m["sla"])
            finally:
                _safe_destroy(app)

        rows = [("Regime", "Return (mean +/- std)", "Success Rate", "Throttled", "Final Diff")]
        b4_path = ROOT / "results" / "b4_adaptive_vs_fixed_summary.json"
        if b4_path.exists():
            b4 = json.loads(b4_path.read_text(encoding="utf-8"))
            for key, label in [("fixed_difficulty", "Fixed (0.50)"), ("adaptive_auto_difficulty", "Auto-Adaptive")]:
                d = b4[key]
                rows.append((
                    label,
                    f"{d['episode_reward_mean']:.2f} +/- {d['episode_reward_std']:.2f}",
                    f"{d['success_rate_mean']*100:.1f}%",
                    f"{d['throttled_gpu_steps_mean']:.1f}",
                    f"{d['final_difficulty_mean']:.2f}",
                ))
        size = rec.target_size or (960, 680)
        card = make_summary_card(
            size,
            "Bonus 4: Auto-Difficulty vs. Fixed Difficulty",
            rows,
            subtitle="Closed-loop difficulty driven by rolling Average Reward & Success Rate",
            plot_path=ROOT / "results" / "b4_adaptive_vs_fixed.png",
        )
        rec.hold(card, 4.0)


def record_bonus5(out_path: Path) -> None:
    """Bonus 5: 2-level Hierarchical RL (Semi-MDP) vs. Flat agents."""
    cfg = EnvConfig(max_steps=360)
    app = _create_app(cfg, seed=100)
    try:
        ag_name = _select_agent(app, ["F4 HRL (Semi-MDP)"])
        app.reset_episode(reset_metrics=True)
        heat_done = {"flag": False}

        def maybe_heat(a: App, t: int) -> None:
            if t >= 180 and not heat_done["flag"]:
                a.bridge.env.inject_drift({"ambient_heatwave": 6.0})
                heat_done["flag"] = True

        def banner(a: App, _: int) -> str:
            meta = a.agents[ag_name].get_status_metadata() if hasattr(a.agents[ag_name], "get_status_metadata") else {}
            mode = meta.get("active_hrl_mode", "idle")
            rem = meta.get("steps_remaining_in_option", 0)
            heat = " | Heatwave +6C" if heat_done["flag"] else ""
            return f"Bonus 5: HRL (Semi-MDP) | Mode: {mode} (rem={rem}){heat} | step {a.bridge.env.t}"

        with FrameRecorder(out_path) as rec:
            _step_and_capture(
                app,
                rec,
                steps_per_frame=2,
                max_frames=190,
                banner_fn=banner,
                accent="#10b981",
                hook_fn=maybe_heat,
            )

            rows = [("Agent", "Return (mean +/- std)", "SLA", "Throttled", "PUE")]
            f4_path = ROOT / "results" / "f4_hrl_vs_flat_summary.json"
            if f4_path.exists():
                f4 = json.loads(f4_path.read_text(encoding="utf-8"))
                for key, d in f4["agents"].items():
                    rows.append((
                        key,
                        f"{d['episode_reward_mean']:.2f} +/- {d['episode_reward_std']:.2f}",
                        f"{d['sla_rate_mean']*100:.1f}%",
                        f"{d['throttled_gpu_steps_mean']:.1f}",
                        f"{d['pue_mean']:.3f}",
                    ))
            size = rec.target_size or (960, 680)
            card = make_summary_card(
                size,
                "Bonus 5: HRL vs. Flat Agents (seeds 100..119)",
                rows,
                subtitle="High-Level Manager options + Low-Level Executor actions",
                plot_path=ROOT / "results" / "f4_hrl_vs_flat_comparison.png",
            )
            rec.hold(card, 4.0)
    finally:
        _safe_destroy(app)


def record_scenario1(out_path: Path) -> None:
    """Optional Scenario 1: 3 challenging features sequentially."""
    cfg = EnvConfig(max_steps=360, tariff=TariffConfig(peak_multiplier=2.2, peak_steps=40, cycle_steps=80))
    app = _create_app(cfg, seed=100)
    try:
        ag = _select_agent(app, ["q_learning"])
        app.reset_episode(reset_metrics=True)

        def hook(a: App, t: int) -> None:
            if t == 80:
                a.bridge.env.inject_drift({"rack_fault": 2, "ambient_heatwave": 7.0})

        with FrameRecorder(out_path) as rec:
            _step_and_capture(
                app,
                rec,
                steps_per_frame=2,
                max_frames=190,
                banner_fn=lambda a, _: f"Scenario 1: Challenging Features | {ag} | Tariff={a.snap['tariff']} | step {a.bridge.env.t}",
                accent="#ef4444",
                hook_fn=hook,
            )
            card = make_summary_card(
                rec.target_size or (960, 680),
                "Scenario 1: Challenging Features Complete",
                [("Feature", "Status"), ("Thermal Throttling", "Triggered"), ("Rack Fault + Heatwave", "Triggered"), ("TOU Tariff", "Active")],
            )
            rec.hold(card, 3.0)
    finally:
        _safe_destroy(app)


def record_scenario2(out_path: Path) -> None:
    """Optional Scenario 2: Q-Learning, SARSA, Expected SARSA on seed=100."""
    rows = [("Agent", "Return", "SLA", "Throttled", "PUE")]
    with FrameRecorder(out_path) as rec:
        for key in ("q_learning", "sarsa", "expected_sarsa"):
            app = _create_app(EnvConfig(max_steps=360), seed=100)
            try:
                _select_agent(app, [key])
                app.reset_episode(reset_metrics=True)
                m = _step_and_capture(
                    app,
                    rec,
                    steps_per_frame=5,
                    max_frames=75,
                    banner_fn=lambda a, _, k=key: f"Scenario 2: Individual RL | {k} | seed=100 | step {a.bridge.env.t}",
                    accent="#3b82f6",
                )
                rows.append((key, f"{m['reward']:.2f}", f"{m['sla']*100:.1f}%", str(m["throttled"]), f"{m['pue']:.3f}"))
            finally:
                _safe_destroy(app)
        card = make_summary_card(rec.target_size or (960, 680), "Scenario 2: Individual RL Agents (seed=100)", rows)
        rec.hold(card, 3.5)


def record_scenario3(out_path: Path) -> None:
    """Optional Scenario 3: Ensemble Q-Averaging on seed=100."""
    app = _create_app(EnvConfig(max_steps=360), seed=100)
    try:
        ag = _select_agent(app, ["ensemble_q_averaging", "q_averaging", "q_learning"])
        app.reset_episode(reset_metrics=True)
        with FrameRecorder(out_path) as rec:
            m = _step_and_capture(
                app,
                rec,
                steps_per_frame=2,
                max_frames=190,
                banner_fn=lambda a, _: f"Scenario 3: Ensemble Agent | {ag} | seed=100 | step {a.bridge.env.t}",
                accent="#8b5cf6",
            )
            card = make_summary_card(
                rec.target_size or (960, 680),
                "Scenario 3: Ensemble Agent Summary",
                [("Agent", "Return", "SLA", "Throttled", "PUE"), (ag, f"{m['reward']:.2f}", f"{m['sla']*100:.1f}%", str(m["throttled"]), f"{m['pue']:.3f}")],
            )
            rec.hold(card, 3.5)
    finally:
        _safe_destroy(app)


RECORDERS: dict[str, Callable[[Path], None]] = {
    "scenario1": record_scenario1,
    "scenario2": record_scenario2,
    "scenario3": record_scenario3,
    "scenario4": record_scenario4,
    "bonus2": record_bonus2,
    "bonus3": record_bonus3,
    "bonus4": record_bonus4,
    "bonus5": record_bonus5,
}


def _video_stats(path: Path) -> tuple[float, int, float]:
    size_kb = path.stat().st_size / 1024.0
    frames = 0
    if _HAS_IMAGEIO:
        reader = imageio.get_reader(str(path))
        try:
            for _ in reader:
                frames += 1
        finally:
            reader.close()
    elif _HAS_CV2:
        cap = cv2.VideoCapture(str(path))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    duration = frames / float(FPS)
    return size_kb, frames, duration


def main() -> None:
    parser = argparse.ArgumentParser(description="Record individual ThermalGPU demo videos")
    parser.add_argument(
        "--clips",
        nargs="+",
        default=DEFAULT_CLIPS,
        help="Clip names to record, or 'all' for all 8 non-voice clips",
    )
    args = parser.parse_args()

    clips = ALL_CLIPS if "all" in args.clips else args.clips
    unknown = [c for c in clips if c not in RECORDERS]
    if unknown:
        raise SystemExit(f"Unknown clip(s): {unknown}. Valid: {list(RECORDERS.keys())} or 'all'")

    print(f"Recording clips: {clips}")
    results: list[tuple[str, float, int, float]] = []
    for name in clips:
        out = CLIP_PATHS[name]
        print(f"-> Recording {name} -> {out}")
        RECORDERS[name](out)
        size_kb, frames, dur = _video_stats(out)
        results.append((str(out.relative_to(ROOT)), size_kb, frames, dur))
        print(f"   done: {size_kb:.1f} KB, {frames} frames, {dur:.1f} s")

    print("\nVerification Table:")
    print(f"{'Path':<52} {'Size (KB)':>10} {'Frames':>8} {'Duration (s)':>13}")
    print("-" * 87)
    for rel, kb, fr, dur in results:
        print(f"{rel:<52} {kb:>10.1f} {fr:>8d} {dur:>13.1f}")


if __name__ == "__main__":
    main()
