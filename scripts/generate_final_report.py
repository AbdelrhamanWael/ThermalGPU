"""Build the ThermalGPU final project report from checked-in project artifacts.

Run from the repository root with:
    .venv/Scripts/python.exe scripts/generate_final_report.py

If needed, install the PDF writer once with:
    .venv/Scripts/python.exe -m pip install reportlab

Optional screenshot files can be placed under assets/submission/ (the expected
filenames are named in the report). Existing plots and benchmark JSON are read
from docs/ and results/. The output is written to Final_Report.pdf in the root.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
import json
import math
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import (
    Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate,
    Spacer, Table, TableStyle, Flowable,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "Final_Report.pdf"
TEAM_MEMBERS = [
    # Replace with verified names and student IDs before final submission:
    "Student 1 (ID: 000000)",
]
PAGE_W, PAGE_H = A4
INK = colors.HexColor("#182334")
NAVY = colors.HexColor("#10253F")
BLUE = colors.HexColor("#1676A8")
CYAN = colors.HexColor("#38B8C9")
PALE = colors.HexColor("#EAF3F7")
PALE_BLUE = colors.HexColor("#F3F8FB")
MUTED = colors.HexColor("#5C6B7A")
LINE = colors.HexColor("#D4E0E7")
GREEN = colors.HexColor("#19826B")
AMBER = colors.HexColor("#A86A16")
WHITE = colors.white
BODY_W = PAGE_W - 34 * mm


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverEyebrow", parent=styles["Normal"], fontName="Helvetica-Bold",
    fontSize=10, leading=14, textColor=CYAN, alignment=TA_CENTER, spaceAfter=7 * mm,
))
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=30, leading=35, textColor=NAVY, alignment=TA_CENTER, spaceAfter=5 * mm,
))
styles.add(ParagraphStyle(
    name="CoverSub", parent=styles["Normal"], fontName="Helvetica",
    fontSize=14, leading=20, textColor=MUTED, alignment=TA_CENTER, spaceAfter=8 * mm,
))
styles.add(ParagraphStyle(
    name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=19, leading=23, textColor=NAVY, spaceBefore=0, spaceAfter=5 * mm,
))
styles.add(ParagraphStyle(
    name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=12, leading=15, textColor=BLUE, spaceBefore=4 * mm, spaceAfter=2 * mm,
))
styles.add(ParagraphStyle(
    name="Bodyx", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.7, leading=12.2, textColor=INK, spaceAfter=2.4 * mm,
))
styles.add(ParagraphStyle(
    name="Smallx", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=7.2, leading=9.4, textColor=MUTED, spaceAfter=1.5 * mm,
))
styles.add(ParagraphStyle(
    name="Calloutx", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=8.1, leading=11.3, textColor=INK, spaceAfter=0,
))
styles.add(ParagraphStyle(
    name="TableHeadx", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=7.2, leading=8.7, textColor=WHITE,
))
styles.add(ParagraphStyle(
    name="TableCellx", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=6.8, leading=8.5, textColor=INK,
))
styles.add(ParagraphStyle(
    name="TableCellBoldx", parent=styles["BodyText"], fontName="Helvetica-Bold",
    fontSize=6.8, leading=8.5, textColor=NAVY,
))
styles.add(ParagraphStyle(
    name="Captionx", parent=styles["BodyText"], fontName="Helvetica-Oblique",
    fontSize=7, leading=9, textColor=MUTED, alignment=TA_CENTER, spaceBefore=1.5 * mm,
    spaceAfter=3 * mm,
))
styles.add(ParagraphStyle(
    name="Equationx", parent=styles["BodyText"], fontName="Courier",
    fontSize=8, leading=11, textColor=NAVY, leftIndent=5 * mm,
    rightIndent=4 * mm, spaceBefore=1.4 * mm, spaceAfter=1.4 * mm,
))


def para(text: str, style: str = "Bodyx") -> Paragraph:
    return Paragraph(text, styles[style])


def bullet(text: str) -> Paragraph:
    return para("<font color='#1676A8'>-</font>&nbsp;&nbsp;" + text)


def section_title(number: str, title: str, subtitle: str) -> list:
    return [
        para(f"SECTION {number}", "CoverEyebrow"),
        para(title, "H1x"),
        para(subtitle, "Smallx"),
        Spacer(1, 2 * mm),
    ]


def styled_table(rows, widths, header=True, repeatRows=1, font_size=None):
    table = LongTable(rows, colWidths=widths, repeatRows=(repeatRows if header else 0),
                      hAlign="LEFT", splitByRow=1)
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
        ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [WHITE, PALE_BLUE]),
    ]
    if header:
        commands += [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
        ]
    table.setStyle(TableStyle(commands))
    return table


def kv_table(rows, widths=None):
    data = [[para(k, "TableCellBoldx"), para(v, "TableCellx")] for k, v in rows]
    return styled_table(data, widths or [42 * mm, BODY_W - 42 * mm], header=False)


class ScreenshotPlaceholder(Flowable):
    def __init__(self, filename: str, description: str, width=BODY_W, height=42 * mm):
        super().__init__()
        self.width = width
        self.height = height
        self.filename = filename
        self.description = description

    def wrap(self, availWidth, availHeight):
        self.width = min(self.width, availWidth)
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setFillColor(PALE_BLUE)
        c.setStrokeColor(CYAN)
        c.setDash(4, 3)
        c.roundRect(0, 0, self.width, self.height, 6, stroke=1, fill=1)
        c.setDash()
        c.setFillColor(BLUE)
        c.setFont("Helvetica-Bold", 9)
        c.drawCentredString(self.width / 2, self.height - 11 * mm, "SCREENSHOT PLACEHOLDER")
        c.setFillColor(INK)
        c.setFont("Helvetica", 7.5)
        text = self.description
        max_width = self.width - 18 * mm
        words, lines, line = text.split(), [], ""
        for word in words:
            candidate = (line + " " + word).strip()
            if stringWidth(candidate, "Helvetica", 7.5) <= max_width:
                line = candidate
            else:
                lines.append(line)
                line = word
        if line:
            lines.append(line)
        y = self.height - 18 * mm
        for ln in lines[:3]:
            c.drawCentredString(self.width / 2, y, ln)
            y -= 4 * mm
        c.setFillColor(MUTED)
        c.setFont("Courier", 6.8)
        c.drawCentredString(self.width / 2, 5 * mm, self.filename)
        c.restoreState()


def screenshot_or_placeholder(filename: str, description: str, width=BODY_W, height=42 * mm):
    path = ROOT / filename
    if not path.exists():
        return ScreenshotPlaceholder(filename, description, width, height)
    image = Image(str(path))
    image._restrictSize(width, height)
    return image


def plot_image(filename: str, caption: str, width=77 * mm, height=53 * mm):
    path = ROOT / filename
    if not path.exists():
        return [para(f"Missing expected plot: {filename}", "Smallx")]
    img = Image(str(path))
    img._restrictSize(width, height)
    return [img, para(caption, "Captionx")]


def plot_grid(items, width=BODY_W, img_w=78 * mm, img_h=49 * mm):
    cells = []
    for filename, caption in items:
        cell = plot_image(filename, caption, img_w, img_h)
        cells.append(cell)
    rows = []
    for i in range(0, len(cells), 2):
        left = cells[i]
        right = cells[i + 1] if i + 1 < len(cells) else []
        rows.append([left, right])
    table = Table(rows, colWidths=[width / 2, width / 2], hAlign="LEFT")
    table.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def callout(text, color=PALE):
    t = Table([[para(text, "Calloutx")]], colWidths=[BODY_W])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), color),
        ("BOX", (0, 0), (-1, -1), 0.6, LINE),
        ("LINEBEFORE", (0, 0), (0, -1), 3, CYAN),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    return t


def load_json(rel: str):
    with open(ROOT / rel, encoding="utf-8") as fh:
        return json.load(fh)


def header_footer(canvas, doc):
    canvas.saveState()
    if doc.page > 1:
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.5)
        canvas.line(17 * mm, PAGE_H - 12 * mm, PAGE_W - 17 * mm, PAGE_H - 12 * mm)
        canvas.setFont("Helvetica-Bold", 7)
        canvas.setFillColor(NAVY)
        canvas.drawString(17 * mm, PAGE_H - 9 * mm, "THERMALGPU | FINAL PROJECT REPORT")
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawRightString(PAGE_W - 17 * mm, 9 * mm, f"{doc.page}")
        canvas.drawString(17 * mm, 9 * mm, "Implementation evidence and reproducible results")
    canvas.restoreState()


def make_story():
    story = []
    # Cover page.
    story += [Spacer(1, 26 * mm), para("ADVANCED REINFORCEMENT LEARNING PROJECT", "CoverEyebrow")]
    story += [para("ThermalGPU", "CoverTitle"), para("Final Project Report", "CoverSub")]
    story += [Spacer(1, 5 * mm), callout(
        "A reproducible reinforcement-learning simulation for GPU data-center scheduling and thermal control. "
        "This report describes the implemented ThermalGPU system and its measured artifacts; it does not "
        "substitute a generic maze/gridworld for the actual rack-and-GPU environment.")]
    story += [Spacer(1, 13 * mm)]
    cover_rows = [
        ("Project", "ThermalGPU - energy-aware GPU job placement and cooling control"),
        ("Team members / IDs", ", ".join(TEAM_MEMBERS)),
        ("Implementation basis", "ThermalGPUEnv, F2 tabular RL and ensembles, GUI, and implemented bonus modules F3-F6."),
        ("Report date", date.today().strftime("%d %B %Y")),
        ("Reproduction", "Run: .venv/Scripts/python.exe scripts/generate_final_report.py"),
    ]
    story += [kv_table(cover_rows), Spacer(1, 9 * mm)]
    story += [para("Submission note", "H2x"), para(
        "The course requirements PDF contains generic examples of a 2D maze with obstacles, resources, and goals. "
        "ThermalGPU instead models a data center. The report maps the rubric's state, action, reward, transition, "
        "agent behavior, and GUI evidence to racks, GPUs, queued jobs, cooling, tariffs, and service-level metrics.")]
    story += [PageBreak()]

    # Executive summary and submission evidence status.
    story += [para("Executive Summary", "H1x"), para(
        "ThermalGPU models a 4-rack x 8-GPU cluster over a 24-hour simulated episode. Its control policy jointly "
        "chooses job placement/defer and cooling. The project combines an exact-step RC thermal model, synthetic "
        "and Alibaba-trace workloads, tabular Q-learning variants, ensembles, cooperative MARL, online adaptation, "
        "hierarchical control, and a live GUI.")]
    story += [bullet("Best full-project benchmark reward in the stored F3 comparison is the heuristic greedy_best_fit baseline: -124.30 +/- 0.36, 100% job-completion SLA, zero throttled GPU-steps, PUE 1.316 (2 seeds).")]
    story += [bullet("Among the trained F2 checkpoints evaluated on the default environment, Q-Averaging scores -165.09 on average, ahead of Q-Learning (-181.13), SARSA (-181.38), Expected SARSA (-177.21), and Majority Voting (-205.06); these are three-seed means without reported standard deviations.")]
    story += [bullet("HRL evaluation records -179.35 mean reward, 100% SLA and zero throttling across 20 episodes. F5 online drift adaptation improves post-drift return by +25.67 +/- 7.79 over the frozen baseline in three paired seeds.")]
    story += [callout("Evidence limits: benchmark protocols differ across F1/F2/F3/F4/F5; report results within their evaluation settings and do not rank unlike cluster sizes, episode horizons, or seed counts as a single controlled experiment.", PALE)]
    story += [para("Evidence and items to complete before final ZIP", "H2x")]
    story += [bullet("No GUI/environment screenshot files were found under docs/ or assets/. Labeled screenshot slots are included below; add real captures using the filenames printed in each slot, then rerun the generator.")]
    story += [bullet("Team member names and student IDs were not supplied. Replace the cover's marked field with verified identities.")]
    story += [bullet("The required demo videos (Main_Demo.mp4 and Bonus_Demo.mp4) are separate submission deliverables and are not generated by this report script.")]
    story += [PageBreak()]

    # Section 1.
    story += section_title("1", "Environment Design and RL Formulation", "The MDP is the live ThermalGPUEnv interface, not a gridworld abstraction.")
    story += [kv_table([
        ("Cluster", "4 racks x 8 GPUs = 32 GPUs; rack indices 0-1 form Zone A and 2-3 form Zone B in the four-rack GUI/API grouping."),
        ("Episode", "1,440 steps x 60 seconds = 24 simulated hours; configured in configs/default.yaml."),
        ("Thermal model", "Per-GPU lumped RC heat balance, rack inlet recirculation, fan-law cooling energy, throttle hysteresis and thermal trip."),
        ("Workloads", "Synthetic Poisson arrivals / geometric durations or replayed preprocessed Alibaba GPU traces."),
    ])]
    story += [para("Formal MDP", "H2x"), para(
        "The environment is represented as M = (S, A, R, P, gamma). S contains the system state; A is a joint placement/cooling action; R is the weighted operating reward; P is the stochastic transition induced by workload arrivals, job progress, thermal dynamics, and scheduled events. The course template calls this (S, A, R, P); gamma is shown explicitly for the discounted RL objectives.")]
    mdp_rows = [
        [para("Component", "TableHeadx"), para("ThermalGPU implementation", "TableHeadx")],
        [para("Observation S", "TableCellBoldx"), para("Continuous observation: normalized temperature, utilization and status for each of 32 GPUs; 4 rack cooling values; queue length; head-job duration/utilization; ambient temperature; normalized time. Discrete state is per rack (max-temp bin, load bin), queue bin, and cooling index. See src/env/thermal_env.py and src/env/state_discretizer.py.", "TableCellx")],
        [para("Action A", "TableCellBoldx"), para("Default MultiDiscrete([5, 4]): place the head job on one of 4 racks or defer (5 scheduler choices), plus one of four global cooling levels [0.25, 0.5, 0.75, 1.0]. With per-rack cooling enabled, one cooling index is added per rack.", "TableCellx")],
        [para("Reward R", "TableCellBoldx"), para("Negative IT+cooling energy in kWh, throttled GPU-steps, thermal violations, queued jobs, dropped jobs and invalid placements, plus a completed-job bonus. Default weights: 1.0, 0.05, 5.0, 0.01, 2.0, 0.1 and 0.1 respectively.", "TableCellx")],
        [para("Transition P", "TableCellBoldx"), para("Jobs arrive and progress; rack/GPU temperatures advance under the RC model; status transitions can throttle or trip GPUs; adaptive events and injected drift can change conditions. Sources: src/env/physics_model.py, src/env/workload.py, src/env/adaptive_controller.py.", "TableCellx")],
        [para("Termination", "TableCellBoldx"), para("Episode truncates at max_steps=1440. Environment can terminate early when a finite trace workload is exhausted and all queued/running work has drained.", "TableCellx")],
    ]
    story += [styled_table(mdp_rows, [31 * mm, BODY_W - 31 * mm])]
    story += [para("Thermal dynamics and objective", "H2x")]
    story += [para("RC heat balance: C dT/dt = P(util) - k(cooling) (T - T_inlet); P = P_idle + (P_max - P_idle) util_effective; k = k_passive + k_cooling cooling_level. The simulator advances this with an analytic exponential update. Cooling energy follows P_cool = P_cool,max x cooling_level^3. At 83 C a GPU throttles; at 95 C it trips offline.", "Bodyx")]
    story += [para("r_t = - (energy_kWh x w_energy + throttled_GPU_steps x w_throttle + violations x w_violation + queued_jobs x w_wait + dropped_jobs x w_drop + invalid x w_invalid) + completed_jobs x w_complete", "Equationx")]
    story += [para("One transition example", "H2x")]
    story += [para("If a job is waiting, the agent selects action [1, 3]: place the head job on Rack 1 and select cooling index 3 (level 1.0). ThermalGPUEnv.step applies cooling, schedules the job if the rack mask allows it, advances workload/physics by 60 seconds, computes reward terms, and returns the next observation and info. Rack load and temperature bins may rise; the queue may shrink; the returned reward reflects that step's measured energy, throttling, SLA-related events and completions. This is the actual project equivalent of the rubric's State -> Action -> Reward -> Next State example.")]
    story += [screenshot_or_placeholder("assets/submission/thermalgpu_environment_initial.png", "Capture the running initial floorplan: four racks, GPU availability, temperatures, zones, cooling and queue. Save a genuine application screenshot here.", height=45 * mm)]
    story += [PageBreak()]

    # Section 2.
    story += section_title("2", "Three Challenging Environment Features", "Three implemented challenges create meaningful, interacting decisions.")
    challenge_rows = [
        [para("Challenge", "TableHeadx"), para("How it works", "TableHeadx"), para("Effect on the policy", "TableHeadx")],
        [para("Multi-objective energy, heat and SLA", "TableCellBoldx"), para("Reward trades IT/cooling kWh against throttling, trips, queued/dropped jobs and completions. GPU thermal inertia, recirculation, hysteresis and cooling fan power create delayed effects.", "TableCellx"), para("Overcooling improves temperature but raises PUE; undercooling saves fans but can throttle GPUs and harm throughput. One-step decisions affect later temperatures.", "TableCellx")],
        [para("Non-stationarity and changing conditions", "TableCellBoldx"), para("Workloads vary stochastically or replay Alibaba traces. Optional TariffConfig changes the energy price by time of use. AdaptiveConfig schedules ambient shifts, cooling failures, load spikes and GPU maintenance; DriftInjector injects mid-run rack/heat/load shifts.", "TableCellx"), para("A stationary policy can become stale. The agent must react to changing heat, capacity, workload and energy price; F5 detects drift and boosts online learning.", "TableCellx")],
        [para("Large combinatorial state/action space", "TableCellBoldx"), para("The default discrete table has 10 dimensions with four bins each (4^10 = 1,048,576 states) and 20 joint actions (5 placement/defer choices x 4 global cooling choices). Strict masks exclude invalid rack placements.", "TableCellx"), para("Sparse tabular learning is sample-inefficient at full scale. F2 trains on a smaller 2-rack/4-GPU benchmark; saved checkpoints are evaluated separately on the default environment.", "TableCellx")],
    ]
    story += [styled_table(challenge_rows, [38 * mm, 73 * mm, BODY_W - 111 * mm])]
    story += [para("Captured Environment & Challenge Evidence", "H2x")]
    screenshot_w = (BODY_W - 6 * mm) / 2
    story += [Table([
        [screenshot_or_placeholder("assets/submission/challenge_energy_thermal_sla.png", "Capture a real high-load episode showing energy, rack temperature, throttling and SLA telemetry.", screenshot_w, 44 * mm), screenshot_or_placeholder("assets/submission/challenge_adaptive_drift.png", "Capture the cooling fault, heatwave, load shift or adaptive event visible in the running system.", screenshot_w, 44 * mm)],
        [screenshot_or_placeholder("assets/submission/challenge_state_action_mask.png", "Capture a state/action example, including the available rack targets and valid-action mask.", screenshot_w, 44 * mm), screenshot_or_placeholder("assets/submission/challenge_dynamic_tariff.png", "Capture peak/off-peak tariff telemetry if the optional tariff is enabled.", screenshot_w, 44 * mm)],
    ], colWidths=[screenshot_w, screenshot_w], style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))]
    story += [para("No maze obstacles or collectible resources exist in ThermalGPU; available GPUs and queued jobs are the project-specific capacity/resource mechanics.", "Smallx")]
    story += [PageBreak()]

    # Section 3.
    story += section_title("3", "Core Tabular RL Algorithms (F2) and Training", "Three complementary temporal-difference updates share an action mask and benchmark protocol.")
    algo_rows = [
        [para("Algorithm", "TableHeadx"), para("One-step target", "TableHeadx"), para("Role", "TableHeadx")],
        [para("Q-Learning", "TableCellBoldx"), para("y = r + gamma max_a' Q(s', a')", "TableCellx"), para("Off-policy: bootstraps from the greedy valid next action; learns a greedy target while exploring.", "TableCellx")],
        [para("SARSA", "TableCellBoldx"), para("y = r + gamma Q(s', a')", "TableCellx"), para("On-policy: uses the next action actually sampled by epsilon-greedy exploration.", "TableCellx")],
        [para("Expected SARSA", "TableCellBoldx"), para("y = r + gamma sum_a' pi(a'|s') Q(s', a')", "TableCellx"), para("Uses the expectation under the epsilon-greedy policy; reduces sampling variance compared with SARSA.", "TableCellx")],
    ]
    story += [styled_table(algo_rows, [31 * mm, 68 * mm, BODY_W - 99 * mm])]
    story += [para("All use Q(s,a) <- Q(s,a) + alpha [y - Q(s,a)]. Benchmark settings in src/eval/benchmark_runner.py: alpha=0.2, gamma=0.9, epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.995 per episode, queue_potential=0.2, sparse Q tables, and valid-action masking. Training checkpoint metadata records 800 episodes for the shipped F2 tabular checkpoints. The plotted docs/f2_benchmark_* figures describe the separate 6-seed, 400-episode, 2-rack x 4-GPU benchmark in configs/f2_benchmark.yaml.")]
    story += [para("Measured F2 benchmark comparison (six seeds, small benchmark environment)", "H2x")]
    f2rows = [
        [para(x, "TableHeadx") for x in ["Agent", "Return mean +/- SD", "SLA", "Throttle GPU-steps", "Energy kWh", "PUE"]],
        [para(x, "TableCellx") for x in ["Q-Averaging", "-12.76 +/- 2.00", "1.000", "19.2", "16.98", "1.55"]],
        [para(x, "TableCellx") for x in ["Q-Learning", "-12.83 +/- 1.86", "1.000", "27.0", "16.65", "1.52"]],
        [para(x, "TableCellx") for x in ["SARSA", "-13.13 +/- 1.33", "1.000", "22.0", "17.17", "1.57"]],
        [para(x, "TableCellx") for x in ["Majority Voting", "-13.22 +/- 2.17", "1.000", "35.5", "16.63", "1.52"]],
        [para(x, "TableCellx") for x in ["Expected SARSA", "-13.37 +/- 1.91", "1.000", "29.2", "17.05", "1.55"]],
        [para(x, "TableCellx") for x in ["coolest_rack", "-13.42 +/- 1.58", "1.000", "0", "18.69", "1.70"]],
        [para(x, "TableCellx") for x in ["greedy_best_fit", "-13.49 +/- 1.58", "1.000", "0", "18.75", "1.71"]],
    ]
    story += [styled_table(f2rows, [33 * mm, 31 * mm, 15 * mm, 33 * mm, 22 * mm, 16 * mm])]
    story += [para("Source: docs/F2_API.md. The return differences are modest; Expected SARSA is effectively level with the heuristic baselines within seed variation. The Q-averaging ensemble and Q-Learning are the strongest reported F2 results. The following figures are embedded from the repository.", "Smallx")]
    story += [PageBreak(), para("F2 Training and Benchmark Plots", "H1x")]
    story += [plot_grid([
        ("docs/f2_benchmark_learning_curves.png", "F2 training learning curves, six seeds."),
        ("docs/f2_benchmark_success_rate_curves.png", "F2 success / SLA rate learning curves (window=10)."),
        ("docs/f2_benchmark_return.png", "F2 episode-return comparison."),
        ("docs/f2_benchmark_energy.png", "F2 energy comparison."),
        ("docs/f2_benchmark_energy_vs_violations.png", "Energy cost versus thermal SLA violations."),
    ], img_w=75 * mm, img_h=48 * mm)]
    story += [PageBreak()]

    # Section 4.
    story += section_title("4", "Ensemble Methods and GUI Live Decision Panel", "Ensembles reuse the same trained base Q tables; the GUI exposes policy suggestions while the simulation runs.")
    story += [para("Q-Averaging", "H2x"), para("Each base agent scores the valid actions in the current state. Q values are min-max normalized per member, then combined with equal weights and averaged; the highest combined score is selected. Normalization prevents a member with a numerically larger Q scale from dominating. Members that have not visited the state are skipped.")]
    story += [para("Majority Voting", "H2x"), para("Each member casts one weighted vote for its greedy valid action. The highest vote total wins; ties resolve deterministically by weight and then lowest action index. The JSON manifests point to the same three Q-Learning, SARSA, and Expected SARSA checkpoints, avoiding duplicated model payloads.")]
    story += [para("Live decision panel", "H2x"), para("src/gui/agent_bridge.py loads available F2 checkpoints into the registered agents. src/gui/floorplan_app.py updates the panel on each action with ensemble member suggestions and weights. The application also displays rack temperatures/utilization/cooling, job queue, tariff, and HRL metadata when available.")]
    story += [para("Illustrative vote (not a logged benchmark trace)", "H2x")]
    story += [callout("If the three base agents suggest placement actions Rack 2, Rack 2 and Rack 3, majority voting chooses Rack 2. Q-Averaging instead compares each member's normalized valid-action values and selects the highest weighted mean. The exact live suggestions vary by current state; the illustration is not presented as captured runtime evidence.", PALE)]
    story += [Spacer(1, 4 * mm)]
    story += [Table([
        [screenshot_or_placeholder("assets/submission/thermalgpu_gui_main.png", "Main GUI screenshot: floorplan, agent selector, Start/Pause/Reset controls and current environment state.", screenshot_w, 48 * mm), screenshot_or_placeholder("assets/submission/thermalgpu_gui_live_decision_panel.png", "Live Decision Panel screenshot: member suggestions, ensemble decision and resulting action.", screenshot_w, 48 * mm)],
    ], colWidths=[screenshot_w, screenshot_w], style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 2),
    ]))]
    story += [para("To replace these slots, save screenshots at the exact asset paths shown in the boxes and rerun scripts/generate_final_report.py.", "Smallx")]
    story += [PageBreak()]

    # Section 5.
    story += section_title("5", "Results and Performance Comparison", "Reported values retain each artifact's evaluation protocol and sample size.")
    story += [callout("Definitions: return is the undiscounted episode reward. SLA is job-completion rate unless otherwise stated. Throttle is throttled GPU-steps. PUE = total facility energy / IT energy. 1,440 is the configured default episode cap; when the artifact does not store a measured mean step count, the table says so rather than claiming the cap was the observed mean.", PALE)]
    story += [Spacer(1, 3 * mm)]
    rows = [[para(h, "TableHeadx") for h in ["Feature / model", "Evaluation set", "Mean return", "SLA / success", "Steps", "Throttle GPU-steps", "Energy kWh / PUE"]]]
    data = [
        ("F1 random", "F1_API.md, seeds 0-1", "-218.7", "N/R", "1440 cap; mean N/R", "1312", "196.8 / 1.42"),
        ("F1 round_robin", "F1_API.md, seeds 0-1", "-147.5", "N/R", "1440 cap; mean N/R", "0", "204.9 / 1.48"),
        ("F1 coolest_first", "F1_API.md, seeds 0-1", "-147.3", "N/R", "1440 cap; mean N/R", "0", "204.8 / 1.48"),
        ("F1 coolest_first_max_cooling", "F1_API.md, seeds 0-1", "-225.4", "N/R", "1440 cap; mean N/R", "0", "282.9 / 2.04"),
        ("F2 Q-Learning", "default env, 3 seeds", "-181.13", "100%", "1440 cap; mean N/R", "953.0", "191.26 / 1.361"),
        ("F2 SARSA", "default env, 3 seeds", "-181.38", "100%", "1440 cap; mean N/R", "960.3", "191.37 / 1.362"),
        ("F2 Expected SARSA", "default env, 3 seeds", "-177.21", "100%", "1440 cap; mean N/R", "881.0", "191.26 / 1.361"),
        ("F2 Q-Averaging", "default env, 3 seeds", "-165.09", "100%", "1440 cap; mean N/R", "636.3", "191.81 / 1.365"),
        ("F2 Majority Voting", "default env, 3 seeds", "-205.06", "100%", "1440 cap; mean N/R", "1563.3", "185.72 / 1.322"),
        ("F3 cooperative MARL", "stored benchmark, 2 seeds", "-207.18 +/- 9.34", "100% job + thermal", "1440.0", "948 +/- 227", "214.33 / 1.530"),
        ("F4 HRL", "hrl_eval.json, 20 episodes", "-179.35", "100%", "1440 cap; mean N/R", "0", "N/R"),
        ("F5 frozen", "combined drift, 3 seeds", "-195.63 +/- 5.40 post", "100% post", "N/R in summary", "1547.68 post", "N/R"),
        ("F5 online static", "combined drift, 3 seeds", "-177.91 +/- 6.06 post", "99.94% post", "N/R in summary", "967.96 post", "N/R"),
        ("F5 online + drift", "combined drift, 3 seeds", "-169.96 +/- 13.01 post", "100% post", "N/R in summary", "1041.70 post", "N/R"),
    ]
    for row in data:
        rows.append([para(str(v), "TableCellx") for v in row])
    story += [styled_table(rows, [28 * mm, 27 * mm, 27 * mm, 22 * mm, 23 * mm, 23 * mm, 26 * mm])]
    story += [para("F2 default-environment checkpoint evaluation values above are three-seed means from seeds 10000-10002; standard deviations were not printed by that evaluation. The F1 reference values are from docs/F1_API.md. F3 values are mean +/- SD over two seeds; F4 is the 20-episode saved evaluation; F5 post-drift values are mean +/- SD over three paired seeds. Their settings differ, so cross-feature comparisons are descriptive, not a single paired leaderboard.", "Smallx")]
    story += [PageBreak(), para("Interpretation", "H1x")]
    story += [bullet("Q-Averaging outperforms each single tabular checkpoint in the three-seed default-env checkpoint evaluation (less negative return and fewer throttled GPU-steps than the individual F2 agents). It benefits from complementary value estimates, but still has 636.3 throttled GPU-steps on average; it does not eliminate throttling.")]
    story += [bullet("HRL's manager selects operating modes over temporally extended options, and the low-level executor controls placement/cooling. Its stored evaluation reaches 100% SLA with zero throttling; compare reward/PUE only with awareness of the different evaluation protocol.")]
    story += [bullet("F5 drift-aware online learning gained +25.67 +/- 7.79 post-drift reward over frozen across all three seeds and reduced throttled GPU-steps by about 506 on average. Versus online_static the reward gain is +7.95 +/- 13.43 and only two of three seeds are better, so evidence for extra benefit from drift-triggered adaptation is limited.")]
    story += [bullet("Best stored full-project reward is the F3 benchmark's greedy_best_fit heuristic (-124.30 +/- 0.36, 100% SLA, no throttling, PUE 1.316); it is a non-learning baseline and should not be described as the best learned RL model.")]
    story += [PageBreak()]

    # Section 6.
    story += section_title("6", "Bonus Features (Bonuses 1-5)", "Implemented extensions connect control, perception, adaptation, and the operator interface.")
    story += [para("Bonus 1 - Voice Control and GUI (F6)", "H2x"), para("The saved models/voice_hmm_v2.pkl contains a NumPy/SciPy left-to-right Gaussian Mixture HMM bank. Audio is converted to 39-dimensional MFCC features (13 coefficients plus delta and delta-delta); each command model is trained by Baum-Welch and scored by length-normalized log likelihood. The six supported commands are cool, eco, boost, hold, status, and reset. The GUI maps recognized commands to cooling overrides, status readouts and controls. Offline TTS alerts use Windows System.Speech via isolated PowerShell utterances and a background queue worker. Exact voice classification accuracy is not stored in the checkpoint; the dataset directory was not present at report generation, so no accuracy is claimed.")]
    story += [para("Bonus 2 - Cooperative Multi-Agent RL (F3)", "H2x"), para("PettingZoo ThermalParallelEnv exposes scheduler and cooling agents. The scheduler places or defers jobs under an action mask; the cooling agent selects cooling for zones. The benchmark's cooperative pair is evaluated alongside reactive/balanced HVAC and heuristic placement baselines. Stored cooperative result: return -207.18 +/- 9.34, PUE 1.530 +/- 0.048, 100% job and thermal SLA, and 948 +/- 227 throttled GPU-steps over two seeds.")]
    story += [plot_grid([
        ("results/f3_marl_benchmark_learning_curves.png", "F3 cooperative MARL learning curves."),
        ("results/f3_marl_benchmark_return.png", "F3 return comparison."),
        ("results/f3_marl_benchmark_cooling_energy.png", "F3 cooling and IT energy breakdown."),
        ("results/f3_marl_benchmark_peak_temp.png", "F3 peak rack temperature comparison."),
    ], img_w=75 * mm, img_h=46 * mm)]
    story += [PageBreak()]
    story += section_title("6 (continued)", "Online Adaptation, Adaptive Conditions, and HRL", "The remaining bonuses add reaction to drift, controlled scenario changes, and temporal abstraction.")
    story += [para("Bonus 3 - Online RL and concept drift (F5)", "H2x"), para("F5 begins from a pretrained Q-learning policy, then compares frozen, online_static and online_drift arms during a combined rack fault, heatwave and workload shift. DriftMonitor uses a Page-Hinkley detector (block size 10, warmup 30, reference 90 blocks, delta 2, threshold 20, cooldown 1000). Online adaptation boosts epsilon from 0.05 to 0.30 and learning rate from 0.10 to 0.30 with a 1000-step half-life when triggered. The saved benchmark detected drift with no false alarms in the three-seed summary; online_drift improved post-drift reward by +25.67 +/- 7.79 over frozen.")]
    story += [plot_grid([
        ("results/f5_online_rl_episode_return.png", "F5 episodic post-drift return across the three arms."),
        ("results/f5_online_rl_reward_curve.png", "F5 online reward curve around the drift event."),
        ("results/f5_online_rl_summary.png", "F5 benchmark summary visualization."),
    ], img_w=75 * mm, img_h=47 * mm)]
    story += [para("Bonus 4 - Adaptive environment", "H2x"), para("AdaptiveConfig and EventScheduler in src/env/adaptive_controller.py vary ambient temperature through a day/night cycle and schedule ambient shifts, cooling failures, load spikes and GPU maintenance/offline events. AutoDifficultyController in src/env/auto_difficulty.py adjusts difficulty automatically across episodes using rolling Average Reward and Success Rate.")]
    b4_path = ROOT / "results" / "b4_adaptive_vs_fixed_summary.json"
    if b4_path.exists():
        b4 = json.loads(b4_path.read_text(encoding="utf-8"))
        b4_rows = [["Regime", "Return (mean +/- std)", "Success Rate", "Throttled Steps", "Final Difficulty"]]
        for arm_key, label in [("fixed_difficulty", "Fixed (0.5)"), ("adaptive_auto_difficulty", "Adaptive Auto-Difficulty")]:
            d = b4[arm_key]
            b4_rows.append([label, f"{d['episode_reward_mean']:.2f} +/- {d['episode_reward_std']:.2f}", f"{d['success_rate_mean']*100:.1f}%", f"{d['throttled_gpu_steps_mean']:.1f}", f"{d['final_difficulty_mean']:.2f}"])
        story += [styled_table(b4_rows, [44 * mm, 38 * mm, 24 * mm, 28 * mm, 26 * mm])]
    if (ROOT / "results" / "b4_adaptive_vs_fixed.png").exists():
        story += [plot_grid([("results/b4_adaptive_vs_fixed.png", "B4 Fixed vs. Adaptive auto-difficulty benchmark.")], img_w=155 * mm, img_h=62 * mm)]
    story += [para("Bonus 5 - Hierarchical RL (F4)", "H2x"), para("The High-Level Manager chooses among ECO_POWER_CAP, BALANCED_SLA and MAX_THROUGHPUT options. The Low-Level Executor selects placement and cooling actions under the official action mask. The Semi-MDP wrapper accumulates discounted option reward R_option = sum(k=0..tau-1) gamma^k r_(t+k), tracks duration tau, and permits early option termination. Checkpoints are models/hrl_manager.npy and models/hrl_executor.npy.")]
    f4_path = ROOT / "results" / "f4_hrl_vs_flat_summary.json"
    if f4_path.exists():
        f4 = json.loads(f4_path.read_text(encoding="utf-8"))
        f4_rows = [["Agent", "Return (mean +/- std)", "SLA Rate", "Throttled Steps", "PUE"]]
        for k, d in f4["agents"].items():
            f4_rows.append([k, f"{d['episode_reward_mean']:.2f} +/- {d['episode_reward_std']:.2f}", f"{d['sla_rate_mean']*100:.1f}%", f"{d['throttled_gpu_steps_mean']:.1f}", f"{d['pue_mean']:.3f}"])
        story += [styled_table(f4_rows, [42 * mm, 40 * mm, 22 * mm, 28 * mm, 20 * mm])]
    if (ROOT / "results" / "f4_hrl_vs_flat_comparison.png").exists():
        story += [plot_grid([("results/f4_hrl_vs_flat_comparison.png", "B5 paired HRL vs. flat agents benchmark (seeds 100..119).")], img_w=155 * mm, img_h=62 * mm)]
    story += [PageBreak(), para("Bonus Evidence Screenshots", "H1x"), para("Add real captures at the paths indicated below. The generator replaces each placeholder automatically when the image exists.", "Smallx")]
    story += [Table([
        [screenshot_or_placeholder("assets/submission/thermalgpu_bonus_voice.png", "Capture recognized voice command and resulting GUI action/audio alert.", screenshot_w, 39 * mm), screenshot_or_placeholder("assets/submission/thermalgpu_bonus_marl.png", "Capture both scheduler and cooling agents operating in the same episode.", screenshot_w, 39 * mm)],
        [screenshot_or_placeholder("assets/submission/thermalgpu_bonus_online_drift.png", "Capture the drift event, detection/adaptation, and online-vs-frozen behavior.", screenshot_w, 39 * mm), screenshot_or_placeholder("assets/submission/thermalgpu_bonus_hrl.png", "Capture the selected HRL mode, executor action and subsequent option state.", screenshot_w, 39 * mm)],
    ], colWidths=[screenshot_w, screenshot_w], style=TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))]
    story += [PageBreak()]

    # Final checklist and reproducibility.
    story += [para("Reproducibility and Submission Checklist", "H1x")]
    story += [para("The generator embeds the repository benchmark plots and reads the stored F3, F4 and F5 result JSON files when generating this report. It never trains an agent or modifies project source code. Run the GUI using the repository's saved checkpoints for demo capture; no retraining is needed for the supplied F2/F3/F4/F5 model artifacts.")]
    checklist = [
        ("Final report", "Final_Report.pdf (this file)"),
        ("Source code", "src/env/, src/agents/, src/hrl/, src/marl/, src/online_rl/, src/gui/, src/voice/, scripts/"),
        ("Trained models", "models/ checkpoint files; include the actual saved files in the ZIP"),
        ("Main demo video", "Recorded under Videos/Base/ (rename to Main_Demo.mp4 in the final ZIP)"),
        ("Bonus demo video", "Recorded under Videos/Bonus/ (rename to Bonus_Demo.mp4 in the final ZIP)"),
        ("Screenshots", "Capture the named assets/submission/*.png files shown in the placeholders and rerun the generator"),
        ("Team identity", "Add all names and student IDs to the cover and ZIP filename"),
    ]
    story += [kv_table(checklist)]
    story += [para("Key implementation references", "H2x")]
    refs = [
        "src/env/thermal_env.py; src/env/physics_model.py; src/env/workload.py; src/env/state_discretizer.py",
        "src/env/adaptive_controller.py; src/online_rl/drift_injector.py; src/online_rl/drift_detector.py",
        "src/agents/tabular/; src/agents/ensemble/; src/eval/benchmark_runner.py",
        "src/marl/pettingzoo_env.py; src/marl/marl_trainer.py; src/hrl/semi_mdp_wrapper.py",
        "src/gui/agent_bridge.py; src/gui/floorplan_app.py; src/voice/gmm_hmm_model.py; src/voice/train_model.py",
        "docs/F1_API.md; docs/F2_API.md; results/f3_marl_benchmark_summary.json; results/f5_online_rl_summary.json; results/hrl_eval.json",
        "Final_Project_Submission_Requirements.pdf",
    ]
    story += [bullet(ref) for ref in refs]
    story += [Spacer(1, 4 * mm), callout("Before creating the submission ZIP: replace the screenshot slots with real captures, add verified member names/IDs, record the required demos, and ensure every checkpoint/config/data dependency needed by the evaluator is included.", PALE)]
    return story


def main() -> int:
    required = [
        "docs/f2_benchmark_learning_curves.png",
        "results/f3_marl_benchmark_summary.json",
        "results/f5_online_rl_summary.json",
        "results/hrl_eval.json",
    ]
    missing = [f for f in required if not (ROOT / f).exists()]
    if missing:
        raise FileNotFoundError("Missing report inputs: " + ", ".join(missing))
    # Load/validate structured result artifacts before building the report.
    for rel in ("results/f3_marl_benchmark_summary.json", "results/f5_online_rl_summary.json", "results/hrl_eval.json"):
        load_json(rel)

    doc = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4,
        rightMargin=17 * mm, leftMargin=17 * mm,
        topMargin=18 * mm, bottomMargin=16 * mm,
        title="ThermalGPU Final Project Report",
        author="ThermalGPU Project Team",
        subject="Sections 1-6: environment, RL algorithms, ensembles, results and bonuses",
    )
    doc.build(make_story(), onFirstPage=header_footer, onLaterPages=header_footer)
    if not OUTPUT.exists() or OUTPUT.stat().st_size <= 0:
        raise RuntimeError("PDF was not created or is empty")
    print(f"Created: {OUTPUT}")
    print(f"Size: {OUTPUT.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
