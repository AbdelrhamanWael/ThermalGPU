"""Pure drawing helpers for the floorplan heatmap (no tkinter dependency).

Kept separate from ``floorplan_app`` so the colour mapping and rack layout can
be unit-tested headlessly.
"""
from __future__ import annotations

# GPU occupancy codes (must match src.gui.agent_bridge).
GPU_FREE = 0
GPU_RUNNING = 1
GPU_THROTTLED = 2
GPU_OFFLINE = 3

GPU_COLORS = {
    GPU_FREE: "#2c3340",
    GPU_RUNNING: "#4f9dff",
    GPU_THROTTLED: "#ffb020",
    GPU_OFFLINE: "#ff3b3b",
}

# F1 thermal thresholds (physics_model ThermalParams defaults).
T_THROTTLE = 83.0
T_MAX = 95.0


def temp_color(t: float) -> str:
    """green (<=55) -> yellow (70) -> orange (80) -> red (95+)."""
    stops = [(45, (46, 160, 90)), (65, (230, 200, 60)),
             (80, (240, 140, 40)), (95, (220, 40, 40))]
    if t <= stops[0][0]:
        c = stops[0][1]
    elif t >= stops[-1][0]:
        c = stops[-1][1]
    else:
        for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
            if t0 <= t <= t1:
                f = (t - t0) / (t1 - t0)
                c = tuple(int(a + (b - a) * f) for a, b in zip(c0, c1))
                break
    return "#%02x%02x%02x" % c


def throttle_state(temp: float) -> str | None:
    """'throttle' at >=83 C, 'shutdown' at >=95 C, else None (F1 physics)."""
    if temp >= T_MAX:
        return "shutdown"
    if temp >= T_THROTTLE:
        return "throttle"
    return None


def rack_layout(n_racks: int, canvas_width: int = 920,
                margin: int = 40, gap: int = 30,
                rack_h: int = 290, top: int = 120) -> dict:
    """Geometry for ``n_racks`` racks inside ``canvas_width`` pixels."""
    usable = canvas_width - 2 * margin - (n_racks - 1) * gap
    rack_w = max(90, min(180, usable // max(1, n_racks)))
    x0 = margin + max(0, (usable - n_racks * rack_w - (n_racks - 1) * gap) // 2)
    return {
        "rack_w": rack_w,
        "gap": gap,
        "x0": x0,
        "y0": top,
        "h": rack_h,
        "canvas_height": top + rack_h + 110,
    }


def gpu_grid(gpus_per_rack: int) -> tuple[int, int]:
    """(cols, rows) for the per-rack GPU occupancy grid."""
    cols = 2 if gpus_per_rack <= 8 else 4
    rows = -(-gpus_per_rack // cols)
    return cols, rows
