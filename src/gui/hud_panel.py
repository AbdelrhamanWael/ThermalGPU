"""HUD metric definitions and formatting for the floorplan top bar.

Headless-safe: pure data -> (text, colour) mapping, no tkinter imports.
"""
from __future__ import annotations

from typing import Any, Mapping

# Ordered (key, label) pairs shown in the top metric bar.
METRICS = [
    ("agent", "Agent"),
    ("step", "Step"),
    ("reward", "Total Reward"),
    ("success", "Success Rate"),
    ("sla", "SLA Rate"),
    ("queue", "Queue"),
    ("pue", "PUE"),
    ("throttled", "Throttled"),
    ("tariff", "Tariff"),
    ("hrl", "HRL Mode"),
]

TEXT = "#e6e9ef"
MUTED = "#8a93a6"
GOOD = "#5be38a"
BAD = "#ff6b6b"
WARN = "#ffb020"
ACCENT = "#35c4ff"


def format_metrics(snapshot: Mapping[str, Any], *, agent_name: str = "-",
                   episodes: int = 0, successes: int = 0,
                   hrl_meta: Mapping[str, Any] | None = None) -> dict[str, tuple[str, str]]:
    """Return ``{key: (text, colour)}`` for every HUD metric."""
    step = f"{snapshot.get('step', 0)}/{snapshot.get('max_steps', '?')}"
    sla = float(snapshot.get("sla_rate", 1.0))
    tariff = str(snapshot.get("tariff", "n/a"))
    hrl = "-"
    if hrl_meta:
        mode = hrl_meta.get("active_hrl_mode")
        left = hrl_meta.get("steps_remaining_in_option")
        hrl = f"{mode} ({left})" if mode else "idle"
    return {
        "agent": (agent_name, ACCENT),
        "step": (step, TEXT),
        "reward": (f"{snapshot.get('total_reward', 0.0):.1f}", TEXT),
        "success": (f"{100 * successes / episodes:.0f}%" if episodes else "n/a",
                    GOOD if episodes and successes == episodes else TEXT),
        "sla": (f"{100 * sla:.0f}%", GOOD if sla >= 0.85 else (WARN if sla >= 0.5 else BAD)),
        "queue": (str(snapshot.get("queue_len", 0)), TEXT),
        "pue": (f"{snapshot.get('pue', 0.0):.2f}", TEXT),
        "throttled": (str(snapshot.get("throttled_gpus", 0)),
                      BAD if snapshot.get("throttled_gpus", 0) else GOOD),
        "tariff": (tariff, BAD if tariff == "Peak" else (GOOD if tariff == "Off-Peak" else MUTED)),
        "hrl": (hrl, ACCENT),
    }
