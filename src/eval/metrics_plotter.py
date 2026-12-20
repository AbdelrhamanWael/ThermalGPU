"""Publication-ready plots for the F2 benchmarks (headless, PNG output).

    from src.eval import metrics_plotter
    metrics_plotter.plot_all(summary, curves, "results", "f2_benchmark")

``summary`` is ``run_benchmark``'s per-agent mean/std dict and ``curves`` maps
an agent name to a list of per-episode return lists (one per seed). Figures are
written to ``<out_dir>/<name>_<what>.png`` and never opened on screen, so this
works on a headless CI box.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Optional, Sequence

import numpy as np


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _smooth(values: Sequence[float], window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if window <= 1 or values.size < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def plot_learning_curves(curves: Mapping[str, Sequence[Sequence[float]]], path,
                         *, window: int = 10, ci: float = 0.95):
    """Mean learning curve per agent with a ``ci`` confidence band across seeds."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    for name, runs in curves.items():
        if not runs:
            continue
        stacked = np.vstack([_smooth(run, window) for run in runs])
        mean = stacked.mean(axis=0)
        if stacked.shape[0] > 1:
            std = stacked.std(axis=0, ddof=1)
            half = ci * std / np.sqrt(stacked.shape[0])
            ax.fill_between(np.arange(mean.size), mean - half, mean + half, alpha=0.2)
        ax.plot(mean, label=f"{name} (n={stacked.shape[0]})", linewidth=1.6)
    ax.set_xlabel(f"episode (moving average, window={window})")
    ax.set_ylabel("episode return")
    ax.set_title("F2 learning curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_success_rate_curves(
    histories: Mapping[str, Sequence[Sequence[float]]],
    output_path: str | Path,
    window: int = 10,
) -> Path:
    """Plot moving-average Success / SLA Rate curves with +/- 1 std band across seeds."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    for name, runs in histories.items():
        if not runs:
            continue
        stacked = np.vstack([_smooth(run, window) * 100.0 for run in runs])
        mean = stacked.mean(axis=0)
        if stacked.shape[0] > 1:
            std = stacked.std(axis=0, ddof=1)
            ax.fill_between(
                np.arange(mean.size),
                np.clip(mean - std, 0.0, 100.0),
                np.clip(mean + std, 0.0, 100.0),
                alpha=0.2,
            )
        ax.plot(mean, label=f"{name} (n={stacked.shape[0]})", linewidth=1.6)
    ax.set_xlabel(f"Episode (moving average, window={window})")
    ax.set_ylabel("Success / SLA Rate (%)")
    ax.set_ylim(-2.0, 105.0)
    ax.set_title("F2 Success / SLA Rate Learning Curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_metric_comparison(summary: Mapping[str, Mapping], path, *, metric: str = "return",
                           ylabel: Optional[str] = None, title: Optional[str] = None):
    """Bar chart of one metric with its standard deviation across seeds."""
    plt = _pyplot()
    names = list(summary)
    values = [summary[name][metric] for name in names]
    errors = [summary[name].get(f"{metric}_std", 0.0) for name in names]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    positions = np.arange(len(names))
    ax.bar(positions, values, yerr=errors, capsize=3, color="#4A7BA7")
    ax.set_xticks(positions)
    ax.set_xticklabels(names, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel(ylabel or metric)
    ax.set_title(title or f"F2 {metric} (mean +/- std over seeds)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_energy_vs_violations(summary: Mapping[str, Mapping], path):
    """Scatter of cooling+IT energy against thermal violations per agent."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=140)
    for name, stats in summary.items():
        ax.scatter(stats["energy_kwh"], stats["violations"], s=45)
        ax.annotate(name, (stats["energy_kwh"], stats["violations"]),
                    textcoords="offset points", xytext=(4, 4), fontsize=7)
    ax.set_xlabel("energy (kWh per episode)")
    ax.set_ylabel("thermal violations")
    ax.set_title("F2 energy vs thermal safety")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)


def plot_all(summary: Mapping[str, Mapping], curves: Mapping[str, Sequence[Sequence[float]]],
             out_dir: str | Path = "results", name: str = "f2_benchmark") -> list:
    """Write every F2 figure; returns the paths that were created."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if curves:
        written.append(plot_learning_curves(curves, out / f"{name}_learning_curves.png"))
    if summary:
        written.append(plot_metric_comparison(summary, out / f"{name}_return.png"))
        written.append(plot_metric_comparison(
            summary, out / f"{name}_energy.png", metric="energy_kwh",
            ylabel="kWh per episode", title="F2 energy cost (mean +/- std over seeds)"))
        written.append(plot_energy_vs_violations(summary, out / f"{name}_energy_vs_violations.png"))
    return written
