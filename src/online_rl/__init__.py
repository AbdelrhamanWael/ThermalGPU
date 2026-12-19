"""Feature 5: online reinforcement learning and mid-run drift adaptation (Bonus 3).

    from src.online_rl import DriftInjector, make_drift_config, OnlineLearner

* :mod:`~src.online_rl.drift_injector`   -- mid-run drift wrapper around ``ThermalGPUEnv``
* :mod:`~src.online_rl.drift_detector`   -- Page-Hinkley / rolling z-score detectors + monitor
* :mod:`~src.online_rl.online_learner`   -- frozen / continual agent with drift-triggered adaptation
* :mod:`~src.online_rl.online_benchmark` -- multi-seed frozen-vs-online benchmark and plots
"""

from .drift_detector import (
    DEFAULT_SIGNALS,
    DriftDetector,
    DriftMonitor,
    MonitorConfig,
    PageHinkleyDetector,
    RollingZScoreDetector,
    SignalSpec,
)
from .drift_injector import (
    NEUTRAL_DRIFT,
    SCENARIOS,
    DriftConfig,
    DriftInjector,
    make_drift_config,
)
from .online_learner import MODES, AdaptationConfig, OnlineLearner

_BENCHMARK_NAMES = ("ARMS", "BenchmarkConfig", "compute_run_metrics", "recovery_time",
                    "run_online_benchmark")


def __getattr__(name):
    # Lazy: keeps ``python -m src.online_rl.online_benchmark`` free of runpy warnings.
    if name in _BENCHMARK_NAMES:
        from . import online_benchmark
        return getattr(online_benchmark, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ARMS",
    "DEFAULT_SIGNALS",
    "MODES",
    "NEUTRAL_DRIFT",
    "SCENARIOS",
    "AdaptationConfig",
    "BenchmarkConfig",
    "DriftConfig",
    "DriftDetector",
    "DriftInjector",
    "DriftMonitor",
    "MonitorConfig",
    "OnlineLearner",
    "PageHinkleyDetector",
    "RollingZScoreDetector",
    "SignalSpec",
    "compute_run_metrics",
    "make_drift_config",
    "recovery_time",
    "run_online_benchmark",
]
