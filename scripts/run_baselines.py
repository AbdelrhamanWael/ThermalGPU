"""Evaluate the baseline policies on a config and print a comparison table.

    python scripts/run_baselines.py --config configs/default.yaml --seeds 0 1 2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.baselines import BASELINES, evaluate  # noqa: E402
from src.config import load_yaml, make_env  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    raw = load_yaml(args.config)
    raw.pop("logging", None)          # no per-step CSV for the comparison
    env, _ = make_env(raw)
    cols = ["return", "jobs_completed", "violations", "throttle_gpu_steps",
            "energy_kwh", "pue", "mean_wait", "final_queue"]
    widths = [max(len(c), 9) + 2 for c in cols]
    print(f"{'policy':28s}" + "".join(f"{c:>{w}s}" for c, w in zip(cols, widths)))
    for name, make in BASELINES.items():
        m = evaluate(env, make(), seeds=args.seeds)
        print(f"{name:28s}" + "".join(f"{m[c]:{w}.2f}" for c, w in zip(cols, widths)))


if __name__ == "__main__":
    main()
