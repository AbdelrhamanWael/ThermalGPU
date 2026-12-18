"""Generate the small *made-up* trace sample used by the tests.

The rows follow the real pai_task_table / pai_job_table formats (headerless
CSV) but the values are random, not real Alibaba data. A few rows are
deliberately broken so the parser's cleaning is tested.

    python scripts/make_sample_trace.py
"""

import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "tests" / "data"


def main(n_jobs: int = 80, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks, jobs = [], []
    t = 1_000_000.0
    for i in range(n_jobs):
        name = f"job{i:04d}"
        t += float(rng.exponential(600))
        submit = round(t)
        start = submit + int(rng.integers(0, 300))
        dur = int(rng.integers(120, 4 * 3600))
        status = "Failed" if i % 13 == 0 else "Terminated"
        jobs.append([name, f"inst{i:04d}", f"user{i % 7}", status, submit, start + dur])
        kind = i % 5
        if kind == 0:          # single worker, fractional GPU
            tasks.append([name, "worker", 1, status, start, start + dur, 600, 29.3, 50, "MISC"])
        elif kind == 1:        # one full GPU
            tasks.append([name, "tensorflow", 1, status, start, start + dur, 800, 40.0, 100, "V100"])
        elif kind == 2:        # PS (no GPU) + 2 workers @ 50%
            tasks.append([name, "ps", 1, status, start, start + dur, 600, 20.0, 0, ""])
            tasks.append([name, "worker", 2, status, start + 5, start + dur, 400, 15.0, 50, "T4"])
        elif kind == 3:        # 4 instances x 1 GPU = 4 GPUs
            tasks.append([name, "worker", 4, status, start, start + dur, 1200, 60.0, 100, "V100"])
        else:                  # CPU-only job
            tasks.append([name, "evaluator", 1, status, start, start + dur, 200, 5.0, 0, ""])
    # deliberately broken rows
    tasks.append(["bad_missing_end", "worker", 1, "Terminated", 1_010_000, "", 100, 1.0, 100, "T4"])
    tasks.append(["bad_negative_dur", "worker", 1, "Terminated", 1_020_000, 1_019_000, 100, 1.0, 100, "T4"])
    tasks.append(["bad_zero_dur", "worker", 1, "Terminated", 1_030_000, 1_030_000, 100, 1.0, 100, "T4"])
    tasks.append(["bad_negative_gpu", "worker", 1, "Terminated", 1_040_000, 1_041_000, 100, 1.0, -50, "T4"])
    tasks.append(["huge_job", "worker", 64, "Terminated", 1_050_000, 1_060_000, 100, 1.0, 100, "V100"])
    jobs.append(["huge_job", "inst_huge", "user0", "Terminated", 1_049_000, 1_060_000])

    with open(OUT / "pai_task_table_sample.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(tasks)
    with open(OUT / "pai_job_table_sample.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(jobs)
    print(f"wrote {len(tasks)} task rows, {len(jobs)} job rows to {OUT}")


if __name__ == "__main__":
    main()
