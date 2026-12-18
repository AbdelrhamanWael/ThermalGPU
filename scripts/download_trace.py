"""Download the Alibaba PAI GPU trace (v2020) into data/raw/ and check it parses.

    python scripts/download_trace.py            # task + job tables (~few hundred MB)
    python scripts/download_trace.py --check    # also parse and print a summary
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import download, parse_trace  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw")
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--check", action="store_true", help="parse after download")
    args = ap.parse_args()
    task_csv, job_csv = download(args.dest, force=args.force)
    print(f"ok: {task_csv}, {job_csv}")
    if args.check:
        jobs, report = parse_trace(task_csv, job_csv)
        print(report)
        print(jobs.describe().T[["mean", "min", "max"]])


if __name__ == "__main__":
    main()
