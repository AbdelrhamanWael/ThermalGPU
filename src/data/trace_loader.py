"""Trace preprocessing, train/test split and caching (Task 1.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .alibaba_preprocessor import parse_trace, validate_jobs

PREP_COLS = [
    "job_id", "submit_time", "submit_step", "duration", "duration_steps",
    "gpu_request", "gpu_capped", "cpu_request", "mem_request", "status", "hour_of_day",
]


def preprocess(
    jobs: pd.DataFrame,
    dt: float = 60.0,
    cluster_gpus: Optional[int] = None,
    gpu_only: bool = True,
    statuses: Optional[tuple[str, ...]] = None,
    time_scale: float = 1.0,
    max_duration: Optional[float] = None,
) -> pd.DataFrame:
    """Normalize parsed jobs into simulator steps.

    dt           simulator step length in seconds
    cluster_gpus cap GPU requests at the cluster size (flag ``gpu_capped``)
    gpu_only     keep only jobs that request a GPU
    statuses     keep only these job statuses (None = all; failed jobs still
                 used GPUs, so keeping them is usually right)
    time_scale   >1 compresses time (10 = run 10x faster than real time)
    max_duration drop jobs longer than this many seconds (before scaling)
    """
    if dt <= 0 or time_scale <= 0:
        raise ValueError("dt and time_scale must be > 0")
    validate_jobs(jobs)
    df = jobs.copy()
    if gpu_only:
        df = df[df["gpu_request"] > 0]
    if statuses is not None:
        df = df[df["status"].isin(statuses)]
    if max_duration is not None:
        df = df[df["duration"] <= max_duration]
    df = df.sort_values(["submit_time", "job_id"], kind="stable").reset_index(drop=True)

    if len(df):
        df["submit_time"] = df["submit_time"] - df["submit_time"].min()
    step_len = dt * time_scale
    df["submit_step"] = np.floor(df["submit_time"] / step_len).astype("int64")
    df["duration_steps"] = np.maximum(1, np.ceil(df["duration"] / step_len)).astype("int64")
    df["gpu_capped"] = False
    if cluster_gpus is not None:
        over = df["gpu_request"] > cluster_gpus
        df.loc[over, "gpu_request"] = float(cluster_gpus)
        df.loc[over, "gpu_capped"] = True
    return df[PREP_COLS].reset_index(drop=True)


def time_split(
    df: pd.DataFrame, train_frac: float = 0.8, rebase: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by submit time: every test job is submitted after every train job.

    Ties at the cut-off go to the test set so no timestamp is shared. With
    ``rebase`` the test set's clock restarts at 0 (``orig_submit_time`` keeps
    the original).
    """
    if not 0.0 < train_frac < 1.0:
        raise ValueError("train_frac must be in (0, 1)")
    if len(df) < 2:
        raise ValueError("need at least 2 jobs to split")
    df = df.sort_values(["submit_time", "job_id"], kind="stable").reset_index(drop=True)
    cutoff = df["submit_time"].iloc[int(len(df) * train_frac)]
    train = df[df["submit_time"] < cutoff].copy()
    test = df[df["submit_time"] >= cutoff].copy()
    for part in (train, test):
        part["orig_submit_time"] = part["submit_time"]
    if rebase and len(test):
        test["submit_time"] = test["submit_time"] - test["submit_time"].min()
        test["submit_step"] = test["submit_step"] - test["submit_step"].min()
    return train.reset_index(drop=True), test.reset_index(drop=True)


# ----------------------------------------------------------------- caching
def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _cache_key(paths: list[Path], kwargs: dict) -> str:
    h = hashlib.sha256()
    for p in paths:
        st = p.stat()
        h.update(f"{p.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
    h.update(json.dumps(kwargs, sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def load_jobs(
    task_path: str | Path,
    job_path: Optional[str | Path] = None,
    cache_dir: Optional[str | Path] = "data/cache",
    verbose: bool = False,
    **prep_kwargs,
) -> pd.DataFrame:
    """Parse + preprocess, caching the result. Cache is invalidated when the
    raw files or the preprocessing arguments change."""
    paths = [Path(task_path)] + ([Path(job_path)] if job_path else [])
    cache_file = None
    if cache_dir is not None:
        ext = "parquet" if _has_parquet() else "csv.gz"
        cache_file = Path(cache_dir) / f"jobs_{_cache_key(paths, prep_kwargs)}.{ext}"
        if cache_file.exists():
            if verbose:
                print(f"loading cached jobs from {cache_file}")
            return _read_cache(cache_file)

    jobs, report = parse_trace(task_path, job_path)
    if verbose:
        print(report)
    df = preprocess(jobs, **prep_kwargs)
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        if cache_file.suffix == ".parquet":
            df.to_parquet(cache_file, index=False)
        else:
            df.to_csv(cache_file, index=False)
    return df


def _read_cache(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    df = pd.read_csv(path, dtype={"job_id": "object", "status": "object"})
    df["gpu_capped"] = df["gpu_capped"].astype(bool)
    return df
