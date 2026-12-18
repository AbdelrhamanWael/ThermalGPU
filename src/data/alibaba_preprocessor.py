"""Alibaba PAI GPU trace (cluster-trace-gpu-v2020): download + parsing (Task 1.3).

Source: https://github.com/alibaba/clusterdata/tree/master/cluster-trace-gpu-v2020
Cite: Weng et al., "MLaaS in the Wild", NSDI '22.

We use two tables (headerless CSVs inside .tar.gz archives):

* ``pai_task_table``: job_name, task_name, inst_num, status, start_time,
  end_time, plan_cpu, plan_mem, plan_gpu, gpu_type
* ``pai_job_table`` (optional): job_name, inst_id, user, status, start_time,
  end_time. Its ``start_time`` is the job *submission* time.

Units: times in seconds (shifted by a secret constant); plan_cpu and plan_gpu
in percent (600 = 6 cores, 50 = half a GPU); plan_mem in GB. If times are read
as Unix time in UTC+8 they have the real time of day, which we keep as
``hour_of_day``.

Raw data is large (GBs) and must NOT be committed; it goes in ``data/raw/``.
"""

from __future__ import annotations

import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

BASE_URL = "https://aliopentrace.oss-cn-beijing.aliyuncs.com/v2020GPUTraces"
TABLES = ("pai_task_table", "pai_job_table")

TASK_COLS = [
    "job_name", "task_name", "inst_num", "status", "start_time",
    "end_time", "plan_cpu", "plan_mem", "plan_gpu", "gpu_type",
]
JOB_COLS = ["job_name", "inst_id", "user", "status", "start_time", "end_time"]

JOB_SCHEMA = {
    "job_id": "object",
    "submit_time": "float64",    # s (trace clock)
    "start_time": "float64",     # s, first task launch
    "duration": "float64",       # s, last task end - first task start
    "gpu_request": "float64",    # GPUs (0.5 = half a GPU)
    "cpu_request": "float64",    # cores
    "mem_request": "float64",    # GB
    "status": "object",
    "hour_of_day": "float64",    # submit time of day, UTC+8
}

UTC8 = 8 * 3600


@dataclass
class ParseReport:
    task_rows: int = 0
    dropped_missing_time: int = 0
    dropped_bad_duration: int = 0     # end < start or zero length
    dropped_bad_request: int = 0      # negative resources
    jobs: int = 0

    def __str__(self) -> str:
        return (
            f"{self.task_rows} task rows -> {self.jobs} jobs "
            f"(dropped: {self.dropped_missing_time} missing time, "
            f"{self.dropped_bad_duration} bad duration, "
            f"{self.dropped_bad_request} bad request)"
        )


def download(dest_dir: str | Path = "data/raw", tables=TABLES, force: bool = False) -> list[Path]:
    """Download and extract the trace tables. Returns the CSV paths."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in tables:
        csv = dest / f"{name}.csv"
        if csv.exists() and not force:
            out.append(csv)
            continue
        archive = dest / f"{name}.tar.gz"
        if not archive.exists() or force:
            url = f"{BASE_URL}/{name}.tar.gz"
            print(f"downloading {url} ...")
            urllib.request.urlretrieve(url, archive)
        with tarfile.open(archive) as tar:
            members = [m for m in tar.getmembers() if m.name.endswith(".csv")]
            if not members:
                raise RuntimeError(f"no CSV inside {archive}")
            for m in members:  # extract flat, refuse path tricks
                m.name = Path(m.name).name
                tar.extract(m, dest, filter="data")
        if not csv.exists():
            raise RuntimeError(f"expected {csv} after extracting {archive}")
        out.append(csv)
    return out


def read_table(path: str | Path, columns: list[str], nrows: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(path, header=None, names=columns, nrows=nrows)
    # Some copies of the trace ship with a header row; drop it if present.
    if len(df) and str(df.iloc[0, 0]) == columns[0]:
        df = df.iloc[1:].reset_index(drop=True)
    for col in ("inst_num", "start_time", "end_time", "plan_cpu", "plan_mem", "plan_gpu"):
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _job_status(statuses: pd.Series) -> str:
    s = set(statuses.dropna())
    if s and s <= {"Terminated"}:
        return "Terminated"
    for st in ("Failed", "Running", "Waiting"):
        if st in s:
            return st
    return next(iter(s), "Unknown")


def parse_trace(
    task_path: str | Path,
    job_path: Optional[str | Path] = None,
    nrows: Optional[int] = None,
) -> tuple[pd.DataFrame, ParseReport]:
    """Turn the task table (+ optional job table) into one row per job."""
    rep = ParseReport()
    tasks = read_table(task_path, TASK_COLS, nrows)
    rep.task_rows = len(tasks)

    missing = tasks["start_time"].isna() | tasks["end_time"].isna() | tasks["job_name"].isna()
    rep.dropped_missing_time = int(missing.sum())
    tasks = tasks[~missing]

    bad_dur = tasks["end_time"] <= tasks["start_time"]
    rep.dropped_bad_duration = int(bad_dur.sum())
    tasks = tasks[~bad_dur]

    for col in ("plan_cpu", "plan_mem", "plan_gpu"):
        tasks[col] = tasks[col].fillna(0.0)
    tasks["inst_num"] = tasks["inst_num"].fillna(1.0).clip(lower=1.0)
    bad_req = (tasks[["plan_cpu", "plan_mem", "plan_gpu"]] < 0).any(axis=1)
    rep.dropped_bad_request = int(bad_req.sum())
    tasks = tasks[~bad_req].copy()

    tasks["gpu"] = tasks["plan_gpu"] * tasks["inst_num"] / 100.0
    tasks["cpu"] = tasks["plan_cpu"] * tasks["inst_num"] / 100.0
    tasks["mem"] = tasks["plan_mem"] * tasks["inst_num"]

    g = tasks.groupby("job_name", sort=False)
    jobs = pd.DataFrame({
        "start_time": g["start_time"].min(),
        "end_time": g["end_time"].max(),
        "gpu_request": g["gpu"].sum(),
        "cpu_request": g["cpu"].sum(),
        "mem_request": g["mem"].sum(),
        "status": g["status"].agg(_job_status),
    })
    jobs["submit_time"] = jobs["start_time"]

    if job_path is not None:
        jt = read_table(job_path, JOB_COLS)
        jt = jt.dropna(subset=["job_name", "start_time"]).drop_duplicates("job_name")
        submit = jt.set_index("job_name")["start_time"]
        known = jobs.index.intersection(submit.index)
        # submission can't be after launch; clamp bad rows
        jobs.loc[known, "submit_time"] = np.minimum(
            submit.loc[known].to_numpy(), jobs.loc[known, "start_time"].to_numpy()
        )

    jobs["duration"] = jobs["end_time"] - jobs["start_time"]
    jobs["hour_of_day"] = ((jobs["submit_time"] + UTC8) % 86400) / 3600.0
    jobs = jobs.reset_index(names="job_id")
    jobs = jobs[list(JOB_SCHEMA)].astype(JOB_SCHEMA)
    jobs = jobs.sort_values(["submit_time", "job_id"], kind="stable").reset_index(drop=True)
    rep.jobs = len(jobs)
    return jobs, rep


def validate_jobs(df: pd.DataFrame) -> None:
    """Raise if ``df`` doesn't match the parsed-jobs schema."""
    missing = [c for c in JOB_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    for col, dtype in JOB_SCHEMA.items():
        if str(df[col].dtype) != dtype:
            raise ValueError(f"column {col} has dtype {df[col].dtype}, expected {dtype}")
    if (df["duration"] <= 0).any():
        raise ValueError("non-positive durations present")
    if (df[["gpu_request", "cpu_request", "mem_request"]] < 0).any().any():
        raise ValueError("negative resource requests present")
