"""Tasks 1.3 + 1.4: trace parsing, preprocessing, split, caching."""

from pathlib import Path

import pandas as pd
import pytest

from src.data import JOB_SCHEMA, load_jobs, parse_trace, preprocess, time_split, validate_jobs
from src.data.alibaba_preprocessor import TASK_COLS

DATA = Path(__file__).parent / "data"
TASKS = DATA / "pai_task_table_sample.csv"
JOBS = DATA / "pai_job_table_sample.csv"


@pytest.fixture(scope="module")
def parsed():
    return parse_trace(TASKS, JOBS)


# --- 1.3 parsing -------------------------------------------------------------------

def test_parses_sample(parsed):
    jobs, rep = parsed
    assert rep.task_rows == 101
    assert rep.jobs == len(jobs) == 81
    assert jobs["job_id"].is_unique


def test_bad_rows_dropped_and_reported(parsed):
    jobs, rep = parsed
    assert rep.dropped_missing_time == 1
    assert rep.dropped_bad_duration == 2          # negative + zero length
    assert rep.dropped_bad_request == 1
    for bad in ("bad_missing_end", "bad_negative_dur", "bad_zero_dur", "bad_negative_gpu"):
        assert bad not in set(jobs["job_id"])
    assert (jobs["duration"] > 0).all()


def test_schema_and_types(parsed):
    jobs, _ = parsed
    assert list(jobs.columns) == list(JOB_SCHEMA)
    validate_jobs(jobs)
    with pytest.raises(ValueError):
        validate_jobs(jobs.drop(columns=["gpu_request"]))
    broken = jobs.copy()
    broken.loc[0, "duration"] = -1.0
    with pytest.raises(ValueError):
        validate_jobs(broken)


def test_multi_task_jobs_aggregate(parsed):
    jobs, _ = parsed
    j = jobs.set_index("job_id")
    assert j.loc["job0000", "gpu_request"] == 0.5     # one worker @ 50%
    assert j.loc["job0002", "gpu_request"] == 1.0     # ps(0) + 2 workers @ 50%
    assert j.loc["job0002", "cpu_request"] == 6 + 2 * 4
    assert j.loc["job0003", "gpu_request"] == 4.0     # 4 instances x 100%
    assert j.loc["job0004", "gpu_request"] == 0.0     # CPU-only
    assert j.loc["job0000", "status"] == "Failed"


def test_submit_time_from_job_table(parsed):
    jobs, _ = parsed
    assert (jobs["submit_time"] <= jobs["start_time"]).all()
    no_job_table, _ = parse_trace(TASKS)
    assert (no_job_table["submit_time"] == no_job_table["start_time"]).all()


def test_sorted_and_hour_of_day(parsed):
    jobs, _ = parsed
    assert jobs["submit_time"].is_monotonic_increasing
    assert jobs["hour_of_day"].between(0, 24, inclusive="left").all()


def test_header_row_tolerated(tmp_path):
    p = tmp_path / "with_header.csv"
    p.write_text(",".join(TASK_COLS) + "\n" + TASKS.read_text())
    jobs, rep = parse_trace(p)
    assert rep.jobs == 81


# --- 1.4 preprocessing / split / cache -----------------------------------------------

def test_preprocess_steps_and_filters(parsed):
    jobs, _ = parsed
    df = preprocess(jobs, dt=60, cluster_gpus=32)
    assert (df["gpu_request"] > 0).all()                       # gpu_only
    assert df["submit_time"].min() == 0
    assert (df["submit_step"] == (df["submit_time"] // 60)).all()
    assert (df["duration_steps"] >= 1).all()
    assert (df["duration_steps"] * 60 >= df["duration"]).all()
    assert df["submit_step"].is_monotonic_increasing


def test_gpu_requests_capped_to_cluster(parsed):
    jobs, _ = parsed
    df = preprocess(jobs, cluster_gpus=32)
    assert (df["gpu_request"] <= 32).all()
    huge = df.set_index("job_id").loc["huge_job"]
    assert huge["gpu_request"] == 32 and huge["gpu_capped"]
    assert df["gpu_capped"].sum() == 1


def test_preprocess_options(parsed):
    jobs, _ = parsed
    full = preprocess(jobs, dt=60)
    fast = preprocess(jobs, dt=60, time_scale=10)
    assert fast["submit_step"].max() < full["submit_step"].max()
    ok = preprocess(jobs, statuses=("Terminated",))
    assert (ok["status"] == "Terminated").all()
    short = preprocess(jobs, max_duration=3600)
    assert (short["duration"] <= 3600).all()
    with pytest.raises(ValueError):
        preprocess(jobs, dt=0)


def test_time_split_no_leakage(parsed):
    jobs, _ = parsed
    df = preprocess(jobs)
    train, test = time_split(df, 0.8)
    assert len(train) + len(test) == len(df)
    assert train["orig_submit_time"].max() < test["orig_submit_time"].min()
    assert test["submit_time"].min() == 0 and test["submit_step"].min() == 0
    assert 0.6 < len(train) / len(df) < 0.9
    with pytest.raises(ValueError):
        time_split(df, 1.0)


def test_cache_roundtrip_and_invalidation(tmp_path):
    cache = tmp_path / "cache"
    fresh = load_jobs(TASKS, JOBS, cache_dir=cache, dt=60, cluster_gpus=32)
    files = list(cache.iterdir())
    assert len(files) == 1
    cached = load_jobs(TASKS, JOBS, cache_dir=cache, dt=60, cluster_gpus=32)
    pd.testing.assert_frame_equal(fresh, cached, check_dtype=False)
    load_jobs(TASKS, JOBS, cache_dir=cache, dt=30, cluster_gpus=32)   # different args
    assert len(list(cache.iterdir())) == 2
