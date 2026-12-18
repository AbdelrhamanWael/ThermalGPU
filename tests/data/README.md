# Test fixtures

`pai_task_table_sample.csv` and `pai_job_table_sample.csv` are **made-up rows**
in the format of the Alibaba PAI GPU trace (headerless CSV). They are not real
trace data. A few rows are deliberately broken (missing end time, negative or
zero duration, negative GPU request) to test the parser's cleaning.

Regenerate with `python scripts/make_sample_trace.py`.
