import sys

from bright_al.session import Job, balance, run_jobs


def py(code: str) -> tuple[str, ...]:
    return (sys.executable, "-c", code)


def test_balance_puts_the_longest_jobs_first_on_the_least_loaded_gpu():
    jobs = [Job(n, (), c) for n, c in (("a", 5), ("b", 3), ("c", 3), ("d", 1))]
    assert [[j.name for j in s] for s in balance(jobs, 2)] == [["a", "d"], ["b", "c"]]


def test_run_jobs_sets_the_gpu_reports_failures_and_stops_at_the_deadline(tmp_path):
    write_gpu = "import os, sys; open(sys.argv[1], 'w').write(os.environ['CUDA_VISIBLE_DEVICES'])"
    jobs = [Job("long", py("import time; time.sleep(60)"), 10),       # GPU 7: stopped at the deadline
            Job("after_long", py("pass"), 1),                         # GPU 7, queued behind it: never started
            Job("ok", (*py(write_gpu), str(tmp_path / "gpu.txt")), 6),  # GPU 8
            Job("bad", py("import sys; print('boom'); sys.exit(3)"), 5)]  # GPU 8, after "ok"
    logs = []
    status = run_jobs(jobs, [7, 8], deadline_s=6, log_dir=tmp_path / "logs", poll_s=0.2, log=logs.append)
    assert status == {"long": "stopped", "after_long": "not started", "ok": "done", "bad": "failed (exit 3)"}
    assert (tmp_path / "gpu.txt").read_text() == "8"
    assert "boom" in (tmp_path / "logs" / "bad.log").read_text() and any("boom" in m for m in logs)
