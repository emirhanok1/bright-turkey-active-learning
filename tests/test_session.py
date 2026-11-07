import hashlib
import sys
from pathlib import Path

import torch
import yaml

from bright_al.models import build
from bright_al.noto import aggregation_table, proxy_config
from bright_al.runlog import rebuild_experiments
from bright_al.session import Job, balance, run_jobs
from conftest import BRIGHT_ROOT, make_tile, needs_bright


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


def test_a_failed_job_with_undecodable_output_does_not_stop_the_runner(tmp_path):
    bad = "import sys; sys.stdout.buffer.write(b'hata \xfe\n'); sys.stdout.flush(); sys.exit(1)"
    status = run_jobs([Job("bad", py(bad), 2), Job("next", py("pass"), 1)], [0], 60, tmp_path, poll_s=0.1, log=lambda _: None)
    assert status == {"bad": "failed (exit 1)", "next": "done"}


@needs_bright
def test_two_real_cli_runs_share_one_output_folder(tmp_path, monkeypatch):
    """Real children (bright_al.run, BRIGHT U-Net and loss), rho = 0 and 0.5 and the background option, writing the same experiments.csv."""
    data, sources, runs = tmp_path / "data", tmp_path / "sources", tmp_path / "runs"
    pool, test = [f"noto-earthquake_{i:08d}" for i in range(3)], ["noto-earthquake_00000003"]
    for t in (*pool, *test):
        make_tile(data, t)
    make_tile(sources, "bata-explosion_00000000")
    (tmp_path / "src.txt").write_text("bata-explosion_00000000\n")
    rows = ["tile,city,block,split,buffer_ann_ids,zero_pixel_ann_ids", *(f"{t},c,c_0000,pool,," for t in pool), f"{test[0]},c,c_0101,test,,"]
    (tmp_path / "m.csv").write_text("\n".join(rows) + "\n", newline="\n")
    (tmp_path / "m.sha256").write_text(hashlib.sha256((tmp_path / "m.csv").read_bytes()).hexdigest() + "  m.csv\n")
    torch.manual_seed(0)
    torch.save(build("unet", BRIGHT_ROOT).net.state_dict(), tmp_path / "init.pth")
    paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(tmp_path / "m.csv"),
             "init_checkpoint": str(tmp_path / "init.pth"), "out": str(runs), "source_tiles": str(tmp_path / "src.txt"),
             "source_data": str(sources)}
    src = Path(__file__).resolve().parents[1] / "src"
    monkeypatch.setenv("PYTHONPATH", str(src))
    jobs = []
    option = {"background": "ignore", "aggregation": "weighted", "class_weights": [0.05, 0.69, 0.26]}   # the background notebook
    for rho, extra in ((0.0, {}), (0.5, {}), (0.5, option)):
        cfg = proxy_config(0, 1, rho, paths, workers=0, **extra)
        cfg.update(arch="unet", budgets_abs=[2, 4, 6], batch=2, crop=16, tile_size=16, amp_train=False, amp_pool=False)
        path = tmp_path / f"{cfg['experiment']}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        jobs.append(Job(path.stem, (sys.executable, "-m", "bright_al.run", "--config", str(path), "--cleanup",
                                    "--repo", str(tmp_path)), 1.0))
    status = run_jobs(jobs, [0, 1], 300, tmp_path / "logs", poll_s=0.5, log=lambda _: None)
    assert set(status.values()) == {"done"}, status
    frame = rebuild_experiments(runs)
    assert len(frame) == 9 and sorted(frame.rho.unique()) == [0.0, 0.5] and (frame.status == "done").all()
    assert set(frame.background) == {"include", "ignore"} and set(frame.aggregation) == {"mean", "weighted"}
    assert frame.labelled_macro_f1.notna().all() and {"unopened_macro_f1", "unopened_recall_destroyed"} <= set(frame.columns)
    assert not list(runs.rglob("*.pt")) and not list(runs.glob("*.tmp"))
    table = aggregation_table(runs, (0.05, 0.69, 0.26))              # the notebook's last step, on real saved files
    assert len(table) == 3 and sorted(table.rho) == [0.0, 0.5, 0.5] and set(table.seed) == {0}
