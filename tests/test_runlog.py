import json
import os

import pytest

from bright_al import runlog


def result_file(root, run="r_s0", arm="random", r=1):
    path = root / run / arm / f"result_r{r}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"run_id": run, "arm": arm, "round": r, "status": "done"}))


@pytest.mark.parametrize("failures, written", [(2, True), (99, False)])
def test_a_locked_summary_never_stops_a_run(tmp_path, monkeypatch, failures, written):
    result_file(tmp_path)
    real, calls = os.replace, []

    def locked(src, dst):
        calls.append(src)
        if len(calls) <= failures:
            raise PermissionError("another run is replacing the file")
        real(src, dst)

    monkeypatch.setattr(runlog.os, "replace", locked)
    monkeypatch.setattr(runlog.time, "sleep", lambda _: None)
    frame = runlog.rebuild_experiments(tmp_path)
    assert len(frame) == 1 and (tmp_path / "experiments.csv").exists() is written
    assert not list(tmp_path.glob("*.tmp"))


def test_a_later_rebuild_restores_rows_lost_to_a_stale_overwrite(tmp_path):
    result_file(tmp_path, r=1)
    runlog.rebuild_experiments(tmp_path)
    stale = (tmp_path / "experiments.csv").read_bytes()
    result_file(tmp_path, run="other_s0")
    runlog.rebuild_experiments(tmp_path)
    (tmp_path / "experiments.csv").write_bytes(stale)                  # a slower run overwrote the newer summary
    assert len(runlog.rebuild_experiments(tmp_path)) == 2
