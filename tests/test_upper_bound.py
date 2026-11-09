import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from bright_al.config import RunConfig
from bright_al.models import load_checkpoint
from bright_al.noto import FROZEN
from bright_al.upper_bound import FINAL_WEIGHTS, FULL, UpperBoundRun, remaining_samples, upper_bound_config

from test_al_loop import ce, config, factory, make_data

EPOCHS, N_POOL, BATCH = 3, 24, 2          # toy data: 8 pool tiles x 3 buildings, batch 2 -> 12 batches per epoch


def make_run(root, out, data, after_batch=None, env=None, **changes):
    cfg = dataclasses.replace(config(root, out), arms=("random",), epochs=EPOCHS, **changes)
    return UpperBoundRun(cfg, *data, factory, ce, torch.device("cpu"), env or {"git_commit": "test"}, after_batch=after_batch)


def results(out):
    return {p.relative_to(out).as_posix(): {k: v for k, v in json.loads(p.read_text()).items() if not k.endswith("seconds")}
            for p in sorted(out.glob("t_s0/*/result_r*.json"))}


def test_every_epoch_trains_the_whole_pool_once_warm_started_and_keeps_only_the_final_model(tmp_path):
    data = make_data(tmp_path / "data")
    run = make_run(tmp_path / "data", tmp_path / "out", data)
    frame = run.run()
    assert list(zip(frame.arm, frame["round"])) == [(FULL, 1), (FULL, 2), (FULL, 3)] and (frame.status == "done").all()
    assert (frame.n_labelled == N_POOL).all() and (frame.train_samples == N_POOL).all() and (frame.query_size == 0).all()
    assert (frame.epochs == EPOCHS).all() and run.complete()
    labels = data[2].frame.label.to_numpy()
    assert (frame.destroyed_in_labelled == (labels[data[2].ids("pool")] == 3).sum()).all()
    d = run.dir / FULL
    for e in (1, 2, 3):
        assert sorted(np.load(d / f"labelled_r{e}.npy")) == sorted(data[2].ids("pool"))
        log = json.loads((d / f"train_log_r{e}.json").read_text())
        assert (log["start_batch"], log["batches"]) == (0, N_POOL // BATCH)
        result = json.loads((d / f"result_r{e}.json").read_text())
        assert (result["labelled_n_buildings"], result["unopened_n_buildings"], result["n_buildings"]) == (N_POOL, 0, 6)
    assert sorted(p.name for p in d.glob("*.pt")) == ["state_r3.pt"]
    state = torch.load(d / "state_r3.pt", weights_only=True)
    steps = {int(s["step"]) for s in state["optimizer"]["state"].values()}
    assert steps == {EPOCHS * N_POOL // BATCH}                      # the optimizer carried on across the epochs
    final = torch.load(run.dir / FINAL_WEIGHTS, weights_only=True)
    assert set(final) == {k[len("net."):] for k in state["model"]}
    assert all(torch.equal(final[k], state["model"]["net." + k]) for k in final)


def test_the_protocol_numbers_and_the_frozen_settings():
    per_epoch = UpperBoundRun._n_samples(SimpleNamespace(cfg=SimpleNamespace(batch=4)), 84_668)
    assert (per_epoch, EPOCHS * per_epoch) == (84_668, 254_004)    # protocol section 7: 3 epochs, 254,004 samples
    paths = {"data": "d", "bright_root": "b", "manifest": "m", "init_checkpoint": "c", "out": "o", "source_tiles": "t",
             "source_data": "s"}
    cfg = RunConfig.from_dict(upper_bound_config(1, paths, [0.2, 0.3, 0.5]))
    assert (cfg.epochs, cfg.rho, cfg.background, cfg.aggregation, cfg.loss_class_weights, cfg.lr) == (3, 0.5, "include", "weighted", None, 1e-5)
    assert {k: getattr(cfg, k) for k in FROZEN if k != "epochs"} == {k: v for k, v in FROZEN.items() if k != "epochs"}
    assert (cfg.run_id, cfg.train_seed) == ("p1_upper_bound_s1", 101)


def test_a_run_stopped_mid_epoch_resumes_to_identical_results_and_weights(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "a", data).run()

    class Stopped(Exception):
        pass

    def stop(arm, r, done):
        if (arm, r, done) == (FULL, 2, 3):                         # after the checkpoint at batch 2 of epoch 2
            raise Stopped

    with pytest.raises(Stopped):
        make_run(tmp_path / "data", tmp_path / "b", data, after_batch=stop).run()
    run_dir = tmp_path / "b" / "t_s0"
    assert remaining_samples(run_dir, EPOCHS, N_POOL, BATCH) == (1 + N_POOL - 2 * BATCH) + (1 + N_POOL)
    seen = []
    make_run(tmp_path / "data", tmp_path / "b", data, after_batch=lambda *a: seen.append(a)).run()
    assert [done for _, r, done in seen if r == 2] == list(range(3, 13)) and {r for _, r, _ in seen} == {2, 3}
    assert results(tmp_path / "a") == results(tmp_path / "b")
    wa, wb = (torch.load(o / "t_s0" / FINAL_WEIGHTS, weights_only=True) for o in (tmp_path / "a", tmp_path / "b"))
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert remaining_samples(run_dir, EPOCHS, N_POOL, BATCH) == 0


def test_an_interrupted_final_test_is_redone_with_the_same_weights_and_numbers(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    run_dir = tmp_path / "out" / "t_s0"
    before, weights = results(tmp_path / "out"), (run_dir / FINAL_WEIGHTS).read_bytes()
    (run_dir / FULL / "result_r3.json").unlink()
    (run_dir / FINAL_WEIGHTS).unlink()
    assert remaining_samples(run_dir, EPOCHS, N_POOL, BATCH) == 1     # only the test is left
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    assert results(tmp_path / "out") == before
    final = torch.load(run_dir / FINAL_WEIGHTS, weights_only=True)
    import io
    old = torch.load(io.BytesIO(weights), weights_only=True)
    assert all(torch.equal(final[k], old[k]) for k in old)


def test_a_stop_while_writing_the_final_model_leaves_the_last_epoch_unfinished(tmp_path, monkeypatch):
    data = make_data(tmp_path / "data")
    real_save = torch.save

    def failing_save(obj, path, *a, **k):
        if str(path).endswith(FINAL_WEIGHTS + ".tmp"):
            raise OSError("session stopped")
        return real_save(obj, path, *a, **k)

    with monkeypatch.context() as m:
        m.setattr(torch, "save", failing_save)
        with pytest.raises(OSError):
            make_run(tmp_path / "data", tmp_path / "out", data).run()
    run_dir = tmp_path / "out" / "t_s0"
    assert not (run_dir / FULL / "result_r3.json").exists()             # so the resumed run cannot skip the weights
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    assert (run_dir / FINAL_WEIGHTS).exists() and (run_dir / FULL / "result_r3.json").exists()


def test_resuming_with_other_settings_or_other_code_is_refused(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    with pytest.raises(RuntimeError, match="config"):
        make_run(tmp_path / "data", tmp_path / "out", data, lr=1e-5).run()
    with pytest.raises(RuntimeError, match="commit"):
        make_run(tmp_path / "data", tmp_path / "out", data, env={"git_commit": "other"}).run()
    assert len(make_run(tmp_path / "data", tmp_path / "out", data).run()) == EPOCHS     # the same ones resume


def test_the_command_line_runs_the_upper_bound_and_cleans_up_to_the_final_model(tmp_path, monkeypatch):
    import hashlib

    import bright_al.run as cli
    store, manifest, _ = make_data(tmp_path / "data")
    lines = ["tile,city,block,split,buffer_ann_ids,zero_pixel_ann_ids"]
    lines += [f"{t},c,{manifest[t].block},{manifest[t].split},," for t in manifest.tiles()]
    (tmp_path / "m.csv").write_text("\n".join(lines) + "\n", newline="\n")
    (tmp_path / "m.sha256").write_text(hashlib.sha256((tmp_path / "m.csv").read_bytes()).hexdigest() + "  m.csv\n")
    monkeypatch.setattr(cli, "build", lambda arch, root: factory())        # the toy model instead of BRIGHT's
    monkeypatch.setattr(cli, "load_checkpoint", lambda model, path: None)
    monkeypatch.setattr(cli, "BrightLoss", lambda root, weights: ce)
    (tmp_path / "run.yaml").write_text(f"""
experiment: ub
seed: 0
arms: [random]
epochs: 3
rho: 0.0
background: include
aggregation: mean
loss_class_weights: null
batch: 2
crop: 8
tile_size: 16
amp_train: false
amp_pool: false
workers: 0
checkpoint_every: 2
paths: {{data: {(tmp_path / 'data').as_posix()}, bright_root: unused, manifest: {(tmp_path / 'm.csv').as_posix()},
        init_checkpoint: unused, out: {(tmp_path / 'out').as_posix()}}}
""")
    with pytest.raises(SystemExit):
        cli.main(["--config", str(tmp_path / "run.yaml"), "--upper-bound", "--round0-only"])
    cli.main(["--config", str(tmp_path / "run.yaml"), "--upper-bound", "--cleanup", "--repo", str(tmp_path)])
    frame = pd.read_csv(tmp_path / "out" / "experiments.csv")
    assert list(zip(frame.arm, frame["round"], frame.n_labelled)) == [(FULL, e, N_POOL) for e in (1, 2, 3)]
    run_dir = tmp_path / "out" / "ub_s0"
    assert not list(run_dir.rglob("*.pt")) and (run_dir / FINAL_WEIGHTS).exists()


def test_cleanup_keeps_the_final_model_and_it_loads_strictly(tmp_path):
    data = make_data(tmp_path / "data")
    run = make_run(tmp_path / "data", tmp_path / "out", data)
    run.run()
    assert run.cleanup() > 0 and not list(run.dir.rglob("*.pt")) and (run.dir / FINAL_WEIGHTS).exists()
    init, model = factory().net.state_dict(), factory()
    load_checkpoint(model, run.dir / FINAL_WEIGHTS)                 # strict BRIGHT state_dict, as for the zero-shot model
    trained = model.net.state_dict()
    assert not all(torch.equal(init[k], trained[k]) for k in init)  # the trained model, not the starting one
    assert len(pd.read_csv(run.dir / FULL / "test_buildings_r3.csv")) == 6
