import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from bright_al.config import RunConfig
from bright_al.noto import FROZEN
from bright_al.p3 import (CORE_ARMS, MATCHED_EXPERIMENT, STRATIFIED_EXPERIMENT, arm_cost, aulc, cold_start, curve,
                          p3_config)
from bright_al.selection import MATCHED, STRATIFIED
from bright_al.session import Job, run_jobs

from conftest import BRIGHT_ROOT, make_tile, needs_bright

PATHS = {"data": "d", "bright_root": "b", "manifest": "m", "init_checkpoint": "c", "out": "o",
         "source_tiles": "s.txt", "source_data": "sd"}
WEIGHTS = (0.045, 0.687, 0.268)


def test_config_takes_the_frozen_p1_settings_and_the_protocol_budgets():
    cfg = p3_config(0, PATHS, WEIGHTS)
    rc = RunConfig.from_dict(cfg)
    assert rc.arms == CORE_ARMS and rc.run_id == "p3_core_s0" and rc.train_seed == 100
    assert {k: cfg[k] for k in FROZEN} == FROZEN and rc.lr == 1e-5 and rc.epochs == 2 and rc.rho == 0.5
    assert rc.budgets(84_668) == [847, 1693, 2540, 3387, 4233]            # 1 % ... 5 % of N_P


def test_matched_config_is_its_own_experiment_and_needs_the_reference_run():
    with pytest.raises(ValueError, match="reference_run"):
        p3_config(0, PATHS, WEIGHTS, arms=MATCHED, experiment=MATCHED_EXPERIMENT)
    cfg = p3_config(0, {**PATHS, "reference_run": "r"}, WEIGHTS, arms=MATCHED, experiment=MATCHED_EXPERIMENT)
    rc = RunConfig.from_dict(yaml.safe_load(yaml.safe_dump(cfg)))
    assert rc.run_id == "p3_matched_s0" and rc.arms == MATCHED and rc.paths.reference_run == "r"
    assert {k: cfg[k] for k in FROZEN} == FROZEN and rc.budgets(84_668) == [847, 1693, 2540, 3387, 4233]
    st = RunConfig.from_dict(p3_config(0, PATHS, WEIGHTS, arms=(STRATIFIED,), experiment=STRATIFIED_EXPERIMENT))
    assert st.run_id == "p3_stratified_s0" and st.arms == (STRATIFIED,)       # no reference run needed


def test_arm_cost_counts_only_unfinished_rounds(tmp_path):
    budgets = [847, 1693, 2540, 3387, 4233]
    assert arm_cost(tmp_path, "entropy", budgets, 2) == 3384 + 5080 + 6772 + 8464   # E x N_L, whole batches
    (tmp_path / "entropy").mkdir()
    (tmp_path / "entropy" / "result_r1.json").write_text("{}")
    assert arm_cost(tmp_path, "entropy", budgets, 2) == 5080 + 6772 + 8464
    for r in (2, 3, 4):
        (tmp_path / "entropy" / f"result_r{r}.json").write_text("{}")
    assert arm_cost(tmp_path, "entropy", budgets, 2) == 0


def frame(seeds):
    rows = []
    for seed, (initial, ent, rnd) in seeds.items():
        rows.append({"seed": seed, "arm": "shared", "round": 0, "destroyed_in_labelled": initial, "query_destroyed": initial})
        for r, (e, q) in enumerate(zip(ent, rnd), start=1):
            rows += [{"seed": seed, "arm": "entropy", "round": r, "destroyed_in_labelled": 0, "query_destroyed": e},
                     {"seed": seed, "arm": "random", "round": r, "destroyed_in_labelled": 0, "query_destroyed": q}]
    return pd.DataFrame(rows)


def test_cold_start_triggers():
    # queries 3 and 4 must not count towards T2
    out = cold_start(frame({0: (5, [1, 1, 50, 50], [3, 3, 0, 0]), 1: (12, [2, 2, 0, 0], [2, 3, 0, 0]),
                            2: (13, [9, 9, 0, 0], [1, 1, 0, 0])}))
    assert list(out.t1) == [True, False, False]                          # 5 destroyed in the initial set triggers T1
    assert list(out.entropy_q12_destroyed) == [2, 4, 18] and list(out.random_q12_destroyed) == [6, 5, 2]
    assert out.attrs["t2"]                                               # entropy below random in 2 of 3 seeds
    one = cold_start(frame({0: (13, [1, 1], [3, 3]), 1: (13, [5, 5], [1, 1])}))
    assert not one.attrs["t2"] and not one.t1.any()


def test_cold_start_handles_a_seed_before_its_queries():
    out = cold_start(frame({0: (8, [], [])}))
    assert out.initial_destroyed.iloc[0] == 8 and not out.entropy_below_random.iloc[0]
    assert not out.attrs["t2"]


def test_aulc_is_the_mean_trapezoid_height_and_curve_reads_round0_from_shared(tmp_path):
    assert aulc([0.0, 0.4]) == pytest.approx(0.2)
    # the seed-0 random arm: (0.029 + 0.059 + 0.0825 + 0.067) / 4
    assert aulc([0.018, 0.04, 0.078, 0.087, 0.047]) == pytest.approx(0.059375)
    with pytest.raises(ValueError):
        aulc([0.1])
    for arm, r, v in (("shared", 0, 0.1), ("kcenter", 1, 0.2), ("kcenter", 2, 0.3)):
        (tmp_path / arm).mkdir(exist_ok=True)
        (tmp_path / arm / f"result_r{r}.json").write_text(json.dumps({"recall_destroyed": v}))
    assert curve(tmp_path, "kcenter", rounds=3) == [0.1, 0.2, 0.3]


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError):
        p3_config(0, PATHS, WEIGHTS, arms=("random", "bald"))


@needs_bright
def test_round0_then_arms_on_two_slots_match_one_process(tmp_path, monkeypatch):
    """The notebook's schedule with real children (BRIGHT U-Net and loss, rho = 0.5): round 0 alone, then the arms
    side by side in one run folder, gives the same results as one process running everything. k-center needs
    DamageFormer's fusion_layer_3, which the U-Net lacks; its split run is covered in test_al_loop."""
    from bright_al.models import build

    ARMS = ("random", "entropy")
    data, sources = tmp_path / "data", tmp_path / "sources"
    pool, test = [f"turkey-earthquake_{i:08d}" for i in range(4)], ["turkey-earthquake_00000004"]
    for t in (*pool, *test):
        make_tile(data, t)
    make_tile(sources, "bata-explosion_00000000")
    (tmp_path / "src.txt").write_text("bata-explosion_00000000\n")
    rows = ["tile,city,block,split,buffer_ann_ids,zero_pixel_ann_ids", *(f"{t},c,c_0000,pool,," for t in pool), f"{test[0]},c,c_0101,test,,"]
    (tmp_path / "m.csv").write_text("\n".join(rows) + "\n", newline="\n")
    (tmp_path / "m.sha256").write_text(hashlib.sha256((tmp_path / "m.csv").read_bytes()).hexdigest() + "  m.csv\n")
    torch.manual_seed(0)
    torch.save(build("unet", BRIGHT_ROOT).net.state_dict(), tmp_path / "init.pth")
    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[1] / "src"))

    def command(out):
        paths = {"data": str(data), "bright_root": str(BRIGHT_ROOT), "manifest": str(tmp_path / "m.csv"),
                 "init_checkpoint": str(tmp_path / "init.pth"), "out": str(out), "source_tiles": str(tmp_path / "src.txt"),
                 "source_data": str(sources)}
        cfg = p3_config(0, paths, WEIGHTS, workers=0, arms=ARMS)
        cfg.update(arch="unet", budgets_abs=[2, 4, 6], batch=2, crop=16, tile_size=16, amp_train=False, amp_pool=False)
        path = tmp_path / f"{Path(out).name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return (sys.executable, "-m", "bright_al.run", "--config", str(path), "--repo", str(tmp_path))

    quiet = {"poll_s": 0.5, "log": lambda _: None}
    one = run_jobs([Job("all", command(tmp_path / "a"), 1)], [0], 600, tmp_path / "logs_a", **quiet)
    r0 = run_jobs([Job("round0", command(tmp_path / "b") + ("--round0-only",), 1)], [0], 600, tmp_path / "logs_b", **quiet)
    arms = run_jobs([Job(a, command(tmp_path / "b") + ("--arms", a), 1) for a in ARMS], [0, 1], 600,
                    tmp_path / "logs_b", **quiet)                     # two arms on two slots at the same time
    assert set(one.values()) | set(r0.values()) | set(arms.values()) == {"done"}, (one, r0, arms)

    def results(out):
        return {p.relative_to(out).as_posix(): {k: v for k, v in json.loads(p.read_text()).items() if not k.endswith("seconds")}
                for p in sorted(Path(out).glob("p3_core_s0/*/result_r*.json"))}

    a, b = results(tmp_path / "a"), results(tmp_path / "b")
    assert len(a) == 1 + len(ARMS) * 2 and a == b
    for arm in ARMS:
        np.testing.assert_array_equal(np.load(tmp_path / "a" / "p3_core_s0" / arm / "labelled_r2.npy"),
                                      np.load(tmp_path / "b" / "p3_core_s0" / arm / "labelled_r2.npy"))
    assert not list((tmp_path / "b").rglob("*.tmp"))
