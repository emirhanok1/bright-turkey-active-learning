import dataclasses
import json
import types

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from bright_al.al_loop import SHARED, ActiveLearningRun
from bright_al.buildings import BuildingIndex
from bright_al.config import Paths, RunConfig
from bright_al.masks import IGNORE
from bright_al.models import DamageNet
from bright_al.p3 import copy_round0
from bright_al.selection import MATCHED, STRATIFIED, class_counts, reference_arm
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from pathlib import Path

from conftest import BRIGHT_ROOT, make_tile, needs_bright

POOL_TILES = [f"turkey-earthquake_{i:08d}" for i in range(8)]
TEST_TILES = [f"turkey-earthquake_{i:08d}" for i in range(8, 10)]


def make_data(root):
    rng = np.random.default_rng(0)
    for t in POOL_TILES + TEST_TILES:
        make_tile(root, t)                                              # 3 buildings per tile
        Image.fromarray(rng.integers(0, 255, (16, 16, 3), dtype=np.uint8)).save(root / "pre-event" / f"{t}_pre_disaster.tif")
        Image.fromarray(rng.integers(0, 255, (16, 16), dtype=np.uint8)).save(root / "post-event" / f"{t}_post_disaster.tif")
    splits = {t: TileSplit(t, "c", f"c_000{i % 2}", "pool" if t in POOL_TILES else "test", frozenset(), frozenset())
              for i, t in enumerate(POOL_TILES + TEST_TILES)}
    store = TileStore(root)
    manifest = SplitManifest(splits, "f" * 64)
    return store, manifest, BuildingIndex.build(manifest, [store.labels(t) for t in splits])


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fusion_layer_3 = nn.Conv2d(6, 256, 1)
        self.head = nn.Conv2d(256, 4, 1)

    def forward(self, pre, post):
        f = self.fusion_layer_3(F.avg_pool2d(torch.cat([pre, post], 1), 4))
        return f, F.interpolate(self.head(f), size=pre.shape[-2:], mode="nearest")


class _Model(DamageNet):
    def forward(self, pre, post):
        return {"dam": self.net(pre, post)[1]}


def factory():
    torch.manual_seed(0)
    return _Model(_Net())


def ce(out, target):
    return F.cross_entropy(out["dam"].float(), target, ignore_index=IGNORE)


def config(root, out):
    return RunConfig(experiment="t", seed=0, arms=("random", "entropy", "kcenter"), epochs=2, rho=0.0,
                     background="include", aggregation="mean", loss_class_weights=None,
                     paths=Paths(str(root), "unused", "unused", "unused", str(out)),
                     budgets_pct=(10, 20, 30), batch=2, crop=8, tile_size=16, amp_train=False, amp_pool=False,
                     workers=0, checkpoint_every=2)


def make_run(root, out, data, after_batch=None):
    store, manifest, index = data
    return ActiveLearningRun(config(root, out), store, manifest, index, factory, ce, torch.device("cpu"),
                             {"git_commit": "test"}, after_batch=after_batch)


def results(out):
    return {p.relative_to(out).as_posix(): {k: v for k, v in json.loads(p.read_text()).items() if not k.endswith("seconds")}
            for p in sorted(out.glob("t_s0/*/result_r*.json"))}


def test_full_run_shares_round0_and_grows_nested_labelled_sets(tmp_path):
    data = make_data(tmp_path / "data")
    frame = make_run(tmp_path / "data", tmp_path / "out", data).run()
    assert len(frame) == 1 + 3 * 2 and (frame.status == "done").all()
    assert (frame.lr == 1e-4).all()
    run_dir = tmp_path / "out" / "t_s0"
    l0 = np.load(run_dir / SHARED / "labelled_r0.npy")
    assert len(l0) == 2 and set(l0) <= set(data[2].ids("pool"))         # budgets of N_P = 24: 2, 5, 7
    for arm in ("random", "entropy", "kcenter"):
        l1, l2 = np.load(run_dir / arm / "labelled_r1.npy"), np.load(run_dir / arm / "labelled_r2.npy")
        assert list(l1[:2]) == list(l0) and list(l2[:5]) == list(l1)       # nested, round 0 shared
        assert (len(l1), len(l2), len(set(l2))) == (5, 7, 7)
        assert not (run_dir / arm / "state_r1.pt").exists() and (run_dir / arm / "state_r2.pt").exists()
    row = frame[(frame.arm == "entropy") & (frame["round"] == 2)].iloc[0]
    assert (row.n_labelled, row.train_samples, row.query_size) == (7, 14, 2)
    labels = data[2].frame.label.to_numpy()
    assert row.destroyed_in_labelled == (labels[np.load(run_dir / "entropy" / "labelled_r2.npy")] == 3).sum()
    preds = pd.read_csv(run_dir / "kcenter" / "test_buildings_r2.csv")
    assert len(preds) == 6 and set(preds.split) == {"test"}


def matched_run(root, out, data, reference, seed=0):
    base = config(root, out)
    cfg = dataclasses.replace(base, experiment="m", seed=seed, arms=MATCHED, run_id="",
                              paths=dataclasses.replace(base.paths, reference_run=str(reference)))
    return ActiveLearningRun(cfg, *data, factory, ce, torch.device("cpu"), {"git_commit": "test"})


def test_matched_arms_copy_the_reference_class_counts_round_by_round(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()          # the reference: random, entropy, kcenter
    ref, own = tmp_path / "out" / "t_s0", tmp_path / "out" / "m_s0"
    assert copy_round0(ref, own) and copy_round0(ref, own)              # copied once, then only checked
    run = matched_run(tmp_path / "data", tmp_path / "out", data, ref)
    seen = []
    run.after_batch = lambda *a: seen.append(a)
    frame = run.run()
    assert {arm for arm, _, _ in seen} == set(MATCHED)                  # round 0 reused, not retrained
    assert (own / SHARED / "state_r0.pt").read_bytes() == (ref / SHARED / "state_r0.pt").read_bytes()
    labels = data[2].frame.label.to_numpy()
    for arm in MATCHED:
        prev = np.load(ref / SHARED / "labelled_r0.npy")
        for r in (1, 2):
            mine, theirs = np.load(own / arm / f"labelled_r{r}.npy"), np.load(ref / reference_arm(arm) / f"labelled_r{r}.npy")
            assert list(mine[:len(prev)]) == list(prev) and len(set(mine)) == len(mine) == len(theirs)
            np.testing.assert_array_equal(class_counts(labels, mine), class_counts(labels, theirs))
            prev = mine
    done = frame[frame.run_id == "m_s0"]
    assert set(done.arm) == set(MATCHED) and len(done) == 4 and (done.status == "done").all()


def test_without_the_reference_state_round0_is_retrained_and_must_match(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    ref = tmp_path / "out" / "t_s0"
    (ref / SHARED / "state_r0.pt").unlink()
    assert not copy_round0(ref, tmp_path / "out" / "m_s0")
    matched_run(tmp_path / "data", tmp_path / "out", data, ref).run(arms=["matched_entropy"])   # same seed: same round 0
    assert (tmp_path / "out" / "m_s0" / "matched_entropy" / "result_r2.json").exists()
    with pytest.raises(RuntimeError, match="is not seed 1"):
        matched_run(tmp_path / "data", tmp_path / "other", data, ref, seed=1).run(arms=["matched_kcenter"])
    np.save(ref / SHARED / "labelled_r0.npy", np.load(ref / SHARED / "labelled_r0.npy")[::-1])
    with pytest.raises(RuntimeError, match="round 0 differs"):
        matched_run(tmp_path / "data", tmp_path / "third", data, ref).run(arms=["matched_kcenter"])

def test_stratified_arm_draws_half_from_the_predicted_damage_stratum_and_records_it(tmp_path):
    data = make_data(tmp_path / "data")
    base = config(tmp_path / "data", tmp_path / "out")
    cfg = dataclasses.replace(base, experiment="st", arms=(STRATIFIED,), run_id="")
    run = ActiveLearningRun(cfg, *data, factory, ce, torch.device("cpu"), {"git_commit": "test"})
    # the toy model calls everything intact: a fixed rule puts every other unlabelled building in the damage stratum
    run.aggregator = types.SimpleNamespace(labels=lambda mean, votes: np.where(np.arange(len(mean)) % 2 == 0, 3, 1))
    frame = run.run()
    d = tmp_path / "out" / "st_s0" / STRATIFIED
    pool, prev = data[2].ids("pool"), np.load(tmp_path / "out" / "st_s0" / SHARED / "labelled_r0.npy")
    for r in (1, 2):
        lab, strata = np.load(d / f"labelled_r{r}.npy"), json.loads((d / f"strata_r{r}.json").read_text())
        q, unl = len(lab) - len(prev), pool[~np.isin(pool, prev)]
        assert list(lab[:len(prev)]) == list(prev) and len(set(lab)) == len(lab)
        assert (strata["unlabelled"], strata["predicted_damage"], strata["query_size"]) == (len(unl), -(-len(unl) // 2), q)
        k = strata["query_from_damage"]
        assert k == -(-q // 2) > 0
        assert set(lab[len(prev):][:k]) <= set(unl[::2]) and set(lab[len(prev):][k:]) <= set(unl[1::2])
        prev = lab
    assert len(frame[frame.arm == STRATIFIED]) == 2
    stamp = (d / "strata_r2.json").stat().st_mtime_ns                    # a finished run is not reselected
    ActiveLearningRun(cfg, *data, factory, ce, torch.device("cpu"), {"git_commit": "test"}).run()
    assert (d / "strata_r2.json").stat().st_mtime_ns == stamp

def test_killed_run_resumes_to_identical_results_and_weights(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "a", data).run()

    class Killed(Exception):
        pass

    def kill(arm, r, done):
        if (arm, r, done) == ("entropy", 2, 3):                   # after the mid-round checkpoint at batch 2
            raise Killed

    with pytest.raises(Killed):
        make_run(tmp_path / "data", tmp_path / "b", data, after_batch=kill).run()
    assert (tmp_path / "b" / "t_s0" / "entropy" / "partial_r2.pt").exists()
    seen = []
    frame = make_run(tmp_path / "data", tmp_path / "b", data, after_batch=lambda *a: seen.append(a)).run()
    resumed = [done for arm, r, done in seen if (arm, r) == ("entropy", 2)]
    assert resumed == [3, 4, 5, 6, 7]                              # continued after the checkpoint, not from batch 1
    assert not any(arm == "random" for arm, _, _ in seen)          # finished arms are not retrained
    assert len(frame) == 7 and not frame.duplicated(["arm", "round"]).any()
    assert results(tmp_path / "a") == {k: v for k, v in results(tmp_path / "b").items()}
    for arm in ("random", "entropy", "kcenter"):
        sa = torch.load(tmp_path / "a" / "t_s0" / arm / "state_r2.pt", weights_only=True)["model"]
        sb = torch.load(tmp_path / "b" / "t_s0" / arm / "state_r2.pt", weights_only=True)["model"]
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert not (tmp_path / "b" / "t_s0" / "entropy" / "partial_r2.pt").exists()


def test_arms_run_separately_after_round0_match_one_run(tmp_path):
    # P3 runs round 0 alone, then each arm as its own process (possibly on another GPU, in any order)
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "a", data).run()
    make_run(tmp_path / "data", tmp_path / "b", data).run(round0_only=True)
    for arm in ("kcenter", "random", "entropy"):
        make_run(tmp_path / "data", tmp_path / "b", data).run(arms=[arm])
    assert results(tmp_path / "a") == results(tmp_path / "b")
    for arm in ("random", "entropy", "kcenter"):
        np.testing.assert_array_equal(np.load(tmp_path / "a" / "t_s0" / arm / "labelled_r2.npy"),
                                      np.load(tmp_path / "b" / "t_s0" / arm / "labelled_r2.npy"))
        sa = torch.load(tmp_path / "a" / "t_s0" / arm / "state_r2.pt", weights_only=True)["model"]
        sb = torch.load(tmp_path / "b" / "t_s0" / arm / "state_r2.pt", weights_only=True)["model"]
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert (tmp_path / "b" / "t_s0" / SHARED / "state_r0.pt").exists()     # kept for the arms; no cleanup here


def test_a_later_process_checks_the_config_instead_of_rewriting_it(tmp_path):
    data = make_data(tmp_path / "data")
    store, manifest, index = data
    make_run(tmp_path / "data", tmp_path / "out", data).run(round0_only=True)
    info = tmp_path / "out" / "t_s0" / "config.json"
    stamp = info.stat().st_mtime_ns
    make_run(tmp_path / "data", tmp_path / "out", data).run(arms=["random"])     # same settings and code: resumes
    assert info.stat().st_mtime_ns == stamp                                     # not written again
    other = dataclasses.replace(config(tmp_path / "data", tmp_path / "out"), epochs=1)
    with pytest.raises(RuntimeError, match="resume it with the same ones"):
        ActiveLearningRun(other, store, manifest, index, factory, ce, torch.device("cpu"), {"git_commit": "test"}).run()
    with pytest.raises(RuntimeError, match="resume it with the same ones"):
        ActiveLearningRun(config(tmp_path / "data", tmp_path / "out"), store, manifest, index, factory, ce,
                          torch.device("cpu"), {"git_commit": "other"}).run(arms=["entropy"])


def test_rounds_record_the_loss_curve_and_the_fit_on_exactly_the_labelled_buildings(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    arm_dir = tmp_path / "out" / "t_s0" / "entropy"
    log = json.loads((arm_dir / "train_log_r2.json").read_text())
    assert (log["start_batch"], log["batches"], log["finite"]) == (0, 7, True)      # 14 samples, batch 2
    assert len(log["loss_curve"]) == 7 and np.mean(log["loss_curve"]) == pytest.approx(log["loss_mean"])
    assert log["loss_curve"][-1] == pytest.approx(log["loss_last"])
    assert (tmp_path / "out" / "t_s0" / SHARED / "train_log_r0.json").exists()

    labelled = np.load(arm_dir / "labelled_r2.npy")
    rows = data[2].frame.loc[labelled]
    fit = pd.read_csv(arm_dir / "labelled_buildings_r2.csv")
    assert set(zip(fit.tile, fit.ann_id)) == set(zip(rows.tile, rows.ann_id)) and len(fit) == len(labelled) == 7
    assert list(fit.label.sort_values()) == list(rows.label.sort_values()) and set(fit.split) == {"pool"}

    result = json.loads((arm_dir / "result_r2.json").read_text())
    assert result["labelled_n_buildings"] == 7
    pred = fit[["p_intact", "p_damaged", "p_destroyed"]].to_numpy().argmax(1) + 1
    f1 = [2 * ((fit.label == c) & (pred == c)).sum() / ((fit.label == c).sum() + (pred == c).sum())
          for c in (1, 2, 3) if (fit.label == c).any() or (pred == c).any()]          # a class absent from both is skipped
    assert result["labelled_macro_f1"] == pytest.approx(np.mean(f1))                  # own recomputation
    assert result["n_buildings"] == 6                                                 # the test metrics stay on the test tiles


def test_the_labelled_tiles_buildings_are_scored_as_opened_and_never_opened(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    arm_dir = tmp_path / "out" / "t_s0" / "entropy"
    frame = data[2].frame
    labelled = frame.loc[np.load(arm_dir / "labelled_r2.npy")]
    opened, unopened = (pd.read_csv(arm_dir / f"{k}_buildings_r2.csv") for k in ("labelled", "unopened"))

    def keys(d):
        return set(zip(d.tile, d.ann_id))

    assert keys(opened) == keys(labelled)
    assert keys(unopened) == keys(frame[frame.tile.isin(labelled.tile)]) - keys(labelled) and len(unopened) > 0
    assert set(unopened.split) == {"pool"}

    result = json.loads((arm_dir / "result_r2.json").read_text())
    assert result["unopened_n_buildings"] == len(unopened) and result["labelled_n_buildings"] == len(opened)
    pred = unopened[["p_intact", "p_damaged", "p_destroyed"]].to_numpy().argmax(1) + 1
    for c, name in ((1, "intact"), (3, "destroyed")):
        expected = ((unopened.label == c) & (pred == c)).sum() / (unopened.label == c).sum()
        assert result[f"unopened_recall_{name}"] == pytest.approx(expected)              # own recomputation


def test_a_whole_pool_round_has_no_unopened_buildings_and_still_finishes(tmp_path):
    data = make_data(tmp_path / "data")
    cfg = dataclasses.replace(config(tmp_path / "data", tmp_path / "out"), arms=("random",), budgets_abs=(2, 24))
    ActiveLearningRun(cfg, *data, factory, ce, torch.device("cpu"), {"git_commit": "test"}).run()
    arm_dir = tmp_path / "out" / "t_s0" / "random"
    result = json.loads((arm_dir / "result_r1.json").read_text())
    assert (result["labelled_n_buildings"], result["unopened_n_buildings"]) == (24, 0)
    assert pd.read_csv(arm_dir / "unopened_buildings_r1.csv").empty


def test_measuring_the_fit_does_not_change_training_even_if_it_consumed_every_rng(tmp_path, monkeypatch):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "a", data).run()

    def noisy_fit(self, arm, r, model, labelled):
        torch.rand(1000), np.random.rand(1000), self._np_rng.random(1000)
        model.train()
        return {}

    with monkeypatch.context() as m:
        m.setattr(ActiveLearningRun, "_labelled_fit", noisy_fit)
        make_run(tmp_path / "data", tmp_path / "b", data).run()

    def states(out, arm):
        return torch.load(out / "t_s0" / arm / "state_r2.pt", weights_only=True)["model"]

    for arm in ("random", "entropy", "kcenter"):
        sa, sb = states(tmp_path / "a", arm), states(tmp_path / "b", arm)
        assert all(torch.equal(sa[k], sb[k]) for k in sa)
        pa = (tmp_path / "a" / "t_s0" / arm / "test_buildings_r2.csv").read_bytes()
        assert pa == (tmp_path / "b" / "t_s0" / arm / "test_buildings_r2.csv").read_bytes()
        assert list(np.load(tmp_path / "a" / "t_s0" / arm / "labelled_r2.npy")) == list(np.load(tmp_path / "b" / "t_s0" / arm / "labelled_r2.npy"))

    # negative control: a real change of the training seed must be detected by the same comparison
    store, manifest, index = data
    other = dataclasses.replace(config(tmp_path / "data", tmp_path / "c"), seed=1, run_id="")
    ActiveLearningRun(other, store, manifest, index, factory, ce, torch.device("cpu"), {"git_commit": "test"}).run()
    sc = torch.load(tmp_path / "c" / "t_s1" / "random" / "state_r2.pt", weights_only=True)["model"]
    sa = states(tmp_path / "a", "random")
    assert not all(torch.equal(sa[k], sc[k]) for k in sa)


def test_interrupted_evaluation_is_redone_from_the_round_state(tmp_path):
    data = make_data(tmp_path / "data")
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    result = tmp_path / "out" / "t_s0" / "kcenter" / "result_r2.json"
    before = results(tmp_path / "out")
    result.unlink()
    make_run(tmp_path / "data", tmp_path / "out", data).run()
    assert results(tmp_path / "out") == before


def test_config_requires_p1_decisions_and_hashes_only_result_relevant_fields(tmp_path):
    yaml_text = """
experiment: p3_core
seed: 1
arms: [random, entropy]
epochs: 5
rho: 0.0
background: include
aggregation: mean
loss_class_weights: null
paths: {data: d, bright_root: b, manifest: m, init_checkpoint: c, out: o}
"""
    (tmp_path / "run.yaml").write_text(yaml_text)
    cfg = RunConfig.load(tmp_path / "run.yaml")
    assert (cfg.run_id, cfg.train_seed, cfg.budgets(84668)) == ("p3_core_s1", 101, [847, 1693, 2540, 3387, 4233])
    d = dict(cfg.__dict__, paths=cfg.paths.__dict__)
    assert RunConfig.from_dict({**d, "workers": 8}).config_hash() == cfg.config_hash()
    assert RunConfig.from_dict({**d, "epochs": 10}).config_hash() != cfg.config_hash()
    (tmp_path / "bad.yaml").write_text(yaml_text.replace("epochs: 5\n", ""))
    with pytest.raises(TypeError):
        RunConfig.load(tmp_path / "bad.yaml")                       # E has no default
    with pytest.raises(ValueError):
        RunConfig.from_dict({**d, "learning_rate": 1e-3})            # unknown key
    with pytest.raises(ValueError):
        RunConfig.from_dict({**d, "rho": 0.5})                       # rho > 0 needs source tiles
    with pytest.raises(ValueError):
        RunConfig.from_dict({**d, "aggregation": "weighted"})        # needs class weights
    with pytest.raises(ValueError, match="reference_run"):
        RunConfig.from_dict({**d, "arms": ["matched_entropy"]})       # matched arms copy a finished core run
    with pytest.raises(ValueError):
        RunConfig.from_dict({**d, "loss_class_weights": [1, 2, 3]})  # four classes
    with pytest.raises(ValueError):
        RunConfig.from_dict({**d, "loss_class_weights": [1, 2, 3, 0]})
    weighted = RunConfig.from_dict({**d, "loss_class_weights": [0.75, 2.7, 10.7, 6.6]})
    assert weighted.loss_class_weights == (0.75, 2.7, 10.7, 6.6) and weighted.config_hash() != cfg.config_hash()
    (tmp_path / "noloss.yaml").write_text(yaml_text.replace("loss_class_weights: null\n", ""))
    with pytest.raises(TypeError):
        RunConfig.load(tmp_path / "noloss.yaml")                    # P1 decision: no default


@needs_bright
def test_cli_runs_the_chain_with_bright_unet_and_loss(tmp_path):
    import hashlib

    from bright_al.models import build
    from bright_al.run import main
    store, manifest, _ = make_data(tmp_path / "data")
    lines = ["tile,city,block,split,buffer_ann_ids,zero_pixel_ann_ids"]
    lines += [f"{t},c,{manifest[t].block},{manifest[t].split},," for t in manifest.tiles()]
    (tmp_path / "m.csv").write_text("\n".join(lines) + "\n", newline="\n")
    (tmp_path / "m.sha256").write_text(hashlib.sha256((tmp_path / "m.csv").read_bytes()).hexdigest() + "  m.csv\n")
    torch.manual_seed(0)
    torch.save(build("unet", BRIGHT_ROOT).net.state_dict(), tmp_path / "init.pth")
    (tmp_path / "run.yaml").write_text(f"""
experiment: cli
seed: 0
arms: [random, entropy]
arch: unet
epochs: 2
rho: 0.0
background: include
aggregation: mean
loss_class_weights: null
budgets_pct: [10, 20, 30]
batch: 2
crop: 16
tile_size: 16
amp_train: false
amp_pool: false
workers: 0
paths:
  data: {(tmp_path / 'data').as_posix()}
  bright_root: {Path(BRIGHT_ROOT).as_posix()}
  manifest: {(tmp_path / 'm.csv').as_posix()}
  init_checkpoint: {(tmp_path / 'init.pth').as_posix()}
  out: {(tmp_path / 'out').as_posix()}
""")
    main(["--config", str(tmp_path / "run.yaml"), "--round0-only"])
    frame = pd.read_csv(tmp_path / "out" / "experiments.csv")
    assert list(zip(frame.arm, frame["round"])) == [("shared", 0)]
    main(["--config", str(tmp_path / "run.yaml")])                   # resumes: round 0 is not redone
    frame = pd.read_csv(tmp_path / "out" / "experiments.csv")
    assert len(frame) == 5 and set(frame.arm) == {"shared", "random", "entropy"}
    sha = hashlib.sha256((tmp_path / "m.csv").read_bytes()).hexdigest()
    assert (tmp_path / "out" / f"building_index_{sha[:12]}.csv").exists()   # index cached per manifest hash


def test_absolute_budgets_cleanup_and_loss_flag(tmp_path):
    from dataclasses import replace
    data = make_data(tmp_path / "data")
    store, manifest, index = data
    cfg = replace(config(tmp_path / "data", tmp_path / "out"), arms=("random",), budgets_abs=(3, 6, 8),
                  loss_class_weights=(1.0, 1.0, 2.0, 2.0))
    run = ActiveLearningRun(cfg, store, manifest, index, factory, ce, torch.device("cpu"), {"git_commit": "test"})
    assert run.budgets == [3, 6, 8] and not run.complete()
    frame = run.run()
    assert dict(zip(frame["round"], frame.n_labelled)) == {0: 3, 1: 6, 2: 8} and frame.loss_weighted.all()
    assert run.complete() and run.cleanup() > 0 and not list(run.dir.rglob("*.pt"))
    assert len(run.run()) == 3                                        # finished rounds need no model state
    with pytest.raises(ValueError):
        replace(cfg, budgets_abs=(6, 3))
    with pytest.raises(ValueError):
        replace(cfg, budgets_abs=(3, 6, 100)).budgets(24)              # larger than the pool


def test_the_optimizer_takes_the_config_learning_rate_and_the_default_keeps_old_hashes(tmp_path):
    import hashlib
    from dataclasses import asdict, replace
    cfg = config(tmp_path, tmp_path / "out")
    before = {k: v for k, v in asdict(cfg).items() if k not in ("paths", "workers", "run_id", "checkpoint_every", "lr")}
    assert cfg.config_hash() == hashlib.sha256(json.dumps(before, sort_keys=True, default=list).encode()).hexdigest()
    slow = replace(cfg, lr=1e-5)
    assert slow.config_hash() != cfg.config_hash()
    with pytest.raises(ValueError):
        replace(cfg, lr=float("nan"))
    store, manifest, index = make_data(tmp_path / "data")
    run = ActiveLearningRun(slow, store, manifest, index, factory, ce, torch.device("cpu"), {"git_commit": "test"})
    assert run._fresh()[1].param_groups[0]["lr"] == 1e-5
