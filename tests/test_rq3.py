"""RQ3 K4: optical input zeroed at test time, the K1 re-run check and the K4 - K1 report."""
import numpy as np
import pandas as pd
import pytest
import torch

from bright_al.aggregation import Aggregator
from bright_al.evaluate import evaluate
from bright_al.rq3 import changed_share, k4_report, measure_condition
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from conftest import FixedModel, make_tile

TILE = "turkey-earthquake_00000001"


class RecordingModel(FixedModel):
    """FixedModel that keeps the optical input it was given."""

    def forward(self, pre, post):
        self.pre = pre.clone()
        return super().forward(pre, post)


def _setup(tmp_path):
    make_tile(tmp_path, TILE)
    manifest = SplitManifest({TILE: TileSplit(TILE, "x", "x_0000", "test", frozenset({3}), frozenset())}, "sha")
    return TileStore(tmp_path), manifest


@pytest.mark.parametrize("zero_pre", [False, True])
def test_evaluate_zeroes_only_the_optical_input(tmp_path, zero_pre):
    store, manifest = _setup(tmp_path)
    model = RecordingModel()
    evaluate(model, store, [TILE], manifest, torch.device("cpu"), workers=0, log_every=0, zero_pre=zero_pre)
    assert bool(torch.all(model.pre == 0)) == zero_pre       # a black uint8 image is not zero after normalisation


def test_measure_condition_saves_test_predictions_and_metrics(tmp_path):
    store, manifest = _setup(tmp_path)
    csv = tmp_path / "k4.csv"
    m = measure_condition(FixedModel(), store, manifest, torch.device("cpu"), Aggregator(), True, csv, workers=0)
    df = pd.read_csv(csv)
    assert len(df) == m["n_buildings"] == 2 and set(df.split) == {"test"}
    assert m["recall_destroyed"] == 1.0                      # FixedModel ignores its inputs


def test_changed_share():
    assert changed_share([1, 2, 3, 3], [1, 2, 3, 1]) == 0.25
    with pytest.raises(ValueError):
        changed_share([1, 2], [1, 2, 3])


def test_k4_report_per_seed_metrics_and_paired_difference():
    rng = np.random.default_rng(0)
    n = 600
    block, truth = rng.integers(0, 10, n).astype(str), rng.choice([1, 2, 3], n, p=[0.7, 0.15, 0.15])
    k1 = np.where(rng.random((2, n)) < 0.8, truth, 1)        # 2 seeds, 80 % right, misses become "intact"
    k4 = k1.copy()
    k4[:, (truth == 3) & (rng.random(n) < 0.5)] = 1          # optic off: half the destroyed found by K1 are lost
    scores = {"K1": (k1 == 3).astype(float), "K4": (k4 == 3).astype(float)}
    r = k4_report(block, truth, {"K1": k1, "K4": k4}, scores)
    for k, p in (("K1", k1), ("K4", k4)):
        rec = [((p[s] == 3) & (truth == 3)).sum() / (truth == 3).sum() for s in range(2)]
        assert r[k]["recall_destroyed"] == pytest.approx(rec)
        assert r[k]["called_destroyed"] == [int((p[s] == 3).sum()) for s in range(2)]
        assert np.array(r[k]["confusion"]).sum(axis=(1, 2)).tolist() == [n, n]
    d = r["K4_minus_K1"]["recall_destroyed"]
    assert d["per_seed"] == pytest.approx(np.subtract(r["K4"]["recall_destroyed"], r["K1"]["recall_destroyed"]))
    assert d["delta"] == pytest.approx(np.mean(d["per_seed"])) and d["ci95"][0] <= d["delta"] <= d["ci95"][1] < 0
    same = k4_report(block, truth, {"K1": k1, "K4": k1}, {"K1": scores["K1"], "K4": scores["K1"]})["K4_minus_K1"]
    assert same["recall_destroyed"]["ci95"] == [0.0, 0.0] and same["f1_destroyed"]["delta"] == 0.0
