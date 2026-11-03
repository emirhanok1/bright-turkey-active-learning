import json

import numpy as np
import pandas as pd
import pytest
import torch

from bright_al.noto import aggregation_report, aggregation_scores, choose_aggregation, vote_weights, without_buffer
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from conftest import FixedModel, make_tile

T1, T2, HOLDOUT = "noto-earthquake_00000001", "noto-earthquake_00000002", "noto-earthquake_00000003"
WEIGHTS = (0.05, 0.69, 0.27)


def manifest() -> SplitManifest:
    return SplitManifest({T1: TileSplit(T1, "noto", "noto_0000", "test", frozenset(), frozenset()),
                          T2: TileSplit(T2, "noto", "noto_0100", "pool", frozenset({2}), frozenset({3}))}, "sha")


@pytest.mark.parametrize("f1, expected", [
    ({"mean": 0.50, "majority": 0.505, "weighted": 0.509}, "mean"),      # less than 1 point better
    ({"mean": 0.56, "majority": 0.57, "weighted": 0.55}, "majority"),    # exactly 1 point (float 0.00999...)
    ({"mean": 0.40, "majority": 0.45, "weighted": 0.47}, "weighted"),    # the better alternative
    ({"mean": 0.40, "majority": 0.45, "weighted": 0.45}, "majority"),    # tie between alternatives: protocol order
])
def test_choose_aggregation_follows_the_one_point_rule(f1, expected):
    assert choose_aggregation(f1) == expected


def test_aggregation_scores_by_hand():
    rows = [("t", 1, 3, "test", 0.2, 0.3, 0.5, 5, 4, 3, 0.0),     # mean -> 3, majority -> 1, weighted -> 2
            ("t", 2, 1, "test", 0.6, 0.2, 0.2, 9, 0, 1, 0.0)]     # every method -> 1
    s = aggregation_scores(rows, WEIGHTS)
    assert s["mean"]["macro_f1"] == pytest.approx(1.0)              # damaged absent from truth and predictions
    assert s["majority"]["macro_f1"] == pytest.approx((2 / 3 + 0) / 2)
    assert s["weighted"]["macro_f1"] == pytest.approx((1 + 0 + 0) / 3)
    assert s["weighted"]["confusion"] == [[1, 0, 0], [0, 0, 0], [0, 1, 0]]


def test_without_buffer_keeps_zero_pixel_exclusions():
    m = without_buffer(manifest())
    assert m[T2].usable(2) and not m[T2].usable(3) and m.sha256 == "sha"


def test_vote_weights_come_from_damage_class_counts(tmp_path):
    (tmp_path / "c.json").write_text(json.dumps({"pixel_counts": [1000, 60, 10, 30]}))
    w = np.array(vote_weights(tmp_path / "c.json"))
    np.testing.assert_allclose(w, np.array([1 / 60, 1 / 10, 1 / 30]) / (1 / 60 + 1 / 10 + 1 / 30))


def test_aggregation_report_on_synthetic_noto_tiles(tmp_path):
    for t in (T1, T2, HOLDOUT):
        make_tile(tmp_path / "data", t)
    (tmp_path / "data" / "target_instance_level" / f"{HOLDOUT}_instance_damage.json").unlink()  # pixel labels only
    r = aggregation_report(FixedModel(), "damageformer", TileStore(tmp_path / "data"), manifest(),
                           torch.device("cpu"), WEIGHTS, tmp_path / "out", workers=0)
    assert (r["n_tiles"], r["n_labelled_tiles"]) == (3, 2)
    assert r["n_buildings"] == 5                     # 3 + 3, minus the zero-pixel building; the buffered one is back
    assert r["scores"]["mean"]["recall_destroyed"] == 1.0 and r["decision"] == "mean"
    assert r["paper_miou"] == 36.37 and r["matches_paper"] is False
    assert len(pd.read_csv(tmp_path / "out" / "noto_buildings_damageformer.csv")) == 5


def test_zero_shot_miou_uses_every_noto_tile_with_pixel_labels(tmp_path):
    from bright_al.metrics import PixelConfusion
    from bright_al.noto import zero_shot_miou
    for t in (T1, HOLDOUT, "turkey-earthquake_00000001"):          # the Türkiye tile must be ignored
        make_tile(tmp_path, t)
    r = zero_shot_miou(FixedModel(), TileStore(tmp_path), torch.device("cpu"), workers=0)
    target = np.array(TileStore(tmp_path).target(T1))
    pred = np.where(np.arange(16)[None, :] < 8, 3, 1).repeat(16, axis=0)  # FixedModel: destroyed left, intact right
    pc = PixelConfusion()
    for _ in range(2):
        pc.update(target, pred)
    assert r["n_tiles"] == 2 and r["miou_all_tiles"] == round(100 * pc.miou(), 2)
