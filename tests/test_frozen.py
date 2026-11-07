import numpy as np
import pandas as pd
import pytest
import torch

from bright_al.buildings import COLUMNS, BuildingIndex
from bright_al.frozen import (AUC_THRESHOLD, PRIMARY_C, SENSITIVITY_C, building_features, damage_probabilities,
                              decide_frozen, frozen_table, labelled_rounds, scores)
from bright_al.selection import query_rng
from bright_al.splits import SplitManifest, TileSplit
from bright_al.tiles import TileStore
from conftest import make_tile
from test_pool_pass import _FusionModel, _FusionNet

BUDGETS = (40, 80, 120)


def synthetic_index(n_pool=400, n_test=200, seed=0):
    rng = np.random.default_rng(seed)
    n = n_pool + n_test
    labels = rng.choice([1, 2, 3], size=n, p=[0.7, 0.1, 0.2])
    frame = pd.DataFrame({"tile": [f"t{i:04d}" for i in range(n)], "ann_id": 1, "label": labels,
                          "split": ["pool"] * n_pool + ["test"] * n_test, "city": "c", "block": "b",
                          "cx": 0.0, "cy": 0.0, "n_px": 1})[list(COLUMNS)]
    return BuildingIndex(frame)


def separable_features(index, noise=0.1, seed=1):
    rng = np.random.default_rng(seed)
    one_hot = np.eye(3)[index.frame["label"].to_numpy() - 1]
    return (one_hot + rng.normal(0, noise, one_hot.shape)).astype(np.float32)


def test_labelled_rounds_grow_inside_the_pool_and_follow_the_query_seeds():
    pool = np.arange(100, 500)
    rounds = labelled_rounds(pool, seed=3, budgets=BUDGETS)
    assert [len(r) for r in rounds] == list(BUDGETS)
    assert np.array_equal(rounds[1][:40], rounds[0]) and np.array_equal(rounds[2][:80], rounds[1])
    assert len(set(rounds[2])) == 120 and set(rounds[2]) <= set(pool)
    assert np.array_equal(rounds[0], query_rng(3, 0).choice(pool, size=40, replace=False))
    rest = pool[~np.isin(pool, rounds[0])]
    assert np.array_equal(rounds[1][40:], query_rng(3, 1).choice(rest, size=40, replace=False))   # each round has its own stream
    assert not np.array_equal(rounds[0], labelled_rounds(pool, seed=4, budgets=BUDGETS)[0])


def test_damage_probabilities_keep_label_columns_when_a_class_is_missing():
    x = np.array([[0.0], [0.1], [1.0], [1.1]])
    probs = damage_probabilities(x, np.array([1, 1, 3, 3]), np.array([[0.0], [1.1]]))
    assert np.allclose(probs[:, 1], 0.0) and np.allclose(probs.sum(axis=1), 1.0)
    assert probs[0, 0] > probs[0, 2] and probs[1, 2] > probs[1, 0]


def test_scores_are_near_perfect_on_separable_features_and_near_chance_on_noise():
    index = synthetic_index()
    labels, pool, test = index.frame["label"].to_numpy(), index.ids("pool"), index.ids("test")
    good = separable_features(index)
    s = scores(labels[test], damage_probabilities(good[pool], labels[pool], good[test]), 0.2)
    assert s["auc_destroyed"] > 0.99 and s["auc_damaged"] > 0.99 and s["macro_f1"] > 0.95
    noise = np.random.default_rng(2).normal(size=good.shape)
    s = scores(labels[test], damage_probabilities(noise[pool], labels[pool], noise[test]), 0.2)
    assert 0.35 < s["auc_destroyed"] < 0.65


def test_frozen_table_has_every_setting_and_its_control_falls_to_chance():
    index = synthetic_index()
    t = frozen_table(index, separable_features(index), budgets=BUDGETS)
    real, control = t[~t.control], t[t.control]
    assert len(real) == 3 * 3 * (1 + len(SENSITIVITY_C)) and set(real.c) == {PRIMARY_C, *SENSITIVITY_C}
    assert list(real[real.c == PRIMARY_C].groupby("seed").n_labelled.max()) == [120] * 3
    assert real.auc_destroyed.min() > 0.95
    assert len(control) == 3 and (control["round"] == 2).all() and (control.c == PRIMARY_C).all()
    assert abs(control.auc_destroyed.mean() - 0.5) < 0.15     # shuffled labels carry no signal
    assert (real.train_auc_destroyed > 0.95).all()


def _table(values, control_value=0.99, extra_c_value=0.99):
    rows = [{"seed": s, "round": 2, "c": PRIMARY_C, "control": False, "auc_destroyed": v} for s, v in enumerate(values)]
    rows += [{"seed": 0, "round": 2, "c": PRIMARY_C, "control": True, "auc_destroyed": control_value},
             {"seed": 0, "round": 2, "c": 10.0, "control": False, "auc_destroyed": extra_c_value},
             {"seed": 0, "round": 1, "c": PRIMARY_C, "control": False, "auc_destroyed": 0.99}]
    return pd.DataFrame(rows)


def test_decide_frozen_uses_only_the_primary_setting():
    assert decide_frozen(_table([AUC_THRESHOLD] * 3))["features_separate"] is True
    low = decide_frozen(_table([0.69, 0.69, 0.69]))        # control, other C and other rounds are all high
    assert low["features_separate"] is False and low["mean_auc_destroyed"] == pytest.approx(0.69)
    with pytest.raises(ValueError, match="seeds"):
        decide_frozen(_table([0.8, 0.8]))


def test_building_features_cover_pool_and_test_by_building_id(tmp_path):
    tiles = ["turkey-earthquake_00000001", "turkey-earthquake_00000002"]
    for t in tiles:
        make_tile(tmp_path, t)
    store = TileStore(tmp_path)
    manifest = SplitManifest({tiles[0]: TileSplit(tiles[0], "c", "c_0000", "pool", frozenset({3}), frozenset()),
                              tiles[1]: TileSplit(tiles[1], "c", "c_0000", "test", frozenset(), frozenset())}, "sha")
    index = BuildingIndex.build(manifest, [store.labels(t) for t in tiles])
    features = building_features(_FusionModel(_FusionNet()), store, index, torch.device("cpu"), workers=0)
    assert features.shape == (len(index), 256) and np.isfinite(features).all()
    assert len(index.ids("pool")) and len(index.ids("test"))
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), 1.0, atol=1e-5)
