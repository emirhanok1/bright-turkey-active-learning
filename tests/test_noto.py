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


# ---- proxy grid and decision rules ----------------------------------------------------------------------------
PATHS = {"data": "d", "bright_root": "b", "manifest": "m", "init_checkpoint": "c", "out": "o",
         "source_tiles": "s.txt", "source_data": "sd"}


def grid_frame(cell_recall: dict, seeds=(0, 1, 2), background="include", loss_weighted=False, round_=2) -> pd.DataFrame:
    rows = [{"epochs": e, "rho": r, "background": background, "loss_weighted": loss_weighted, "seed": s,
             "round": round_, "recall_destroyed": v + 0.01 * (s - 1), "macro_f1": 0.5}       # seed noise averages out
            for (e, r), v in cell_recall.items() for s in seeds]
    return pd.DataFrame(rows)


def test_proxy_config_and_cost():
    from bright_al.noto import proxy_config, proxy_cost
    cfg = proxy_config(1, 10, 0.5, PATHS, loss_class_weights=(1, 2, 3, 4))
    assert cfg["experiment"] == "p1_noto_E10_rho0.5_include_lossw" and cfg["budgets_abs"] == [847, 1693, 2540]
    assert cfg["arms"] == ["random"] and cfg["seed"] == 1
    assert proxy_cost(cfg) == 8468 + 16928 + 20000                   # S rounded down to a multiple of 4
    assert proxy_cost(proxy_config(0, 2, 0.0, PATHS)) == 1692 + 3384 + 5080
    with pytest.raises(ValueError):
        proxy_config(0, 5, 0.5, {k: v for k, v in PATHS.items() if not k.startswith("source")})  # rho > 0 needs sources


def test_decide_grid_takes_the_cheapest_setting_within_two_points():
    from bright_al.noto import decide_grid
    cells = {(2, 0.0): 0.30, (2, 0.5): 0.31, (5, 0.0): 0.385, (5, 0.5): 0.39, (10, 0.0): 0.39, (10, 0.5): 0.40}
    d = decide_grid(grid_frame(cells))
    assert (d["epochs"], d["rho"]) == (5, 0.0) and d["scores"]["E10_rho0.5"] == pytest.approx(0.40)
    cells[(5, 0.0)] = 0.379                                          # now 2.1 points below the best
    assert (decide_grid(grid_frame(cells))["epochs"], decide_grid(grid_frame(cells))["rho"]) == (5, 0.5)
    with pytest.raises(ValueError, match="seeds"):
        decide_grid(grid_frame(cells, seeds=(0, 1)))                  # a seed is missing
    with pytest.raises(ValueError, match="missing"):
        decide_grid(grid_frame({k: v for k, v in cells.items() if k != (2, 0.0)}))


def test_decide_option_and_worsening():
    from bright_al.noto import decide_option, worsening
    inc = grid_frame({(5, 0.0): 0.40})
    ign = grid_frame({(5, 0.0): 0.42}, background="ignore")          # exactly 2 points better
    d = decide_option(pd.concat([inc, ign]), "background", "include", "ignore", epochs=5, rho=0.0)
    assert d["background"] == "ignore"
    ign2 = grid_frame({(5, 0.0): 0.415}, background="ignore")
    assert decide_option(pd.concat([inc, ign2]), "background", "include", "ignore", epochs=5, rho=0.0)["background"] == "include"
    early = grid_frame({(5, 0.0): 0.05}, round_=0)
    flags = worsening(pd.concat([early, inc]), {"recall_destroyed": 0.10, "macro_f1": 0.45}, epochs=5, rho=0.0)
    assert [f["round"] for f in flags] == [0]


def test_zero_shot_test_scores_only_test_buildings(tmp_path):
    from bright_al.aggregation import Aggregator
    from bright_al.noto import zero_shot_test
    for t in (T1, T2):
        make_tile(tmp_path, t)
    m = zero_shot_test(FixedModel(), TileStore(tmp_path), manifest(), torch.device("cpu"), Aggregator(), workers=0)
    assert m["n_buildings"] == 3 and m["recall_destroyed"] == 1.0    # T1 is the only test tile


def test_zero_shot_test_saves_the_predictions_of_the_test_buildings_only(tmp_path):
    from bright_al.aggregation import Aggregator
    from bright_al.noto import zero_shot_test
    for t in (T1, T2):
        make_tile(tmp_path, t)
    csv = tmp_path / "zero_shot.csv"
    m = zero_shot_test(FixedModel(), TileStore(tmp_path), manifest(), torch.device("cpu"), Aggregator(), workers=0, predictions_csv=csv)
    saved = pd.read_csv(csv)
    assert len(saved) == m["n_buildings"] == 3 and set(saved.tile) == {T1} and set(saved.split) == {"test"}
    pred = saved[["p_intact", "p_damaged", "p_destroyed"]].to_numpy().argmax(1) + 1
    assert ((saved.label == 3) & (pred == 3)).sum() / (saved.label == 3).sum() == m["recall_destroyed"]


def test_decision_frame_decides_on_the_frozen_aggregation_method():
    from bright_al.noto import decide_option, decision_frame
    table = pd.DataFrame([{"run_id": f"{bg}_{s}", "seed": s, "epochs": 2, "rho": 0.5, "background": bg, "loss_weighted": False,
                           "recall_mean": mean, "recall_weighted": weighted}
                          for bg, mean, weighted in (("include", 0.50, 0.10), ("ignore", 0.10, 0.12)) for s in (0, 1, 2)])
    d = decide_option(decision_frame(table, "weighted"), "background", "include", "ignore", epochs=2, rho=0.5)
    assert d["background"] == "ignore" and d["scores"] == pytest.approx({"include": 0.10, "ignore": 0.12})   # exactly 2 points
    assert decide_option(decision_frame(table, "mean"), "background", "include", "ignore", epochs=2, rho=0.5)["background"] == "include"


def saved_run(root, seed, truth_a=3, epochs=5, rho=0.0):
    """A finished run's files: building A's mean says intact and its votes say destroyed; building B is intact for all."""
    from bright_al.evaluate import BUILDING_COLUMNS
    d = root / f"p1_E{epochs}_rho{rho:g}_s{seed}" / "random"
    d.mkdir(parents=True)
    (d / "result_r2.json").write_text(json.dumps({"run_id": d.parent.name, "seed": seed, "epochs": epochs, "rho": rho,
                                                  "background": "include", "loss_weighted": False}))
    rows = [("t", 1, truth_a, "test", 0.5, 0.2, 0.3, 1, 0, 9, 0.0), ("t", 2, 1, "test", 0.6, 0.2, 0.2, 9, 0, 1, 0.0)]
    pd.DataFrame(rows, columns=BUILDING_COLUMNS).to_csv(d / "test_buildings_r2.csv", index=False)


def test_aggregation_table_keeps_its_columns_when_no_run_finished(tmp_path):
    from bright_al.noto import aggregation_table
    t = aggregation_table(tmp_path, WEIGHTS)
    assert t.empty and {"background", "loss_weighted", "mean", "recall_weighted"} <= set(t.columns)
    assert t.drop(columns=["background", "loss_weighted"]).round(4).to_string(index=False)   # the notebook's last line


def test_aggregation_retest_on_saved_predictions(tmp_path):
    from bright_al.noto import aggregation_table, retest_aggregation
    for s in (0, 1, 2):
        saved_run(tmp_path / "a", s)
        saved_run(tmp_path / "b", s, truth_a=1)
    saved_run(tmp_path / "a", 0, epochs=10)                          # another setting must not enter the mean
    t = aggregation_table(tmp_path / "a", WEIGHTS)
    assert len(t) == 4 and t.loc[t.epochs == 5, "majority"].tolist() == [1.0, 1.0, 1.0]
    assert t.loc[t.epochs == 5, "mean"].tolist() == pytest.approx([1 / 3] * 3)
    assert t.loc[t.epochs == 5, "recall_mean"].tolist() == [0.0] * 3 and t.loc[t.epochs == 5, "recall_majority"].tolist() == [1.0] * 3
    r = retest_aggregation(t, epochs=5, rho=0.0)
    assert r["decision"] == "majority" and r["macro_f1"]["mean"] == pytest.approx(1 / 3)
    other = retest_aggregation(aggregation_table(tmp_path / "b", WEIGHTS), epochs=5, rho=0.0)
    assert other["decision"] == "mean"                               # the default stays when it is not beaten by a point
    with pytest.raises(ValueError, match="seeds"):
        retest_aggregation(t, epochs=10, rho=0.0)                     # one seed is not enough


def test_ranking_table_scores_saved_predictions_without_thresholds(tmp_path):
    from bright_al.evaluate import BUILDING_COLUMNS
    from bright_al.noto import ranking_table
    assert ranking_table(tmp_path, 0.5).empty and "auc_destroyed" in ranking_table(tmp_path, 0.5).columns
    d = tmp_path / "run_s0" / "random"
    d.mkdir(parents=True)
    (d / "result_r2.json").write_text(json.dumps({"run_id": "run_s0", "seed": 0, "epochs": 2, "rho": 0.5,
                                                  "background": "ignore", "loss_weighted": False}))
    rows = [("t", 1, 3, "test", 0.1, 0.1, 0.8, 0, 0, 9, 0.0), ("t", 2, 1, "test", 0.6, 0.3, 0.1, 9, 0, 0, 0.0),
            ("t", 3, 3, "test", 0.7, 0.2, 0.1, 9, 0, 0, 0.0), ("t", 4, 2, "test", 0.2, 0.5, 0.3, 0, 9, 0, 0.0)]
    pd.DataFrame(rows, columns=BUILDING_COLUMNS).to_csv(d / "test_buildings_r2.csv", index=False)
    t = ranking_table(tmp_path, 0.25)
    assert t.background.tolist() == ["ignore"] and t.seed.tolist() == [0]
    assert t.auc_destroyed.iloc[0] == pytest.approx(0.625)           # A beats both others, B ties one and loses one
    assert t.auc_damaged.iloc[0] == 1.0 and t.recall_at_share.iloc[0] == 0.5
    assert t.lr.tolist() == [1e-4]                                   # results written before the lr setting


def test_learning_rate_is_its_own_setting_and_old_results_count_as_bright_default():
    from bright_al.noto import decide_option, proxy_config
    cfg = proxy_config(0, 2, 0.5, PATHS, lr=1e-5)
    assert cfg["experiment"] == "p1_noto_E2_rho0.5_include_lr1e-05" and cfg["lr"] == 1e-5
    assert proxy_config(0, 2, 0.5, PATHS)["experiment"] == "p1_noto_E2_rho0.5_include"
    with pytest.raises(ValueError):
        proxy_config(0, 2, 0.5, PATHS, lr=0.0)
    old = grid_frame({(2, 0.5): 0.10})                                  # no lr column: written before the setting
    d = decide_option(pd.concat([old, grid_frame({(2, 0.5): 0.12}).assign(lr=1e-5)]), "lr", 1e-4, 1e-5, epochs=2, rho=0.5)
    assert d["lr"] == 1e-5 and d["scores"] == pytest.approx({1e-4: 0.10, 1e-5: 0.12})   # exactly 2 points
    close = pd.concat([old, grid_frame({(2, 0.5): 0.115}).assign(lr=1e-5)])
    assert decide_option(close, "lr", 1e-4, 1e-5, epochs=2, rho=0.5)["lr"] == 1e-4
    with pytest.raises(ValueError, match="seeds"):
        decide_option(pd.concat([old, old.assign(lr=1e-4)]), "lr", 1e-4, 1e-5, epochs=2, rho=0.5)   # six default runs
