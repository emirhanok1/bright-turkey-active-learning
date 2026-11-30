import json

import pandas as pd
import pytest
import yaml

from bright_al.predictions import confusion, last_round, read_checked, vote_aggregator

WEIGHTS = [0.05, 0.7, 0.25]


def write_config(path, weights=WEIGHTS):
    path.write_text(yaml.safe_dump({"class_weights": weights}), encoding="utf-8")
    return path


def write_run(tmp_path, matrix):
    rows = [  # tile, ann_id, label, mean probabilities, votes; weighted votes decide
        ("t0", 1, 1, 0.9, 0.05, 0.05, 100, 0, 0),
        ("t0", 2, 3, 0.2, 0.1, 0.7, 10, 0, 40),     # 40 * 0.25 > 10 * 0.05: destroyed
        ("t1", 1, 3, 0.6, 0.3, 0.1, 60, 10, 0),     # 10 * 0.7 > 60 * 0.05: damaged
        ("t1", 2, 2, 0.1, 0.8, 0.1, 0, 30, 0),
    ]
    cols = ["tile", "ann_id", "label", "p_intact", "p_damaged", "p_destroyed", "v_intact", "v_damaged", "v_destroyed"]
    csv = tmp_path / "test_buildings_r1.csv"
    pd.DataFrame(rows, columns=cols).to_csv(csv, index=False)
    res = tmp_path / "result_r1.json"
    res.write_text(json.dumps({"confusion": matrix}), encoding="utf-8")
    return csv, res


def test_labels_follow_the_weighted_vote_and_match_the_saved_matrix(tmp_path):
    agg = vote_aggregator([write_config(tmp_path / "a.yaml"), write_config(tmp_path / "b.yaml")])
    csv, res = write_run(tmp_path, [[1, 0, 0], [0, 1, 0], [0, 1, 1]])
    df = read_checked(csv, res, agg)
    assert list(df.columns) == ["tile", "ann_id", "label", "pred", "p_destroyed"]
    assert list(df.pred) == [1, 3, 2, 2]
    assert confusion(df) == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]


def test_a_mismatching_matrix_is_refused(tmp_path):
    agg = vote_aggregator([write_config(tmp_path / "a.yaml")])
    csv, res = write_run(tmp_path, [[1, 0, 0], [0, 1, 0], [0, 0, 2]])
    with pytest.raises(ValueError, match="do not reproduce"):
        read_checked(csv, res, agg)


def test_last_round_picks_the_highest_round_number(tmp_path):
    agg = vote_aggregator([write_config(tmp_path / "a.yaml")])
    csv, res = write_run(tmp_path, [[1, 0, 0], [0, 1, 0], [0, 1, 1]])
    for r in (2, 10):                       # 10 must win over 2 (numeric, not text order)
        (tmp_path / f"test_buildings_r{r}.csv").write_text(csv.read_text(), encoding="utf-8")
    (tmp_path / "result_r2.json").write_text(json.dumps({"confusion": [[0] * 3] * 3}), encoding="utf-8")
    (tmp_path / "result_r10.json").write_text(res.read_text(), encoding="utf-8")
    assert confusion(last_round(tmp_path, agg)) == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]
    with pytest.raises(ValueError, match="no evaluated round"):
        last_round(tmp_path / "missing", agg)


def test_runs_with_different_weights_are_refused(tmp_path):
    with pytest.raises(ValueError, match="disagree"):
        vote_aggregator([write_config(tmp_path / "a.yaml"), write_config(tmp_path / "b.yaml", [0.1, 0.6, 0.3])])
