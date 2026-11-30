"""Per-building test predictions saved by the runs (test_buildings_r*.csv), relabelled with the run's aggregator
and checked against the confusion matrix saved with them before any analysis uses them."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

from .aggregation import Aggregator

KEY = ["tile", "ann_id"]
PROBS = ["p_intact", "p_damaged", "p_destroyed"]
VOTES = ["v_intact", "v_damaged", "v_destroyed"]


def vote_aggregator(config_paths) -> Aggregator:
    """The weighted vote shared by the runs; refuses runs that disagree on the weights."""
    weights = {tuple(yaml.safe_load(Path(p).read_text(encoding="utf-8"))["class_weights"]) for p in config_paths}
    if len(weights) != 1:
        raise ValueError(f"runs disagree on vote weights: {sorted(weights)}")
    return Aggregator("weighted", weights.pop())


def confusion(df: pd.DataFrame) -> list[list[int]]:
    """Rows: true label 1..3, columns: predicted label 1..3."""
    return [[int(((df.label == a) & (df.pred == b)).sum()) for b in (1, 2, 3)] for a in (1, 2, 3)]


def read_checked(csv_path, result_path, agg: Aggregator) -> pd.DataFrame:
    """Columns tile, ann_id, label, pred, p_destroyed (mean destroyed probability over the footprint, the ranking score);
    raises unless the labels reproduce the saved confusion matrix."""
    df = pd.read_csv(csv_path)
    df["pred"] = agg.labels(df[PROBS].to_numpy(), df[VOTES].to_numpy())
    df = df[KEY + ["label", "pred", "p_destroyed"]]
    if confusion(df) != json.loads(Path(result_path).read_text(encoding="utf-8"))["confusion"]:
        raise ValueError(f"{csv_path}: labels do not reproduce the confusion matrix in {result_path}")
    return df


def last_round(arm_dir, agg: Aggregator) -> pd.DataFrame:
    """Checked predictions of the latest evaluated round in an arm directory (result_r<k>.json)."""
    results = list(Path(arm_dir).glob("result_r*.json"))
    if not results:
        raise ValueError(f"{arm_dir}: no evaluated round")
    last = max(results, key=lambda p: int(p.stem.split("_r")[1]))
    return read_checked(last.with_name(last.name.replace("result", "test_buildings").replace(".json", ".csv")),
                        last, agg)


def zero_shot(run_root, agg: Aggregator) -> pd.DataFrame:
    """Checked predictions of the untrained model (lower bound), saved by the upper-bound notebook."""
    root = Path(run_root)
    return read_checked(root / "zero_shot_test_buildings.csv", root / "zero_shot_test.json", agg)
