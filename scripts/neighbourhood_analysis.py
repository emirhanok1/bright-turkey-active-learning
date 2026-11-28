"""Neighbourhood analysis of test predictions (exploratory; EXPERIMENT_PROTOCOL section 7).

Strata come from bright_al.neighbourhood (all labelled Türkiye buildings as neighbours). Building labels are
rebuilt from the saved per-building votes with the run's aggregator and checked against the saved confusion
matrices before anything is reported.

Inputs (run from the repo root; it reads Kaggle outputs, hence -I):
  python -I scripts/neighbourhood_analysis.py --run-root outputs/p1_upper_bound/session3/p1_upper_bound \
      [--radius 30] [--out outputs/p1_upper_bound/neighbourhood_r30.csv]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.aggregation import Aggregator  # noqa: E402
from bright_al.neighbourhood import STRATA, strata  # noqa: E402

DESTROYED, INTACT = 3, 1
KEY = ["tile", "ann_id"]


def predict(path: Path, agg: Aggregator) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["pred"] = agg.labels(df[["p_intact", "p_damaged", "p_destroyed"]].to_numpy(),
                            df[["v_intact", "v_damaged", "v_destroyed"]].to_numpy())
    return df[KEY + ["label", "pred"]]


def confusion(df: pd.DataFrame) -> list[list[int]]:
    return [[int(((df.label == a) & (df.pred == b)).sum()) for b in (1, 2, 3)] for a in (1, 2, 3)]


def load_models(root: Path) -> dict[str, list[pd.DataFrame]]:
    """Model name -> one prediction table per seed, each checked against its saved confusion matrix."""
    cfgs = sorted((root / "configs").glob("*.yaml"))
    weights = {tuple(yaml.safe_load(p.read_text(encoding="utf-8"))["class_weights"]) for p in cfgs}
    if len(weights) != 1:
        raise RuntimeError(f"runs disagree on vote weights: {weights}")
    agg = Aggregator("weighted", weights.pop())
    zero = predict(root / "zero_shot_test_buildings.csv", agg)
    if confusion(zero) != json.loads((root / "zero_shot_test.json").read_text())["confusion"]:
        raise RuntimeError("zero-shot labels do not reproduce the saved confusion matrix")
    seeds = []
    for run in sorted((root / "runs").glob("*/full")):
        last = max(run.glob("result_r*.json"), key=lambda p: int(p.stem.split("_r")[1]))
        df = predict(run / last.name.replace("result", "test_buildings").replace(".json", ".csv"), agg)
        if confusion(df) != json.loads(last.read_text())["confusion"]:
            raise RuntimeError(f"{run}: labels do not reproduce the saved confusion matrix")
        seeds.append(df)
    return {"zero_shot": [zero], "upper_bound": seeds}


def summarise(tables: list[pd.DataFrame], groups: list[str]) -> pd.DataFrame:
    """Per group: building counts, destroyed recall and intact -> destroyed rate, pooled over seeds."""
    d = pd.concat(tables, ignore_index=True)
    d["hit"] = (d.label == DESTROYED) & (d.pred == DESTROYED)
    d["fp"] = (d.label == INTACT) & (d.pred == DESTROYED)
    d["fp_any"] = (d.label == INTACT) & (d.pred != INTACT)
    g = d.groupby(groups)
    s = len(tables)
    out = pd.DataFrame({
        "n": g.size() / s,
        "n_destroyed": g.apply(lambda x: (x.label == DESTROYED).sum()) / s,
        "destroyed_recall": g.hit.sum() / g.apply(lambda x: (x.label == DESTROYED).sum()).replace(0, np.nan),
        "n_intact": g.apply(lambda x: (x.label == INTACT).sum()) / s,
        "intact_called_destroyed": g.fp.sum() / g.apply(lambda x: (x.label == INTACT).sum()).replace(0, np.nan),
        "intact_called_damaged_or_destroyed": g.fp_any.sum() / g.apply(lambda x: (x.label == INTACT).sum()).replace(0, np.nan),
    })
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True, type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--radius", default=30.0, type=float)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    blds = pd.read_csv(a.buildings)
    city = pd.read_csv(a.manifest).set_index("tile").city
    models = load_models(a.run_root)
    test = models["zero_shot"][0][KEY]
    idx = blds.reset_index().merge(test, on=KEY, how="right")["index"]
    if idx.isna().any() or len(idx) != len(test):
        raise RuntimeError("some test buildings are missing from the building table")
    stratum = pd.Series(strata(blds[["x", "y"]].to_numpy(), blds.label.to_numpy(), idx.to_numpy(), a.radius),
                        index=pd.MultiIndex.from_frame(test))

    rows = []
    for name, tables in models.items():
        tagged = []
        for t in tables:
            t = t.copy()
            t["stratum"] = stratum.loc[list(zip(t.tile, t.ann_id))].to_numpy()
            t["city"] = city.loc[t.tile].to_numpy()
            t["all"] = "all"
            tagged.append(t)
        total = summarise(tagged, ["all"])
        print(f"\n== {name} ({len(tables)} seed(s)), radius {a.radius:g} m; all test buildings:")
        print(total.round(3).to_string(index=False))
        by = summarise(tagged, ["stratum"]).set_index("stratum").reindex(STRATA).reset_index()
        assert abs(by.n.sum() - total.n.iloc[0]) < 1e-9 and abs(by.n_destroyed.sum() - total.n_destroyed.iloc[0]) < 1e-9
        print(by.round(3).to_string(index=False))
        bc = summarise(tagged, ["city", "stratum"])
        rows += [by.assign(model=name, city="all"), bc.assign(model=name)]
    out = pd.concat(rows, ignore_index=True)

    # share of each city's destroyed (and intact) test buildings per stratum; labels only, model-independent
    t = models["zero_shot"][0].assign(stratum=stratum.to_numpy(), city=city.loc[test.tile].to_numpy())
    for lab, name in ((DESTROYED, "destroyed"), (INTACT, "intact")):
        share = pd.crosstab(t.city[t.label == lab], t.stratum[t.label == lab], normalize="index")
        print(f"\n== share of {name} test buildings per stratum, by city:")
        print(share.reindex(columns=[s for s in STRATA if s in share.columns]).round(3).to_string())
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(a.out, index=False)
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
