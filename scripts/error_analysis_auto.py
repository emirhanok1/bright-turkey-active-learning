"""Error analysis, automatic part (EXPERIMENT_PROTOCOL section 7; defined in 3fc697f).

For the upper bound (epoch 3) and the three core arms at 5 %, seed means over every test building: what the
destroyed buildings are called; destroyed recall per footprint-area quartile (quartiles of every test building,
as in the H1 script), tile-edge contact and settlement; false alarms by true class and settlement; how many of
the upper bound's consistent misses (KY) each arm misses in every seed. Writes auto.json and prints the tables.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/error_analysis_auto.py --core-roots <root> [<root> ...] --upper-root <root>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_analysis_sample import load_test  # noqa: E402
from bright_al.error_analysis import DESTROYED, groups  # noqa: E402

CLASSES = {1: "intact", 2: "damaged", 3: "destroyed"}


def size_quartile(area: np.ndarray) -> np.ndarray:
    edges = np.quantile(area, [0.25, 0.5, 0.75])
    names = [f"Q1 <{edges[0]:.0f} m2", f"Q2 {edges[0]:.0f}-{edges[1]:.0f}", f"Q3 {edges[1]:.0f}-{edges[2]:.0f}",
             f"Q4 >={edges[2]:.0f} m2"]
    return np.array(names)[np.searchsorted(edges, area, side="right")]


def recall_by(levels: np.ndarray, truth: np.ndarray, models: dict) -> pd.DataFrame:
    rows = {}
    for g in sorted(set(levels)):
        sel = (levels == g) & (truth == DESTROYED)
        if sel.any():
            rows[g] = {"n_destroyed": int(sel.sum()),
                       **{m: float((p[:, sel] == DESTROYED).mean()) for m, p in models.items()}}
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--upper-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis/auto.json"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    frame, models = load_test(a.core_roots, a.upper_root, a.manifest, a.buildings)
    truth = frame.label.to_numpy()
    destroyed = truth == DESTROYED
    report = {"n_destroyed": int(destroyed.sum())}

    called_as = pd.DataFrame({m: {CLASSES[c]: float((p[:, destroyed] == c).sum(axis=1).mean()) for c in CLASSES}
                              for m, p in models.items()}).T
    report["destroyed_called_as"] = called_as.to_dict(orient="index")

    tables = {"size_quartile": size_quartile(frame.area_m2.to_numpy()),
              "tile_edge": np.where(frame.tile_edge, "touches edge", "inside"),
              "city": frame.city.to_numpy()}
    report["recall"] = {k: recall_by(v, truth, models).to_dict(orient="index") for k, v in tables.items()}

    false_alarm = {}
    for m, p in models.items():
        fa = (p == DESTROYED) & ~destroyed
        false_alarm[m] = {"by_class": {CLASSES[c]: float(fa[:, truth == c].sum(axis=1).mean()) for c in (1, 2)},
                          "by_city": {c: float(fa[:, frame.city == c].sum(axis=1).mean())
                                      for c in sorted(frame.city.unique())}}
    report["false_alarms"] = false_alarm

    ky = groups(truth, models["upper_bound"]) == "KY"
    report["upper_bound_misses"] = {"n": int(ky.sum()), **{
        m: int(((p != DESTROYED).all(axis=0) & ky).sum()) for m, p in models.items() if m != "upper_bound"}}

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    with pd.option_context("display.width", 200):
        print(f"destroyed buildings ({report['n_destroyed']}), called as (seed mean):\n{called_as.round(1)}")
        for k in tables:
            print(f"\ndestroyed recall by {k} (seed mean):\n{recall_by(tables[k], truth, models).round(3)}")
        print("\nfalse alarms (seed mean):")
        print(pd.DataFrame({m: {**v["by_class"], **v["by_city"]} for m, v in false_alarm.items()}).round(1))
    print("\nupper bound's consistent misses (KY) also missed by the arm in every seed:", report["upper_bound_misses"])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
