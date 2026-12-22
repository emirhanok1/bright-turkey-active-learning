"""Error-analysis sample (EXPERIMENT_PROTOCOL section 7; defined in 3fc697f before the draw).

Groups from the upper bound's three seeds (epoch 3), every prediction file checked against its confusion matrix.
Draws 40 KY, 40 BY, 40 YA and a matched DY per YA with default_rng(0), then the display order (160 buildings,
10 shown twice). Writes sample.csv (hidden fields included: group, partner, the 5 % arms' calls), order.json
(item ids as shown) and tiles.txt (the tiles whose images are needed).

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/error_analysis_sample.py --core-roots <root> [<root> ...] --upper-root <root>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from counting_analysis import UPPER_EPOCH, aligned  # noqa: E402
from p3_decision import load  # noqa: E402
from bright_al.error_analysis import display_order, draw_sample, groups  # noqa: E402
from bright_al.predictions import KEY, last_round, vote_aggregator  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402

SEED, PER_GROUP, REPEATS = 0, 40, 10
EDGES = ["edge_left", "edge_right", "edge_top", "edge_bottom"]


def load_test(core_roots, upper_root, manifest_path, buildings_path):
    """Every test building (tile, ann_id, label, city, area_m2, tile_edge) and the checked labels of the upper
    bound (epoch 3) and the three core arms at 5 %, each (seeds, buildings), on the core runs' building order."""
    _, seeds, keys, truth, P, _, _ = load(core_roots)
    agg = vote_aggregator([p for r in (*core_roots, upper_root) for p in (r / "configs").glob("*.yaml")])
    upper = []
    for s in seeds:
        run = upper_root / "runs" / f"p1_upper_bound_s{s}" / "full"
        last = max(int(p.stem.split("_r")[1]) for p in run.glob("result_r*.json"))
        if last != UPPER_EPOCH:
            raise ValueError(f"{run}: the upper bound is epoch {UPPER_EPOCH}, the folder ends at {last}")
        upper.append(aligned(last_round(run, agg), keys, truth, f"upper bound s{s}").pred.to_numpy())
    manifest = SplitManifest.load(manifest_path)
    blds = keys.merge(pd.read_csv(buildings_path), on=KEY, how="left")
    if blds.area_m2.isna().any() or not np.array_equal(blds.label.to_numpy(), truth):
        raise ValueError("building table does not match the test buildings")
    frame = pd.DataFrame({"tile": keys.tile.to_numpy(), "ann_id": keys.ann_id.to_numpy(), "label": truth,
                          "city": [manifest[t].city for t in keys.tile], "area_m2": blds.area_m2.to_numpy(),
                          "tile_edge": blds[EDGES].any(axis=1).to_numpy()})
    return frame, {"upper_bound": np.stack(upper), **P}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--upper-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    frame, models = load_test(a.core_roots, a.upper_root, a.manifest, a.buildings)
    upper = models.pop("upper_bound")
    frame["group"] = groups(frame.label.to_numpy(), upper)
    frame["upper_calls"] = (upper == 3).sum(axis=0)
    for arm, pred in models.items():
        frame[f"{arm}_calls"] = (pred == 3).sum(axis=0)
    print("group sizes:", frame.group.value_counts().to_dict())

    rng = np.random.default_rng(SEED)
    sample = draw_sample(frame, rng, PER_GROUP)
    order = display_order(len(sample), rng, REPEATS)
    # item ids follow first appearance on the page, so they carry no group information
    rank = {pos: k for k, pos in enumerate(dict.fromkeys(order.tolist()))}
    item = [f"b{rank[pos] + 1:03d}" for pos in range(len(sample))]
    item_of = dict(zip(sample.index, item))
    sample["partner"] = [item_of.get(p, "") for p in sample.partner]
    sample.insert(0, "item", item)
    shown = [item[pos] for pos in order]
    sample = sample.rename_axis("row").reset_index().sort_values("item")

    a.out.mkdir(parents=True, exist_ok=True)
    sample.to_csv(a.out / "sample.csv", index=False)
    (a.out / "order.json").write_text(json.dumps(shown), encoding="utf-8")
    tiles = sorted(sample.tile.unique())
    (a.out / "tiles.txt").write_text("\n".join(tiles) + "\n", encoding="utf-8")
    print("sample:", sample.group.value_counts().to_dict(), "| DY match:", sample.match[sample.group == "DY"]
          .value_counts().to_dict(), f"| {len(order)} shown, {len(tiles)} tiles; wrote {a.out}")


if __name__ == "__main__":
    main()
