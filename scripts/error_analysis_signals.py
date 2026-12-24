"""Error analysis, automatic measures A1-A6 (EXPERIMENT_PROTOCOL section 7, change 4; defined in 7f10eae).

Every test building of groups KY/BY/YA/DY in the 54 tiles of tiles.txt: attached to another building within
1 m (A1), buildings within 30 m (A2), and the post-event SAR around it (A3 footprint median percentile, A4
bright share in the footprint, A5 bright and A6 dark share in a 10 m ring). Compares KY - BY and YA - DY with
a block bootstrap, plain and standardised to the area quartiles. Writes signals.csv and signals.json.

Run from the repo root (it reads downloaded imagery, hence -I):
  python -I scripts/error_analysis_signals.py --core-roots <root> [<root> ...] --upper-root <root>
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from error_analysis_sample import load_test  # noqa: E402
from make_error_crops import INSTANCE_ZIP, tile_labels  # noqa: E402
from bright_al.error_analysis import (building_signals, compare, groups, nodata_mask,  # noqa: E402
                                      percentile_ranks)
from bright_al.footprints import rasterize  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.tiles import TileStore  # noqa: E402

ATTACH_M, RING_M, NEIGHBOUR_M = 1.0, 10.0, 30.0
MEASURES = ("attached", "neighbours", "sar_median", "fp_bright", "ring_bright", "ring_dark")
COMPARISONS = (("KY", "BY"), ("YA", "DY"))


def tile_measures(store: TileStore, labels, tile: str, ann_ids) -> list[dict]:
    sar = store.post(tile)
    if sar.shape != (labels.height, labels.width):
        raise ValueError(f"{tile}: SAR and label sizes differ")
    ranks = percentile_ranks(sar, ~nodata_mask(sar))
    ids = np.zeros(sar.shape, dtype=np.int32)
    index = {}
    for k, b in enumerate(labels.buildings, start=1):
        y0, x0, mask = rasterize(b.polygon, labels.width, labels.height)
        ids[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][mask] = k
        index[b.ann_id] = k
    px = labels.georef["pixel_size_lon"]
    attach_px, ring_px = int(round(ATTACH_M / px)), int(round(RING_M / px))
    return [{"tile": tile, "ann_id": a, **building_signals(ids, index[a], ranks, attach_px, ring_px)}
            for a in ann_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--upper-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--tiles", default=Path("data/raw/error_tiles"), type=Path)
    ap.add_argument("--tile-list", default=Path("outputs/error_analysis/tiles.txt"), type=Path)
    ap.add_argument("--instance-zip", default=INSTANCE_ZIP, type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    frame, models = load_test(a.core_roots, a.upper_root, a.manifest, a.buildings)
    frame["group"] = groups(frame.label.to_numpy(), models["upper_bound"])
    edges = np.quantile(frame.area_m2, [0.25, 0.5, 0.75])  # every test building, as in the automatic part
    frame["area_q"] = np.searchsorted(edges, frame.area_m2, side="right") + 1
    tiles = a.tile_list.read_text(encoding="utf-8").split()
    sub = frame[frame.tile.isin(tiles) & (frame.group != "")].copy()

    everyone = pd.read_csv(a.buildings, usecols=["tile", "ann_id", "x", "y"])
    tree = cKDTree(everyone[["x", "y"]].to_numpy())
    xy = sub.merge(everyone, on=["tile", "ann_id"], how="left")[["x", "y"]].to_numpy()
    if np.isnan(xy).any():
        raise ValueError("buildings without coordinates")
    sub["neighbours"] = [len(n) - 1 for n in tree.query_ball_point(xy, r=NEIGHBOUR_M)]

    store, labels_zip = TileStore(a.tiles), zipfile.ZipFile(a.instance_zip)
    rows = []
    for tile, part in sub.groupby("tile"):
        rows += tile_measures(store, tile_labels(labels_zip, tile), tile, part.ann_id.tolist())
    sub = sub.merge(pd.DataFrame(rows), on=["tile", "ann_id"], how="left", validate="one_to_one")
    sub["attached"] = sub.attached.astype(float)
    manifest = SplitManifest.load(a.manifest)
    sub["block"] = [manifest[t].block for t in sub.tile]

    results = []
    for m in MEASURES:
        for g, h in COMPARISONS:
            for kind, strata in (("plain", None), ("area_standardised", sub.area_q.to_numpy())):
                results.append({"measure": m, "kind": kind,
                                **compare(sub[m].to_numpy(), sub.group.to_numpy(), sub.block.to_numpy(), g, h,
                                          strata=strata)})
    res = pd.DataFrame(results)
    cols = ["tile", "ann_id", "group", "label", "city", "area_m2", "area_q", "block", *MEASURES]
    sub[cols].to_csv(a.out / "signals.csv", index=False)
    summary = {"tiles": len(tiles), "blocks": int(sub.block.nunique()),
               "groups": sub.group.value_counts().to_dict(),
               "sar_missing": sub[sub.sar_median.isna()].group.value_counts().to_dict(),
               "area_quartile_edges_m2": edges.round(1).tolist(),
               "group_means": sub.groupby("group")[list(MEASURES)].mean().round(4).to_dict(orient="index"),
               "comparisons": results}
    (a.out / "signals.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")

    print(f"{len(sub)} buildings in {len(tiles)} tiles, {summary['blocks']} blocks:", summary["groups"],
          "| no SAR measure:", summary["sar_missing"])
    print("group means:\n", sub.groupby("group")[list(MEASURES)].mean().round(3).loc[["KY", "BY", "YA", "DY"]])
    with pd.option_context("display.width", 200):
        print(res[["measure", "kind", "a", "b", "n_a", "n_b", "mean_a", "mean_b", "diff", "lo", "hi", "nan_share"]]
              .round(3).to_string(index=False))
    print(f"wrote {a.out / 'signals.csv'} and signals.json")


if __name__ == "__main__":
    main()
