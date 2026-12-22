"""Reference card for the error-analysis page (EXPERIMENT_PROTOCOL section 7, change of 22 Dec).

select: pool (non-test) buildings at least as large as the test buildings' 75th area percentile, off the tile
        edge and outside the buffer and zero-pixel lists; reference_pairs with default_rng(0) picks 4 tiles from
        distinct settlements and one intact and one destroyed building in each. Writes reference.csv and
        reference_tiles.txt (fetch them with scripts/fetch_error_tiles.py).
crops:  the same crops as the review page (optical, SAR, smoothed SAR, post-event optical) into
        page/reference.json.

Run from the repo root (crops reads downloaded images, hence -I):
  python -I scripts/make_reference_card.py select
  python -I scripts/fetch_error_tiles.py --tiles outputs/error_analysis/reference_tiles.txt \
      --out data/raw/reference_tiles
  python -I scripts/make_reference_card.py crops
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_error_crops import (INSTANCE_ZIP, LABELS, data_uris, fresh, save_crops, save_post, tile_labels,  # noqa: E402
                              tile_layers)
from bright_al.error_analysis import reference_pairs  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.tiles import TileStore  # noqa: E402

N_TEST = 26326
EDGES = ["edge_left", "edge_right", "edge_top", "edge_bottom"]


def select(a):
    manifest = SplitManifest.load(a.manifest)
    b = pd.read_csv(a.buildings)
    split = [manifest[t] for t in b.tile]
    b["split"] = [s.split for s in split]
    b["city"] = [s.city for s in split]
    excluded = ~np.array([s.usable(r.ann_id) for r, s in zip(b.itertuples(), split)])
    b["tile_edge"] = b[EDGES].any(axis=1)
    test = b[(b.split == "test") & ~excluded]
    if len(test) != N_TEST:
        raise ValueError(f"{len(test)} test buildings, {N_TEST} expected")
    min_area = float(np.quantile(test.area_m2, 0.75))
    ref = reference_pairs(b[(b.split == "pool") & ~excluded], np.random.default_rng(0), min_area)
    ref = ref[["pair", "tile", "ann_id", "label", "city", "area_m2"]]
    ref.to_csv(a.out / "reference.csv", index=False)
    (a.out / "reference_tiles.txt").write_text("\n".join(sorted(ref.tile.unique())) + "\n", encoding="utf-8")
    print(f"min area {min_area:.1f} m2\n{ref.to_string(index=False)}")


def crops(a):
    ref = pd.read_csv(a.out / "reference.csv")
    store, labels_zip = TileStore(a.tiles), zipfile.ZipFile(a.instance_zip)
    post = json.loads((a.out / "post_optical.json").read_text(encoding="utf-8"))
    img = fresh(a.out / "page" / "reference")
    pairs = []
    for (pair, tile), rows in ref.groupby(["pair", "tile"]):
        labels = tile_labels(labels_zip, tile)
        polygons = {b.ann_id: (b.label, b.polygon) for b in labels.buildings}
        layers = tile_layers(store, tile, labels)
        entry = {"pair": int(pair), "city": rows.city.iloc[0]}
        for r in rows.itertuples():
            label, polygon = polygons[r.ann_id]
            if label != r.label:
                raise ValueError(f"{tile} building {r.ann_id}: label {label} in the zip, {r.label} in reference.csv")
            name = f"r{pair}_{r.label}"
            crop = save_crops(layers, polygon, labels, img, name)
            entry[LABELS[r.label]] = {"area_m2": round(r.area_m2), **crop,
                                      "post_meta": save_post(a.out, post, name, crop["side"], img),
                                      **data_uris(img, name)}
        pairs.append(entry)
    (a.out / "page" / "reference.json").write_text(json.dumps({"pairs": pairs}, ensure_ascii=False), encoding="utf-8")
    print(f"{len(pairs)} pairs; wrote {a.out / 'page' / 'reference.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "crops"])
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--tiles", default=Path("data/raw/reference_tiles"), type=Path)
    ap.add_argument("--instance-zip", default=INSTANCE_ZIP, type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    select(a) if a.stage == "select" else crops(a)


if __name__ == "__main__":
    main()
