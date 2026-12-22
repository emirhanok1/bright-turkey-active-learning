"""Image crops for the error-analysis page (EXPERIMENT_PROTOCOL section 7).

Per sampled building: a square crop of the pre-event optical and post-event SAR image centred on the footprint
(side max(200 px, 3 x the bounding box's longer side), black outside the tile; SAR stretched between the tile's
2nd and 98th percentiles) and the footprint in crop coordinates. items.json holds only what the page shows
(item id, true label, settlement, area, crop size in metres, footprint) and the display order; group and
predictions stay in sample.csv.

Run from the repo root (it reads downloaded images, hence -I):
  python -I scripts/make_error_crops.py [--sample-dir outputs/error_analysis] [--tiles data/raw/error_tiles]
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.error_analysis import crop_window, cut, stretch  # noqa: E402
from bright_al.footprints import load_tile_labels  # noqa: E402
from bright_al.tiles import TileStore  # noqa: E402

LABELS = {1: "hasarsız", 2: "hasarlı", 3: "yıkılmış"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", default=Path("outputs/error_analysis"), type=Path)
    ap.add_argument("--tiles", default=Path("data/raw/error_tiles"), type=Path)
    ap.add_argument("--instance-zip", type=Path,
                    default=Path("data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip"))
    ap.add_argument("--out", default=Path("outputs/error_analysis/page"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    sample = pd.read_csv(a.sample_dir / "sample.csv")
    order = json.loads((a.sample_dir / "order.json").read_text(encoding="utf-8"))
    if set(order) != set(sample.item):
        raise ValueError("order.json and sample.csv list different items")
    store, labels_zip = TileStore(a.tiles), zipfile.ZipFile(a.instance_zip)
    (a.out / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for tile, rows in sample.groupby("tile"):
        labels = load_tile_labels(labels_zip.read(f"target_instance_level/{tile}_instance_damage.json"))
        polygons = {b.ann_id: (b.label, b.polygon) for b in labels.buildings}
        pre, sar = store.pre(tile), store.post(tile)
        if pre.shape[:2] != (labels.height, labels.width) or sar.shape != pre.shape[:2]:
            raise ValueError(f"{tile}: image and label sizes differ")
        sar = stretch(sar, *np.percentile(sar, [2, 98]))
        for r in rows.itertuples():
            label, polygon = polygons[r.ann_id]
            if label != r.label:
                raise ValueError(f"{tile} building {r.ann_id}: label {label} in the zip, {r.label} in the sample")
            x0, y0, side = crop_window(polygon, labels.width, labels.height)
            Image.fromarray(cut(pre, x0, y0, side)).save(a.out / "img" / f"{r.item}_pre.png", optimize=True)
            Image.fromarray(cut(sar, x0, y0, side)).save(a.out / "img" / f"{r.item}_sar.png", optimize=True)
            items.append({"item": r.item, "label": LABELS[r.label], "city": r.city, "area_m2": round(r.area_m2),
                          "side": side, "metres": round(side * labels.georef["pixel_size_lon"]),
                          "footprint": np.round(polygon - [x0, y0], 1).tolist()})
    items.sort(key=lambda d: d["item"])
    (a.out / "items.json").write_text(json.dumps({"order": order, "items": items}, ensure_ascii=False),
                                      encoding="utf-8")
    size = sum(p.stat().st_size for p in (a.out / "img").glob("*.png")) / 1e6
    print(f"{len(items)} buildings, {2 * len(items)} crops ({size:.1f} MB), {len(order)} shown; wrote {a.out}")


if __name__ == "__main__":
    main()
