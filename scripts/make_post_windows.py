"""Map windows of the review crops for the post-event optical (EXPERIMENT_PROTOCOL section 7, change 3).

For every sampled building (name = item id) and reference-card building (name = r<pair>_<label>): the crop
window of make_error_crops in the tile's own grid (EPSG, top-left corner, pixel size), so the post-event image
can be resampled onto exactly the pixels of the other crops. Writes post_windows.csv for
scripts/fetch_post_optical.py.

Run from the repo root:
  python -I scripts/make_post_windows.py
"""
import argparse
import csv
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_error_crops import INSTANCE_ZIP, tile_labels  # noqa: E402
from bright_al.error_analysis import crop_window  # noqa: E402

FIELDS = ["name", "tile", "epsg", "left", "top", "px", "py", "side"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=Path("outputs/error_analysis"), type=Path)
    ap.add_argument("--instance-zip", default=INSTANCE_ZIP, type=Path)
    a = ap.parse_args()
    sample = pd.read_csv(a.dir / "sample.csv")[["item", "tile", "ann_id"]].rename(columns={"item": "name"})
    ref = pd.read_csv(a.dir / "reference.csv")
    ref = pd.DataFrame({"name": [f"r{p}_{lab}" for p, lab in zip(ref.pair, ref.label)], "tile": ref.tile,
                        "ann_id": ref.ann_id})
    labels_zip, rows = zipfile.ZipFile(a.instance_zip), []
    for tile, group in pd.concat([sample, ref]).groupby("tile"):
        labels = tile_labels(labels_zip, tile)
        g = labels.georef
        polygons = {b.ann_id: b.polygon for b in labels.buildings}
        for r in group.itertuples():
            x0, y0, side = crop_window(polygons[r.ann_id], labels.width, labels.height)
            rows.append({"name": r.name, "tile": tile, "epsg": g["epsg"],
                         "left": g["origin_lon"] + x0 * g["pixel_size_lon"],
                         "top": g["origin_lat"] - y0 * g["pixel_size_lat"],
                         "px": g["pixel_size_lon"], "py": g["pixel_size_lat"], "side": side})
    with open(a.dir / "post_windows.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["name"]))
    print(f"{len(rows)} windows; wrote {a.dir / 'post_windows.csv'}")


if __name__ == "__main__":
    main()
