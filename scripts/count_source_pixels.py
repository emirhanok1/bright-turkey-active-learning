"""Pixel counts per damage class (0-3) over the source tiles; the basis of every class weight in P1.

Türkiye and Noto labels never enter these counts (EXPERIMENT_PROTOCOL section 4). Reads downloaded labels, hence -I.
From the repo root:
  python -I scripts/count_source_pixels.py --target-zip <Zenodo v2.4 target.zip>
Output: splits/source_pixel_counts.json
"""
import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

SOURCE_TILES = Path("splits/source_tiles.txt")
OUT = Path("splits/source_pixel_counts.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-zip", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    raw = SOURCE_TILES.read_bytes()
    tiles = raw.decode("utf-8").split()
    counts = np.zeros(4, dtype=np.int64)
    with zipfile.ZipFile(args.target_zip) as z:
        for tile in tiles:
            label = np.array(Image.open(io.BytesIO(z.read(f"target/{tile}_building_damage.tif"))))
            if label.shape != (1024, 1024) or label.max() > 3:
                raise ValueError(f"{tile}: shape {label.shape}, max {label.max()}")
            counts += np.bincount(label.ravel(), minlength=4)
    doc = {"source_tiles_sha256": hashlib.sha256(raw).hexdigest(), "tiles": len(tiles),
           "pixel_counts": [int(c) for c in counts]}
    OUT.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    share = counts / counts.sum()
    print(f"{len(tiles)} tiles | counts {doc['pixel_counts']} | share " + " ".join(f"{s:.5f}" for s in share))
    print(f"Written: {OUT}")


if __name__ == "__main__":
    main()
