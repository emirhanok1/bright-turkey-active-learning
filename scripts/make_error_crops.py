"""Image crops for the error-analysis page (EXPERIMENT_PROTOCOL section 7).

Per sampled building: a square crop centred on the footprint and shifted to lie inside the tile (side
max(200 px, 3 x the bounding box's longer side)) of the pre-event optical image (JPEG, quality 92), the
post-event SAR stretched between the tile's 2nd and 98th percentiles (PNG), the same SAR after a 5 x 5 median
filter (PNG, the page's default view) and, where scripts/fetch_post_optical.py found one, the post-event optical
image on the same window and grid (JPEG); with the footprint in crop coordinates. items.json holds only what
the page shows (item id, settlement, area, tile-edge contact, crop size in metres, footprint, post-event date,
image pack; the true label is no longer shown) and the display order; group, label and predictions stay in
sample.csv. The crops also go into packs of 20 buildings as data URIs, so the page loads a few files.

Run from the repo root (it reads downloaded images, hence -I):
  python -I scripts/make_error_crops.py [--sample-dir outputs/error_analysis] [--tiles data/raw/error_tiles]
"""
import argparse
import base64
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.error_analysis import crop_window, cut, stretch  # noqa: E402
from bright_al.footprints import TileLabels, load_tile_labels  # noqa: E402
from bright_al.tiles import TileStore  # noqa: E402

LABELS = {1: "hasarsız", 2: "hasarlı", 3: "yıkılmış"}
PACK, JPEG_QUALITY, MEDIAN = 20, 92, 5
KINDS = (("pre", "jpg"), ("sar", "png"), ("sars", "png"))  # optical, stretched SAR, smoothed SAR
INSTANCE_ZIP = Path("data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip")


def tile_labels(labels_zip: zipfile.ZipFile, tile: str) -> TileLabels:
    return load_tile_labels(labels_zip.read(f"target_instance_level/{tile}_instance_damage.json"))


def tile_layers(store: TileStore, tile: str, labels: TileLabels) -> dict:
    pre, sar = store.pre(tile), store.post(tile)
    if pre.shape[:2] != (labels.height, labels.width) or sar.shape != pre.shape[:2]:
        raise ValueError(f"{tile}: image and label sizes differ")
    sar = stretch(sar, *np.percentile(sar, [2, 98]))
    return {"pre": pre, "sar": sar, "sars": np.array(Image.fromarray(sar).filter(ImageFilter.MedianFilter(MEDIAN)))}


def save_crops(layers: dict, polygon, labels: TileLabels, folder: Path, name: str) -> dict:
    """Writes <name>_<kind> crops; returns the crop size and the footprint in crop coordinates."""
    x0, y0, side = crop_window(polygon, labels.width, labels.height)
    for kind, ext in KINDS:
        opts = {"quality": JPEG_QUALITY} if ext == "jpg" else {"optimize": True}
        Image.fromarray(cut(layers[kind], x0, y0, side)).save(folder / f"{name}_{kind}.{ext}", **opts)
    return {"side": side, "metres": round(side * labels.georef["pixel_size_lon"]),
            "footprint": np.round(polygon - [x0, y0], 1).tolist()}


def data_uris(folder: Path, name: str) -> dict:
    def uri(path: Path) -> str:
        kind = "jpeg" if path.suffix == ".jpg" else "png"
        return f"data:image/{kind};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
    kinds = KINDS + ((("post", "jpg"),) if (folder / f"{name}_post.jpg").exists() else ())
    return {kind: uri(folder / f"{name}_{kind}.{ext}") for kind, ext in kinds}


def save_post(sample_dir: Path, meta: dict, name: str, side: int, folder: Path) -> dict | None:
    """Post-event optical crop as <name>_post.jpg; returns its date and off-nadir angle, or None."""
    m = meta.get(name)
    if not m or not m["source"]:
        return None
    img = np.load(sample_dir / "post_optical" / f"{name}.npy")
    if img.shape != (side, side, 3):
        raise ValueError(f"{name}: post-event crop {img.shape}, window {side}")
    Image.fromarray(img).save(folder / f"{name}_post.jpg", quality=JPEG_QUALITY)
    return {"date": m["datetime"][:10], "off_nadir": m["off_nadir"]}


def fresh(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.iterdir():
        old.unlink()
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", default=Path("outputs/error_analysis"), type=Path)
    ap.add_argument("--tiles", default=Path("data/raw/error_tiles"), type=Path)
    ap.add_argument("--instance-zip", default=INSTANCE_ZIP, type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis/page"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    sample = pd.read_csv(a.sample_dir / "sample.csv")
    order = json.loads((a.sample_dir / "order.json").read_text(encoding="utf-8"))
    if set(order) != set(sample.item):
        raise ValueError("order.json and sample.csv list different items")
    store, labels_zip = TileStore(a.tiles), zipfile.ZipFile(a.instance_zip)
    post = json.loads((a.sample_dir / "post_optical.json").read_text(encoding="utf-8"))
    img, packs = fresh(a.out / "img"), fresh(a.out / "packs")
    items = []
    for tile, rows in sample.groupby("tile"):
        labels = tile_labels(labels_zip, tile)
        polygons = {b.ann_id: (b.label, b.polygon) for b in labels.buildings}
        layers = tile_layers(store, tile, labels)
        for r in rows.itertuples():
            label, polygon = polygons[r.ann_id]
            if label != r.label:
                raise ValueError(f"{tile} building {r.ann_id}: label {label} in the zip, {r.label} in the sample")
            crop = save_crops(layers, polygon, labels, img, r.item)
            items.append({"item": r.item, "city": r.city, "area_m2": round(r.area_m2), "edge": bool(r.tile_edge),
                          **crop, "post": save_post(a.sample_dir, post, r.item, crop["side"], img),
                          "pack": (int(r.item[1:]) - 1) // PACK + 1})
    items.sort(key=lambda d: d["item"])
    for k in sorted({it["pack"] for it in items}):
        content = {i["item"]: data_uris(img, i["item"]) for i in items if i["pack"] == k}
        (packs / f"pack_{k:02d}.json").write_text(json.dumps(content), encoding="utf-8")
    (a.out / "items.json").write_text(json.dumps({"order": order, "items": items}, ensure_ascii=False),
                                      encoding="utf-8")
    size = sum(p.stat().st_size for p in packs.iterdir()) / 1e6
    print(f"{len(items)} buildings, {len(list(packs.iterdir()))} packs ({size:.1f} MB), {len(order)} shown; "
          f"wrote {a.out}")


if __name__ == "__main__":
    main()
