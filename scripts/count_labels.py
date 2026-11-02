"""F1 data pilot: count BRIGHT labels and check the building unit.

Inputs:
  --instance-zip  cvprw26_trainval_instance_labels.zip (Zenodo 20072020, v2.4)
  --target-zip    target.zip with pixel labels (optional; enables class-code and agreement checks)
Outputs (in --out):
  events.csv           tiles and per-class building counts per event
  turkey_tiles.csv     Türkiye tiles: UTM 37N bounds, neighbouring sides, class counts
  turkey_buildings.csv Türkiye buildings: class, area, centroid, edge and overlap info

Run from the repo root (it reads downloaded data, hence -I):
  python -I scripts/count_labels.py --instance-zip <zip> [--target-zip <zip>] --out outputs/f1
"""
import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.footprints import area_centroid, rasterize  # noqa: E402

TARGET_EVENT = "turkey-earthquake"
CLASSES = {1: "intact", 2: "damaged", 3: "destroyed"}  # category_id; BRIGHT cvprw26/src/dataset/classes.py
CLAIM = {"tiles": 1001, "buildings": 119714, 1: 114777, 2: 3080, 3: 1857}  # figures stated in ROADMAP
EDGE_TOL = 1.0  # px; a polygon this close to the border touches the tile edge
SIDES = ("left", "right", "top", "bottom")


def neighbor_sides(tiles: pd.DataFrame) -> np.ndarray:
    """Whether each tile has a neighbour on its left/right/top/bottom edge (same grid, 1 cm tolerance)."""
    b = tiles[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
    out = np.zeros((len(b), 4), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(b):
        vy = (np.minimum(b[:, 3], y1) - np.maximum(b[:, 1], y0)) > 0.01
        vx = (np.minimum(b[:, 2], x1) - np.maximum(b[:, 0], x0)) > 0.01
        out[i] = [(vy & (abs(b[:, 2] - x0) < 0.01)).any(), (vy & (abs(b[:, 0] - x1) < 0.01)).any(),
                  (vx & (abs(b[:, 1] - y1) < 0.01)).any(), (vx & (abs(b[:, 3] - y0) < 0.01)).any()]
    return out


def read_target(tz: zipfile.ZipFile, sample_id: str):
    """Pixel label of a tile plus its GeoTIFF tie point and pixel scale tags."""
    with tz.open(f"target/{sample_id}_building_damage.tif") as f:
        img = Image.open(io.BytesIO(f.read()))
        return np.array(img), img.tag_v2.get(33922), img.tag_v2.get(33550)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance-zip", required=True)
    ap.add_argument("--target-zip")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sys.stdout.reconfigure(encoding="utf-8")

    iz = zipfile.ZipFile(args.instance_zip)
    tz = zipfile.ZipFile(args.target_zip) if args.target_zip else None
    names = sorted(n for n in iz.namelist() if n.endswith("_instance_damage.json"))

    event_rows, tile_rows, bld_rows = [], [], []
    target_values = {}
    georef_mismatch = 0
    for name in names:
        d = json.loads(iz.read(name))
        img = d["images"][0]
        sid = img["sample_id"]
        event = sid.rsplit("_", 1)[0]
        cats = [a["category_id"] for a in d["annotations"]]
        event_rows.append({"event": event, **{c: cats.count(k) for k, c in CLASSES.items()},
                           "other_category": sum(c not in CLASSES for c in cats)})
        if event != TARGET_EVENT:
            continue

        g, w, h = img["geo_reference"], img["width"], img["height"]
        px, py, x_min, y_max = g["pixel_size_lon"], g["pixel_size_lat"], g["origin_lon"], g["origin_lat"]
        tile_rows.append({"tile": sid, "epsg": g["epsg"], "pixel_m": px, "x_min": x_min, "y_min": y_max - h * py,
                          "x_max": x_min + w * px, "y_max": y_max,
                          **{c: cats.count(k) for k, c in CLASSES.items()}, "total": len(cats)})

        tgt = None
        if tz is not None:
            tgt, tie, scale = read_target(tz, sid)
            for v, n in zip(*np.unique(tgt, return_counts=True)):
                target_values[int(v)] = target_values.get(int(v), 0) + int(n)
            if not (np.allclose(tie[3:5], (x_min, y_max), atol=0.01) and np.allclose(scale[:2], (px, py), rtol=1e-6)):
                georef_mismatch += 1

        count = np.zeros((4, h, w), dtype=np.uint16)  # per class: buildings covering each pixel
        crops = []
        for a in d["annotations"]:
            poly = a["segmentation"][0]
            area, cu, cv = area_centroid(poly)
            p = np.asarray(poly).reshape(-1, 2)
            y0, x0, m = rasterize(poly, w, h)
            count[a["category_id"], y0:y0 + m.shape[0], x0:x0 + m.shape[1]] += m
            crops.append((y0, x0, m))
            bld_rows.append({"tile": sid, "ann_id": a["id"], "label": a["category_id"], "area_px": round(area, 2),
                             "area_m2": round(area * px * py, 2), "raster_px": int(m.sum()),
                             "x": round(x_min + cu * px, 3), "y": round(y_max - cv * py, 3),
                             "edge_left": p[:, 0].min() <= EDGE_TOL, "edge_right": p[:, 0].max() >= w - EDGE_TOL,
                             "edge_top": p[:, 1].min() <= EDGE_TOL, "edge_bottom": p[:, 1].max() >= h - EDGE_TOL})
        total = count.sum(axis=0)
        start = len(bld_rows) - len(crops)
        for i, (y0, x0, m) in enumerate(crops):
            r = bld_rows[start + i]
            sub = count[:, y0:y0 + m.shape[0], x0:x0 + m.shape[1]][:, m]  # (class, building pixels)
            r["overlap_px"] = int((sub.sum(axis=0) > 1).sum())
            r["other_class_overlap_px"] = int((np.delete(sub, r["label"], axis=0).sum(axis=0) > 0).sum())
            if tgt is not None:
                vals = tgt[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m]
                r["target_majority"] = int(np.bincount(vals).argmax()) if vals.size else -1
        tile_rows[-1]["overlap_pixels"] = int((total > 1).sum())
        if tgt is not None:
            tile_rows[-1]["unlabeled_building_pixels"] = int(((tgt > 0) & (total == 0)).sum())
            tile_rows[-1]["footprint_background_pixels"] = int(((tgt == 0) & (total > 0)).sum())

    events = pd.DataFrame(event_rows)
    events = events.groupby("event").agg(tiles=("event", "size"), **{c: (c, "sum") for c in CLASSES.values()},
                                         other_category=("other_category", "sum")).reset_index()
    events["total"] = events[list(CLASSES.values())].sum(axis=1)
    events["type"] = events["event"].str.split("-").str[-1]
    tiles = pd.DataFrame(tile_rows)
    sides = neighbor_sides(tiles)
    for j, s in enumerate(SIDES):
        tiles[f"neighbor_{s}"] = sides[:, j]
    blds = pd.DataFrame(bld_rows)
    nb = tiles.set_index("tile").loc[blds["tile"]].reset_index(drop=True)
    blds["split_candidate"] = np.any([blds[f"edge_{s}"].to_numpy() & nb[f"neighbor_{s}"].to_numpy()
                                      for s in SIDES], axis=0)

    events.to_csv(out / "events.csv", index=False)
    tiles.to_csv(out / "turkey_tiles.csv", index=False)
    blds.to_csv(out / "turkey_buildings.csv", index=False)

    # --- Summary ---
    print("== Events (instance labels) ==")
    print(events[["event", "type", "tiles", *CLASSES.values(), "total", "other_category"]].to_string(index=False))
    t = events.set_index("event").loc[TARGET_EVENT]
    print("\n== Türkiye: counted vs claimed ==")
    for key, got in [("tiles", t["tiles"]), ("buildings", t["total"])] + [(k, t[c]) for k, c in CLASSES.items()]:
        label = CLASSES.get(key, key)
        print(f"  {label:10s} counted={int(got):7d}  claimed={CLAIM[key]:7d}  {'OK' if got == CLAIM[key] else 'DIFFERENT'}")
    print(f"  EPSG: {sorted(tiles['epsg'].unique())} | pixel size (m): {sorted(tiles['pixel_m'].round(4).unique())}")

    print("\n== Building unit ==")
    edge = blds[[f"edge_{s}" for s in SIDES]].any(axis=1)
    print(f"  touching a tile edge: {edge.sum()} ({100 * edge.mean():.1f}%); on an edge with a neighbour tile "
          f"(split candidate): {blds['split_candidate'].sum()} ({100 * blds['split_candidate'].mean():.1f}%)")
    print("    split candidates per class: " + ", ".join(
        f"{c}={int(blds.loc[blds['label'] == k, 'split_candidate'].sum())}" for k, c in CLASSES.items()))
    ov = blds["overlap_px"] > 0
    share = blds["overlap_px"] / blds["raster_px"].clip(lower=1)
    print(f"  overlapping another building: {ov.sum()} ({100 * ov.mean():.2f}%); overlapping pixels in total: "
          f"{int(tiles['overlap_pixels'].sum())}")
    print(f"    at most 2% of the footprint (wall strip): {(ov & (share <= 0.02)).sum()}; "
          f"more than 90% inside another building (nested): {(share > 0.9).sum()}")
    print(f"    overlapping a building of another class: {(blds['other_class_overlap_px'] > 0).sum()}; "
          f"such pixels (summed per building): {int(blds['other_class_overlap_px'].sum())}")
    zero = blds["raster_px"] == 0
    print(f"  buildings with zero raster pixels: {zero.sum()}; per class: "
          + ", ".join(f"{c}={int((zero & (blds['label'] == k)).sum())}" for k, c in CLASSES.items())
          + f"; of which split candidates: {int((zero & blds['split_candidate']).sum())}")
    q = blds["area_m2"].quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).round(1)
    print("  area (m²) percentiles: " + ", ".join(f"p{int(k * 100)}={v}" for k, v in q.items()))
    for thr in (5, 10, 20):
        s = blds["area_m2"] < thr
        print(f"  < {thr} m²: {s.sum()} ({100 * s.mean():.2f}%); per class: "
              + ", ".join(f"{c}={int((s & (blds['label'] == k)).sum())}" for k, c in CLASSES.items()))
    print("  median area per class (m²): " + ", ".join(
        f"{c}={blds.loc[blds['label'] == k, 'area_m2'].median():.1f}" for k, c in CLASSES.items()))

    if tz is not None:
        print("\n== Pixel labels (target, Türkiye tiles) ==")
        print("  values and pixel counts: " + ", ".join(f"{v}: {n}" for v, n in sorted(target_values.items())))
        print(f"  tiles whose GeoTIFF georeference differs from the JSON: {georef_mismatch}")
        cm = pd.crosstab(blds["label"], blds["target_majority"])
        print("  instance class (rows) x majority pixel label in the footprint (columns):")
        print("    " + cm.to_string().replace("\n", "\n    "))
        has_px = blds["raster_px"] > 0
        agree = (blds.loc[has_px, "label"] == blds.loc[has_px, "target_majority"]).mean()
        print(f"  agreement (buildings with at least 1 pixel): {100 * agree:.2f}%")
        print(f"  target>0 outside every footprint: {int(tiles['unlabeled_building_pixels'].sum())} px; "
              f"inside a footprint but target=0: {int(tiles['footprint_background_pixels'].sum())} px")
    print(f"\nWritten: {out / 'events.csv'}, {out / 'turkey_tiles.csv'}, {out / 'turkey_buildings.csv'}")


if __name__ == "__main__":
    main()
