"""Noto proxy-target split (EXPERIMENT_PROTOCOL section 4): F1's block rules on the 70 instance-labelled tiles.

Two changes, both forced by the data (EXPERIMENT_PROTOCOL section 4):
- Blocks are 2 x 2 tiles. A block keeps nearby, correlated buildings on one side, so its size in metres is what
  matters: Noto tiles are 485 m, so 2 x 2 tiles = 0.97 km, inside Türkiye's 0.94-1.08 km (3 x 3 tiles of 312-358 m).
  With 3 x 3 Noto tiles (1.46 km) no set of test blocks meets the acceptance rules.
- Test blocks come from an exhaustive search instead of make_split.pick_test. One tile holds 46 % of the destroyed
  buildings, and with 11 candidate blocks the stratified draw never reaches an acceptable set. Every block set that
  meets F1's acceptance rules is listed and one is drawn with SEED; the rules use labels only, never model output.

Noto tiles are georeferenced in EPSG:4326. They are projected to metres with an equirectangular projection whose
x scale is the tiles' own pixel aspect (pixel_size_lat / pixel_size_lon = cos 37.41 deg; the area lies at 37.39 deg),
so pixels and tiles are square in metres, as make_split's grid code expects. The map is linear (the tile grid stays
aligned) and its distance error over the 5 km area is about 0.03 %.
Two steps, as in F1 (count_labels.py, then make_split.py). From the repo root:
  python -I scripts/make_noto_split.py tables --instance-zip <zip>   # reads downloaded labels -> outputs/noto/
  python scripts/make_noto_split.py split                            # derived tables -> manifest and map
Outputs: splits/noto_split_manifest.csv (+ .sha256), docs/img/noto_block_map.png.
"""
import argparse
import hashlib
import itertools
import json
import math
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bright_al.footprints import area_centroid, rasterize  # noqa: E402

EVENT = "noto-earthquake"
LAT0, LON0 = 37.39, 136.90                   # near the tile-cluster centre (37.3948 N, 136.9043 E)
METRES_PER_DEGREE = math.pi / 180 * 6_371_008.8
EDGE_TOL = 1.0                               # px, as in count_labels.py
BLOCK_TILES = 2                              # 0.97 km blocks; see the module docstring
SEED = 0
TABLES = Path("outputs/noto")
# One cluster, so no city rule; the 20-30 % shares give 158-237 of the 791 destroyed buildings in test.
NOTO_RULES = dict(min_test_destroyed=0, min_test_blocks=2, min_test_cities=1, share_range=(0.20, 0.30))


def to_metres(lon, lat, x_scale: float):
    return (np.asarray(lon) - LON0) * x_scale * METRES_PER_DEGREE, (np.asarray(lat) - LAT0) * METRES_PER_DEGREE


def read_tables(instance_zip: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tile_rows, bld_rows = [], []
    with zipfile.ZipFile(instance_zip) as z:
        for name in sorted(n for n in z.namelist() if EVENT in n and n.endswith("_instance_damage.json")):
            img = json.loads(z.read(name))
            meta, g = img["images"][0], img["images"][0]["geo_reference"]
            if g["epsg"] != 4326:
                raise ValueError(f"{name}: expected EPSG:4326, got {g['epsg']}")
            w, h, plon, plat = meta["width"], meta["height"], g["pixel_size_lon"], g["pixel_size_lat"]
            xs = plat / plon                         # square pixels in metres
            if abs(xs - math.cos(math.radians(LAT0))) > 1e-3:
                raise ValueError(f"{name}: pixel aspect {xs:.5f} is not cos(latitude)")
            (x0, x1), (y0, y1) = to_metres([g["origin_lon"], g["origin_lon"] + w * plon], [g["origin_lat"]] * 2, xs)[0], \
                to_metres([g["origin_lon"]] * 2, [g["origin_lat"] - h * plat, g["origin_lat"]], xs)[1]
            tile_rows.append({"tile": meta["sample_id"], "x_min": x0, "x_max": x1, "y_min": y0, "y_max": y1})
            for a in img["annotations"]:
                poly = a["segmentation"][0]
                _, cu, cv = area_centroid(poly)
                p = np.asarray(poly).reshape(-1, 2)
                x, y = to_metres(g["origin_lon"] + cu * plon, g["origin_lat"] - cv * plat, xs)
                bld_rows.append({"tile": meta["sample_id"], "ann_id": a["id"], "label": a["category_id"],
                                 "raster_px": int(rasterize(poly, w, h)[2].sum()), "x": float(x), "y": float(y),
                                 "edge_left": p[:, 0].min() <= EDGE_TOL, "edge_right": p[:, 0].max() >= w - EDGE_TOL,
                                 "edge_top": p[:, 1].min() <= EDGE_TOL, "edge_bottom": p[:, 1].max() >= h - EDGE_TOL})
    return pd.DataFrame(tile_rows), pd.DataFrame(bld_rows)


def acceptable_sets(blocks: pd.DataFrame, rules, min_block: int) -> list[tuple[str, ...]]:
    """Every set of candidate blocks (>= min_block valid buildings) that `make_split.acceptable` passes."""
    import make_split as ms
    cand = sorted(blocks.index[blocks.n >= min_block])
    if len(cand) > 16:
        raise ValueError(f"{len(cand)} candidate blocks: too many for an exhaustive search")
    return [c for k in range(1, len(cand) + 1) for c in itertools.combinations(cand, k)
            if ms.acceptable(blocks, list(c), rules)]


def split(splits: Path, map_path: Path) -> None:
    import make_split as ms  # matplotlib: not importable under -I, so only in this step
    tiles = pd.read_csv(TABLES / "noto_tiles.csv")
    blds = pd.read_csv(TABLES / "noto_buildings.csv")
    rules = ms.SplitRules(**NOTO_RULES)
    cities = {"noto": ("Noto", float(((tiles.x_min + tiles.x_max) / 2).mean()), float(((tiles.y_min + tiles.y_max) / 2).mean()))}
    tiles = ms.assign_blocks(tiles, cities, BLOCK_TILES)
    blds = blds.merge(tiles[["tile", "city", "block", "gx", "gy"]], on="tile")
    valid = blds[blds.raster_px > 0]
    blocks = valid.groupby("block").agg(city=("city", "first"), n=("label", "size"),
                                        des=("label", lambda s: int((s == 3).sum())))
    options = acceptable_sets(blocks, rules, ms.MIN_TEST_BLOCK)
    if not options:
        sys.exit("No Noto split satisfies the rules.")
    test_blocks = list(options[np.random.default_rng(SEED).integers(len(options))])
    tiles["test"] = tiles.block.isin(test_blocks)
    blds["test"] = blds.block.isin(test_blocks)
    blds["buffer"] = ms.buffer_mask(tiles, blds, cities) & (blds.raster_px > 0)
    blds["split"] = np.select([blds.raster_px == 0, blds.test, blds.buffer], ["zero_pixel", "test", "buffer"], "pool")

    ids = lambda kind: blds[blds.split == kind].groupby("tile").ann_id.agg(lambda s: ";".join(map(str, sorted(s))))
    manifest = tiles[["tile", "city", "block"]].assign(split=np.where(tiles.test, "test", "pool"))
    manifest["buffer_ann_ids"] = manifest.tile.map(ids("buffer")).fillna("")
    manifest["zero_pixel_ann_ids"] = manifest.tile.map(ids("zero_pixel")).fillna("")
    splits.mkdir(parents=True, exist_ok=True)
    path = splits / "noto_split_manifest.csv"
    manifest.sort_values("tile").to_csv(path, index=False, lineterminator="\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n", encoding="utf-8", newline="\n")
    side = float((tiles.x_max - tiles.x_min).iloc[0])
    ms.draw_map(tiles, blds, map_path, SEED, cities, tile_note=f"Tile side {side:.0f} m", block_tiles=BLOCK_TILES)

    cls = {1: "intact", 2: "damaged", 3: "destroyed"}
    print(f"Acceptable block sets: {len(options)} (seed {SEED}) | blocks {len(blocks)} | test blocks {test_blocks} "
          f"({int((blocks.loc[test_blocks].des > 0).sum())} with destroyed) | tiles test {int(tiles.test.sum())} / {len(tiles)}")
    print(pd.crosstab(blds.split, blds.label, margins=True, margins_name="total").rename(columns=cls).to_string())
    print(f"Written: {path} (sha256 {digest}), {map_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--instance-zip", required=True)
    s = sub.add_parser("split")
    s.add_argument("--splits", default="splits")
    s.add_argument("--map", default="docs/img/noto_block_map.png")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if args.step == "tables":
        tiles, blds = read_tables(args.instance_zip)
        TABLES.mkdir(parents=True, exist_ok=True)
        tiles.to_csv(TABLES / "noto_tiles.csv", index=False)
        blds.to_csv(TABLES / "noto_buildings.csv", index=False)
        print(f"{len(tiles)} tiles, {len(blds)} buildings -> {TABLES}")
    else:
        split(Path(args.splits), Path(args.map))


if __name__ == "__main__":
    main()
