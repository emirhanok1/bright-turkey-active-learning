"""Layers of the web damage map (ROADMAP P5; map models fixed in EXPERIMENT_PROTOCOL section 7).

Every test building with its footprint, true label and, for each arm at 5 % (seed 0), the predicted class and
the mean destroyed probability over the footprint (the uncertainty shown on the map). As context, every other
BRIGHT building of the 1,001 tiles with its true label only (pool tiles: their labels trained the models, so no
predictions are shown there), and the outline of each test block. Two steps, because the second needs rasterio,
which lives in its own environment:

  python -I scripts/export_map_layers.py prepare --p3 <p3_core_s0 root>        # -> outputs/maps/web/buildings_utm.json
  <geo-env>/Scripts/python.exe -I scripts/export_map_layers.py project          # -> outputs/maps/web/site/data/*.geojson
"""
import argparse
import json
import sys
from pathlib import Path

OUT = Path("outputs/maps/web")
ARMS = ("random", "entropy", "kcenter")
LAYERS = ("truth",) + ARMS


def prepare(a) -> None:
    import zipfile

    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from bright_al.footprints import area_centroid, load_tile_labels
    from bright_al.predictions import KEY, read_checked, vote_aggregator
    from bright_al.splits import TEST, SplitManifest
    from bright_al.web_map import POOL_ROLE, context_role, tile_bounds, to_map

    agg = vote_aggregator(sorted((a.p3 / "configs").glob("*.yaml")))
    run = a.p3 / "runs" / "p3_core_s0"
    table = None
    for arm in ARMS:
        df = read_checked(run / arm / "test_buildings_r4.csv", run / arm / "result_r4.json", agg)
        df = df.rename(columns={"pred": arm, "p_destroyed": f"{arm}_p"})
        table = df.rename(columns={"label": "truth"}) if table is None else \
            table.merge(df.drop(columns="label"), on=KEY, how="outer", validate="one_to_one")
    blds = pd.read_csv(a.buildings, usecols=KEY + ["x", "y", "area_m2"])
    table = table.merge(blds, on=KEY, how="left", validate="one_to_one")
    manifest = SplitManifest.load(a.manifest)
    table["city"] = [manifest[t].city for t in table.tile]
    if table.isna().any().any():
        raise RuntimeError("some test buildings lack a prediction or a position")

    zf = zipfile.ZipFile(a.instance_zip)
    cities, epsg, worst = {}, {}, 0.0
    for tile, rows in table.groupby("tile"):
        labels = load_tile_labels(zf.read(f"target_instance_level/{tile}_instance_damage.json"))
        g = labels.georef
        epsg[tile] = int(g["epsg"])
        polygons = {b.ann_id: (b.label, b.polygon) for b in labels.buildings}
        for r in rows.itertuples():
            label, polygon = polygons[r.ann_id]
            if label != r.truth:
                raise ValueError(f"{tile} building {r.ann_id}: label {label} in the zip, {r.truth} in the predictions")
            _, cu, cv = area_centroid(polygon)
            cx, cy = g["origin_lon"] + cu * g["pixel_size_lon"], g["origin_lat"] - cv * g["pixel_size_lat"]
            worst = max(worst, abs(cx - r.x), abs(cy - r.y))
            props = {"id": f"{tile[-8:]}-{r.ann_id}", "area": round(r.area_m2), "truth": int(r.truth),
                     **{arm: int(getattr(r, arm)) for arm in ARMS},
                     **{f"{arm}_p": round(float(getattr(r, f"{arm}_p")), 3) for arm in ARMS}}
            cities.setdefault(r.city, []).append({"tile": tile, "ring": to_map(polygon, g), "props": props})
    if worst > 0.01:
        raise ValueError(f"footprint centroids are up to {worst:.3f} m from the F1 building table")

    shown = set(zip(table.tile, table.ann_id))
    context, blocks, tiles = {}, {}, {}
    for tile in manifest.tiles():
        s, labels = manifest[tile], load_tile_labels(zf.read(f"target_instance_level/{tile}_instance_damage.json"))
        g = labels.georef
        epsg[tile] = int(g["epsg"])
        for b in labels.buildings:
            if (tile, b.ann_id) not in shown:     # pool, buffer and pixel-less buildings: true label and role only
                role = context_role(s, b.ann_id)
                if s.split == TEST and role == POOL_ROLE:
                    raise ValueError(f"{tile} building {b.ann_id}: usable test building without a prediction")
                context.setdefault(s.city, []).append({"tile": tile, "ring": to_map(b.polygon, g),
                                                       "props": {"t": int(b.label), "s": role}})
        x0, y0, x1, y1 = tile_bounds(g, labels.width, labels.height)
        tiles[tile] = {"city": s.city, "split": s.split, "epsg": epsg[tile], "bounds": [x0, y0, x1, y1]}
        if s.split == TEST:
            blk = blocks.setdefault(s.block, {"city": s.city, "epsg": epsg[tile], "bounds": [x0, y0, x1, y1]})
            if blk["epsg"] != epsg[tile]:
                raise ValueError(f"block {s.block} spans two map projections")
            blk["bounds"] = [min(blk["bounds"][0], x0), min(blk["bounds"][1], y0),
                             max(blk["bounds"][2], x1), max(blk["bounds"][3], y1)]
    sub = table.assign(block=[manifest[t].block for t in table.tile])
    for name, rows in sub.groupby("block"):
        blocks[name].update(buildings=int(len(rows)), destroyed=int((rows.truth == 3).sum()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "buildings_utm.json").write_text(json.dumps({"epsg": epsg, "cities": cities, "context": context,
                                                        "blocks": blocks, "tiles": tiles}), encoding="utf-8")
    counts = {c: len(v) for c, v in cities.items()}
    print(f"{len(table)} test buildings, {int((table.truth == 3).sum())} destroyed, {sum(map(len, context.values()))} "
          f"context buildings, {len(blocks)} test blocks, EPSG {sorted(set(epsg.values()))}, centroid check "
          f"{worst * 1000:.1f} mm; {counts}; wrote {OUT / 'buildings_utm.json'}")


def _to_wgs84(rings_by_epsg: dict[int, list], transform) -> None:
    """Projects every ring in place: one call per map projection."""
    for code, rings in rings_by_epsg.items():
        xs = [x for r in rings for x, _ in r]
        ys = [y for r in rings for _, y in r]
        lon, lat = transform(f"EPSG:{code}", "EPSG:4326", xs, ys)
        i = 0
        for r in rings:
            n = len(r)
            r[:] = [[round(x, 6), round(y, 6)] for x, y in zip(lon[i:i + n], lat[i:i + n])]
            i += n


def _bounds(rings) -> list[float]:
    lons = [p[0] for r in rings for p in r]
    lats = [p[1] for r in rings for p in r]
    return [min(lons), min(lats), max(lons), max(lats)]


def _write(path: Path, feats: list[dict], kind: str = "Polygon") -> None:
    geo = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": f["props"], "geometry": {"type": kind, "coordinates": [f["ring"]]}}
        for f in feats]}
    path.write_text(json.dumps(geo, separators=(",", ":")), encoding="utf-8")


def _holdout_tiles(target_zip: Path, known: set[str]) -> list[dict]:
    """Türkiye tiles with pixel labels but no published building labels (the 2026 holdout): their extents."""
    import zipfile

    import rasterio

    out = []
    for name in zipfile.ZipFile(target_zip).namelist():
        tile = Path(name).name.replace("_building_damage.tif", "")
        if not tile.startswith("turkey-earthquake_") or tile in known:
            continue
        with rasterio.open(f"/vsizip/{target_zip.resolve().as_posix()}/{name}") as r:
            x0, y0, x1, y1 = r.bounds
            code = r.crs.to_epsg()
        out.append({"tile": tile, "epsg": code, "ring": [[x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, y1]]})
    return out


def project(a) -> None:
    import numpy as np
    from rasterio.warp import transform

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from bright_al.web_map import OUTCOMES, audit_list, outcomes, probability_summary

    data = json.loads((OUT / "buildings_utm.json").read_text(encoding="utf-8"))
    for block in data["blocks"].values():                       # tile bounds -> closed ring of the block outline
        x0, y0, x1, y1 = block["bounds"]
        block["ring"] = [[x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, y1]]
    by_epsg = {}
    for group in ("cities", "context"):
        for feats in data[group].values():
            for f in feats:
                by_epsg.setdefault(data["epsg"][f["tile"]], []).append(f["ring"])
    for block in data["blocks"].values():
        by_epsg.setdefault(block["epsg"], []).append(block["ring"])
    for t in data["tiles"].values():
        x0, y0, x1, y1 = t["bounds"]
        t["ring"] = [[x0, y1], [x1, y1], [x1, y0], [x0, y0], [x0, y1]]
        by_epsg.setdefault(t["epsg"], []).append(t["ring"])
    holdout = _holdout_tiles(a.target_zip, set(data["tiles"]))
    for t in holdout:
        by_epsg.setdefault(t["epsg"], []).append(t["ring"])
    _to_wgs84(by_epsg, transform)
    centre = lambda ring: np.mean(ring[:4], axis=0)
    known = [(centre(t["ring"]), t["city"]) for t in data["tiles"].values()]
    for t in holdout:                        # a holdout tile belongs to the settlement of its nearest labelled tile
        dist, city = min((float(np.hypot(*(centre(t["ring"]) - c))), name) for c, name in known)
        if dist > 0.05:
            raise ValueError(f"holdout tile {t['tile']} is {dist:.3f} degrees from every labelled tile")
        t["city"] = city

    out = OUT / "site" / "data"
    out.mkdir(parents=True, exist_ok=True)
    index, total = {}, {"buildings": 0, "destroyed": 0, **{arm: dict.fromkeys(OUTCOMES, 0) for arm in ARMS}}
    every, audit = [], {}                                       # all test buildings (top-k totals); audit lists
    for city, feats in data["cities"].items():
        _write(out / f"{city}.geojson", feats)
        _write(out / f"{city}_context.geojson", data["context"].get(city, []))
        blocks = {k: b for k, b in data["blocks"].items() if b["city"] == city}
        focus = max(blocks.values(), key=lambda b: (b["destroyed"], b["buildings"]))
        truth = np.array([f["props"]["truth"] for f in feats])
        index[city] = {"bounds": _bounds([b["ring"] for b in blocks.values()]), "focus": _bounds([focus["ring"]]),
                       "buildings": len(feats), "destroyed": int((truth == 3).sum()), "blocks": len(blocks),
                       "context": len(data["context"].get(city, [])),
                       "counts": {layer: {str(c): sum(f["props"][layer] == c for f in feats) for c in (1, 2, 3)}
                                  for layer in LAYERS},
                       "outcomes": {arm: outcomes(truth, [f["props"][arm] for f in feats]) for arm in ARMS},
                       "probability": {arm: probability_summary(truth, [f["props"][f"{arm}_p"] for f in feats])
                                       for arm in ARMS}}
        ctx = [f["props"]["s"] for f in data["context"].get(city, [])]
        index[city]["split"] = {
            "test_tiles": sum(t["city"] == city and t["split"] == "test" for t in data["tiles"].values()),
            "pool_tiles": sum(t["city"] == city and t["split"] == "pool" for t in data["tiles"].values()),
            "holdout_tiles": sum(t["city"] == city for t in holdout),
            "pool_buildings": ctx.count(0), "buffer_buildings": ctx.count(1), "pixelless_buildings": ctx.count(2)}
        every += [f["props"] for f in feats]
        audit[city] = {arm: audit_list(feats, arm) for arm in ARMS}
        total["buildings"] += len(feats)
        total["destroyed"] += index[city]["destroyed"]
        for arm in ARMS:
            for k in OUTCOMES:
                total[arm][k] += index[city]["outcomes"][arm][k]
    for arm in ARMS:
        total[arm]["probability"] = probability_summary([q["truth"] for q in every], [q[f"{arm}_p"] for q in every])
    _write(out / "blocks.geojson", [{"ring": b["ring"], "props": {"block": k, "city": b["city"],
                                                                  "destroyed": b["destroyed"]}}
                                    for k, b in sorted(data["blocks"].items())])
    _write(out / "tiles.geojson", [{"ring": t["ring"], "props": {"role": t["split"], "city": t["city"]}}
                                   for _, t in sorted(data["tiles"].items())]
           + [{"ring": t["ring"], "props": {"role": "holdout", "city": t["city"]}} for t in holdout])
    total["split"] = {k: sum(v["split"][k] for v in index.values()) for k in next(iter(index.values()))["split"]}
    (out / "audit.json").write_text(json.dumps(audit, separators=(",", ":")), encoding="utf-8")
    (out / "index.json").write_text(json.dumps({"cities": index, "total": total}, ensure_ascii=False),
                                    encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"{len(index)} cities, {total['buildings']} test buildings ({total['destroyed']} destroyed), "
          f"{sum(v['context'] for v in index.values())} context buildings, {len(data['blocks'])} blocks, "
          f"{size:.1f} MB; split {total['split']}; totals {({arm: total[arm] for arm in ARMS})}; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--p3", required=True, type=Path, help="root of the p3_core_s0 outputs")
    p.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    p.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    p.add_argument("--instance-zip", type=Path,
                   default=Path("data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip"))
    q = sub.add_parser("project")
    q.add_argument("--target-zip", type=Path, default=Path("data/raw/zenodo_20072020/target/target.zip"),
                   help="BRIGHT pixel labels: the extents of the tiles without building labels")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": prepare, "project": project}[a.step](a)


if __name__ == "__main__":
    main()
