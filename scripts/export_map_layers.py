"""Layers of the web damage map (ROADMAP P5; map models fixed in EXPERIMENT_PROTOCOL section 7).

Every test building with its footprint, true label and, for each arm at 5 % (seed 0), the predicted class and
the mean destroyed probability over the footprint (the uncertainty shown on the map). Two steps, because the
second needs rasterio, which lives in its own environment:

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
    from bright_al.splits import SplitManifest
    from bright_al.web_map import to_map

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
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "buildings_utm.json").write_text(json.dumps({"epsg": epsg, "cities": cities}), encoding="utf-8")
    counts = {c: len(v) for c, v in cities.items()}
    print(f"{len(table)} buildings, {int((table.truth == 3).sum())} destroyed, EPSG {sorted(set(epsg.values()))}, "
          f"centroid check {worst * 1000:.1f} mm; {counts}; wrote {OUT / 'buildings_utm.json'}")


def project(_a) -> None:
    from rasterio.warp import transform

    data = json.loads((OUT / "buildings_utm.json").read_text(encoding="utf-8"))
    out = OUT / "site" / "data"
    out.mkdir(parents=True, exist_ok=True)
    index = {}
    for city, feats in data["cities"].items():
        by_epsg = {}
        for k, f in enumerate(feats):
            by_epsg.setdefault(data["epsg"][f["tile"]], []).append(k)
        rings = [None] * len(feats)
        for code, ks in by_epsg.items():
            xs = [x for k in ks for x, _ in feats[k]["ring"]]
            ys = [y for k in ks for _, y in feats[k]["ring"]]
            lon, lat = transform(f"EPSG:{code}", "EPSG:4326", xs, ys)
            i = 0
            for k in ks:
                n = len(feats[k]["ring"])
                rings[k] = [[round(x, 6), round(y, 6)] for x, y in zip(lon[i:i + n], lat[i:i + n])]
                i += n
        geo = {"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": f["props"], "geometry": {"type": "Polygon", "coordinates": [r]}}
            for f, r in zip(feats, rings)]}
        (out / f"{city}.geojson").write_text(json.dumps(geo, separators=(",", ":")), encoding="utf-8")
        lons = [p[0] for r in rings for p in r]
        lats = [p[1] for r in rings for p in r]
        index[city] = {"bounds": [min(lons), min(lats), max(lons), max(lats)], "buildings": len(feats),
                       "counts": {layer: {str(c): sum(f["props"][layer] == c for f in feats) for c in (1, 2, 3)}
                                  for layer in LAYERS},
                       "hits": {arm: sum(f["props"][arm] == 3 and f["props"]["truth"] == 3 for f in feats)
                                for arm in ARMS}}
    (out / "index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(f"{len(index)} cities, {sum(v['buildings'] for v in index.values())} buildings, {size:.1f} MB; wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--p3", required=True, type=Path, help="root of the p3_core_s0 outputs")
    p.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    p.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    p.add_argument("--instance-zip", type=Path,
                   default=Path("data/raw/zenodo_20072020/instance_labels/cvprw26_trainval_instance_labels.zip"))
    sub.add_parser("project")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": prepare, "project": project}[a.step](a)


if __name__ == "__main__":
    main()
