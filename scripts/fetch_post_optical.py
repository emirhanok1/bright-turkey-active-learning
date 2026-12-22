"""Post-event optical crops from Maxar Open Data (EXPERIMENT_PROTOCOL section 7, change 3).

Catalog: the 'Kahramanmaras-turkey-earthquake-23' collection (CC BY-NC 4.0), items acquired after the first
shock (2023-02-06 01:17 UTC), cached in maxar_post_items.json. For each window of post_windows.csv the
candidates are items whose bounding box holds the window: those taken up to 14 Feb 2023 first, each group
ordered by off-nadir angle, then date; the first whose visual image, resampled onto the window's own grid, has
at least 95 % valid (non-zero) pixels is kept. (The protocol first said earliest-first; that picked views over
30 degrees off nadir for 162 of 168 windows and was changed before any answer used them.) Only the needed blocks of the cloud-optimised GeoTIFFs are read. Writes post_optical/<name>.npy (H, W, 3)
and post_optical.json (source, date, off-nadir angle, valid share; or why none was found).

Needs rasterio, kept out of the main Python (C:\\Users\\Monster\\tools\\geo-env). Run from the repo root:
  C:/Users/Monster/tools/geo-env/Scripts/python.exe -I scripts/fetch_post_optical.py
"""
import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

BASE = "https://maxar-opendata.s3.amazonaws.com/events/Kahramanmaras-turkey-earthquake-23/"
EVENT_UTC = "2023-02-06 01:17:00"
LAST_EARLY_DAY = "2023-02-14"  # later images may show demolition and debris clearance
MIN_VALID = 0.95
GDAL_ENV = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
            "GDAL_HTTP_MULTIRANGE": "YES", "GDAL_HTTP_MAX_RETRY": "4", "GDAL_HTTP_RETRY_DELAY": "2"}


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=120) as r:
        return json.load(r)


def catalog(cache: Path) -> list[dict]:
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    col = get_json(BASE + "collection.json")
    acq_urls = [urllib.parse.urljoin(BASE + "collection.json", l["href"]) for l in col["links"] if l["rel"] == "child"]

    def item_urls(url):
        d = get_json(url)
        return [urllib.parse.urljoin(url, l["href"]) for l in d["links"] if l["rel"] == "item"]

    def item(url):
        d = get_json(url)
        p = d["properties"]
        when = p["datetime"].replace("T", " ")
        return {"id": d["id"], "datetime": when, "off_nadir": p.get("view:off_nadir"), "gsd": p.get("gsd"),
                "bbox": d["bbox"], "visual": urllib.parse.urljoin(url, d["assets"]["visual"]["href"])}

    with ThreadPoolExecutor(16) as ex:
        urls = [u for us in ex.map(item_urls, acq_urls) for u in us]
        items = [i for i in ex.map(item, urls) if i["datetime"] > EVENT_UTC]
    cache.write_text(json.dumps(items), encoding="utf-8")
    return items


def read_window(url: str, w: dict) -> np.ndarray:
    side = int(w["side"])
    transform = from_origin(float(w["left"]), float(w["top"]), float(w["px"]), float(w["py"]))
    with rasterio.Env(**GDAL_ENV), rasterio.open(url) as src, \
            WarpedVRT(src, crs=f"EPSG:{w['epsg']}", transform=transform, width=side, height=side,
                      resampling=Resampling.bilinear) as vrt:
        return np.moveaxis(vrt.read(indexes=[1, 2, 3]), 0, -1)


def best(w: dict, items: list[dict], out: Path) -> tuple[str, dict]:
    side, px, py = int(w["side"]), float(w["px"]), float(w["py"])
    left, top = float(w["left"]), float(w["top"])
    lon0, lat0, lon1, lat1 = transform_bounds(f"EPSG:{w['epsg']}", "EPSG:4326",
                                              left, top - side * py, left + side * px, top)
    cands = sorted((i for i in items if i["bbox"][0] <= lon0 and i["bbox"][1] <= lat0
                    and i["bbox"][2] >= lon1 and i["bbox"][3] >= lat1),
                   key=lambda i: (i["datetime"][:10] > LAST_EARLY_DAY,
                                  i["off_nadir"] if i["off_nadir"] is not None else 99, i["datetime"]))
    tried = []
    for i in cands:
        img = read_window(i["visual"], w)
        valid = float((img.max(axis=2) > 0).mean())
        tried.append(round(valid, 3))
        if valid >= MIN_VALID:
            np.save(out / f"{w['name']}.npy", img)
            return w["name"], {"source": i["id"], "datetime": i["datetime"], "off_nadir": i["off_nadir"],
                               "gsd": i["gsd"], "valid": round(valid, 3), "candidates": len(cands)}
    return w["name"], {"source": None, "candidates": len(cands), "valid_tried": tried}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=Path("outputs/error_analysis"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    items = catalog(a.dir / "maxar_post_items.json")
    with open(a.dir / "post_windows.csv", encoding="utf-8") as f:
        windows = list(csv.DictReader(f))
    out = a.dir / "post_optical"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.npy"):
        old.unlink()
    with ThreadPoolExecutor(6) as ex:
        meta = dict(ex.map(lambda w: best(w, items, out), windows))
    (a.dir / "post_optical.json").write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
    found = [m for m in meta.values() if m["source"]]
    print(f"{len(items)} post-event items; {len(found)} of {len(windows)} windows found")
    if found:
        dates = sorted(m["datetime"][:10] for m in found)
        print("dates", dates[0], "to", dates[-1], "| off-nadir max", max(m["off_nadir"] or 0 for m in found))
    for name, m in sorted(meta.items()):
        if not m["source"]:
            print("missing", name, m)


if __name__ == "__main__":
    main()
