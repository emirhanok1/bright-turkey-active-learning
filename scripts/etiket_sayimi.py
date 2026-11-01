"""F1 veri pilotu: BRIGHT etiketlerinin sayımı ve bina biriminin kontrolü.

Girdi:
  --instance-zip  cvprw26_trainval_instance_labels.zip (Zenodo 20072020, sürüm 2.4)
  --target-zip    target.zip, piksel etiketleri (isteğe bağlı; sınıf kodu ve uyum kontrolü için)
Çıktı (--out klasörüne):
  olaylar.csv          olay başına karo sayısı ve sınıf bazında bina sayısı
  turkiye_karolar.csv  Türkiye karoları: UTM 37N sınırları, komşu kenarlar, sınıf sayıları
  turkiye_binalar.csv  Türkiye binaları: sınıf, alan, merkez, kenar ve çakışma bilgisi

Repo kökünden:
  python -I scripts/etiket_sayimi.py --instance-zip <zip> [--target-zip <zip>] --out outputs/f1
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

TARGET_EVENT = "turkey-earthquake"
CLASSES = {1: "hasarsiz", 2: "hasarli", 3: "yikilmis"}  # category_id; BRIGHT cvprw26/src/dataset/classes.py
CLAIM = {"karo": 1001, "bina": 119714, 1: 114777, 2: 3080, 3: 1857}  # ROADMAP'teki iddia
EDGE_TOL = 1.0  # piksel; poligon kenara bu kadar yakınsa karo kenarına değiyor sayılır


def rasterize(poly, w, h):
    """Merkezi poligonun içinde kalan pikseller (rasterio'nun all_touched=False kuralı); (y0, x0, maske) döner.

    Sınır pikselini de boyayan yöntemler, ortak duvarlı iki binaya aynı pikseli verir; bu kural vermez.
    """
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x0, y0 = max(int(np.floor(p[:, 0].min())), 0), max(int(np.floor(p[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(p[:, 0].max())), w), min(int(np.ceil(p[:, 1].max())), h)
    if x1 <= x0 or y1 <= y0:
        return y0, x0, np.zeros((0, 0), dtype=bool)
    # Çift-tek kuralı: piksel merkezinin solunda kalan kenar kesişimi sayısı tekse piksel içeride.
    xa, ya = p[:, 0], p[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    yc, xc = np.arange(y0, y1) + 0.5, np.arange(x0, x1) + 0.5  # COCO'da piksel merkezi +0.5
    crosses = (ya <= yc[:, None]) != (yb <= yc[:, None])  # (satır, kenar)
    with np.errstate(divide="ignore", invalid="ignore"):
        xi = xa + (yc[:, None] - ya) * (xb - xa) / (yb - ya)
    left = crosses[:, :, None] & (xi[:, :, None] < xc)  # (satır, kenar, sütun)
    return y0, x0, left.sum(axis=1) % 2 == 1


def area_centroid(poly):
    """Shoelace alanı (piksel²) ve ağırlık merkezi (piksel)."""
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cross = x * yn - xn * y
    a = cross.sum() / 2
    if abs(a) < 1e-9:
        return 0.0, x.mean(), y.mean()
    return abs(a), ((x + xn) * cross).sum() / (6 * a), ((y + yn) * cross).sum() / (6 * a)


def neighbor_sides(tiles):
    """Her karonun sol/sağ/üst/alt kenarında komşu karo var mı (aynı ızgarada, 1 cm toleransla)."""
    b = tiles[["x_min", "y_min", "x_max", "y_max"]].to_numpy()
    out = np.zeros((len(b), 4), dtype=bool)
    for i, (x0, y0, x1, y1) in enumerate(b):
        vy = (np.minimum(b[:, 3], y1) - np.maximum(b[:, 1], y0)) > 0.01
        vx = (np.minimum(b[:, 2], x1) - np.maximum(b[:, 0], x0)) > 0.01
        out[i] = [(vy & (abs(b[:, 2] - x0) < 0.01)).any(), (vy & (abs(b[:, 0] - x1) < 0.01)).any(),
                  (vx & (abs(b[:, 1] - y1) < 0.01)).any(), (vx & (abs(b[:, 3] - y0) < 0.01)).any()]
    return out


def read_target(tz, sample_id):
    """Karonun piksel etiketi ve GeoTIFF bağlama etiketleri (tiepoint, piksel boyu)."""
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
        event_rows.append({"olay": event, **{c: cats.count(k) for k, c in CLASSES.items()},
                           "diger_kategori": sum(c not in CLASSES for c in cats)})
        if event != TARGET_EVENT:
            continue

        g, w, h = img["geo_reference"], img["width"], img["height"]
        px, py, x_min, y_max = g["pixel_size_lon"], g["pixel_size_lat"], g["origin_lon"], g["origin_lat"]
        tile_rows.append({"karo": sid, "epsg": g["epsg"], "piksel_m": px, "x_min": x_min, "y_min": y_max - h * py,
                          "x_max": x_min + w * px, "y_max": y_max,
                          **{c: cats.count(k) for k, c in CLASSES.items()}, "toplam": len(cats)})

        tgt = None
        if tz is not None:
            tgt, tie, scale = read_target(tz, sid)
            for v, n in zip(*np.unique(tgt, return_counts=True)):
                target_values[int(v)] = target_values.get(int(v), 0) + int(n)
            if not (np.allclose(tie[3:5], (x_min, y_max), atol=0.01) and np.allclose(scale[:2], (px, py), rtol=1e-6)):
                georef_mismatch += 1

        count = np.zeros((4, h, w), dtype=np.uint16)  # sınıf başına, pikseli kapsayan bina sayısı
        crops = []
        for a in d["annotations"]:
            poly = a["segmentation"][0]
            area, cu, cv = area_centroid(poly)
            p = np.asarray(poly).reshape(-1, 2)
            y0, x0, m = rasterize(poly, w, h)
            count[a["category_id"], y0:y0 + m.shape[0], x0:x0 + m.shape[1]] += m
            crops.append((y0, x0, m))
            bld_rows.append({"karo": sid, "ann_id": a["id"], "sinif": a["category_id"], "alan_px": round(area, 2),
                             "alan_m2": round(area * px * py, 2), "raster_px": int(m.sum()),
                             "x": round(x_min + cu * px, 3), "y": round(y_max - cv * py, 3),
                             "kenar_sol": p[:, 0].min() <= EDGE_TOL, "kenar_sag": p[:, 0].max() >= w - EDGE_TOL,
                             "kenar_ust": p[:, 1].min() <= EDGE_TOL, "kenar_alt": p[:, 1].max() >= h - EDGE_TOL})
        total = count.sum(axis=0)
        start = len(bld_rows) - len(crops)
        for i, (y0, x0, m) in enumerate(crops):
            r = bld_rows[start + i]
            sub = count[:, y0:y0 + m.shape[0], x0:x0 + m.shape[1]][:, m]  # (sınıf, binanın pikselleri)
            r["cakisan_px"] = int((sub.sum(axis=0) > 1).sum())
            r["farkli_sinifla_cakisan_px"] = int((np.delete(sub, r["sinif"], axis=0).sum(axis=0) > 0).sum())
            if tgt is not None:
                vals = tgt[y0:y0 + m.shape[0], x0:x0 + m.shape[1]][m]
                r["piksel_cogunluk"] = int(np.bincount(vals).argmax()) if vals.size else -1
        tile_rows[-1]["cakisan_piksel"] = int((total > 1).sum())
        if tgt is not None:
            tile_rows[-1]["etiketsiz_bina_pikseli"] = int(((tgt > 0) & (total == 0)).sum())
            tile_rows[-1]["bina_disi_hedef_pikseli"] = int(((tgt == 0) & (total > 0)).sum())

    events = pd.DataFrame(event_rows)
    events = events.groupby("olay").agg(karo=("olay", "size"), **{c: (c, "sum") for c in CLASSES.values()},
                                        diger_kategori=("diger_kategori", "sum")).reset_index()
    events["toplam"] = events[list(CLASSES.values())].sum(axis=1)
    events["tur"] = events["olay"].str.split("-").str[-1]
    tiles = pd.DataFrame(tile_rows)
    sides = neighbor_sides(tiles)
    for j, s in enumerate(["sol", "sag", "ust", "alt"]):
        tiles[f"komsu_{s}"] = sides[:, j]
    blds = pd.DataFrame(bld_rows)
    nb = tiles.set_index("karo").loc[blds["karo"]].reset_index(drop=True)
    blds["bolunmus_aday"] = np.any([blds[f"kenar_{s}"].to_numpy() & nb[f"komsu_{s}"].to_numpy()
                                    for s in ["sol", "sag", "ust", "alt"]], axis=0)

    events.to_csv(out / "olaylar.csv", index=False)
    tiles.to_csv(out / "turkiye_karolar.csv", index=False)
    blds.to_csv(out / "turkiye_binalar.csv", index=False)

    # --- Özet ---
    print("== Olaylar (instance etiketleri) ==")
    print(events[["olay", "tur", "karo", *CLASSES.values(), "toplam", "diger_kategori"]].to_string(index=False))
    t = events.set_index("olay").loc[TARGET_EVENT]
    print("\n== Türkiye: iddia ile karşılaştırma ==")
    for key, got in [("karo", t["karo"]), ("bina", t["toplam"])] + [(k, t[c]) for k, c in CLASSES.items()]:
        label = CLASSES.get(key, key)
        print(f"  {label:10s} sayılan={int(got):7d}  iddia={CLAIM[key]:7d}  {'TAMAM' if got == CLAIM[key] else 'FARKLI'}")
    print(f"  EPSG: {sorted(tiles['epsg'].unique())} | piksel boyu (m): {sorted(tiles['piksel_m'].round(4).unique())}")

    n = len(blds)
    print("\n== Bina birimi ==")
    edge = blds[[f"kenar_{s}" for s in ["sol", "sag", "ust", "alt"]]].any(axis=1)
    print(f"  karo kenarına değen: {edge.sum()} (%{100 * edge.mean():.1f}); komşu karo olan kenarda (bölünmüş aday): "
          f"{blds['bolunmus_aday'].sum()} (%{100 * blds['bolunmus_aday'].mean():.1f})")
    print("    sınıf bazında bölünmüş aday: " + ", ".join(
        f"{c}={int(blds.loc[blds['sinif'] == k, 'bolunmus_aday'].sum())}" for k, c in CLASSES.items()))
    ov = blds["cakisan_px"] > 0
    share = blds["cakisan_px"] / blds["raster_px"].clip(lower=1)
    print(f"  başka bir binayla çakışan: {ov.sum()} (%{100 * ov.mean():.2f}); çakışan piksel toplamı: "
          f"{int(tiles['cakisan_piksel'].sum())}")
    print(f"    ayak izinin en çok %2'si çakışan (duvar şeridi): {(ov & (share <= 0.02)).sum()}; "
          f"%90'dan fazlası başka bir binanın içinde (iç içe): {(share > 0.9).sum()}")
    print(f"    farklı sınıftan bir binayla çakışan: {(blds['farkli_sinifla_cakisan_px'] > 0).sum()}; "
          f"farklı sınıfla çakışan piksel (bina başına toplam): {int(blds['farkli_sinifla_cakisan_px'].sum())}")
    zero = blds["raster_px"] == 0
    print(f"  raster alanı 0 piksel olan: {zero.sum()}; sınıf: "
          + ", ".join(f"{c}={int((zero & (blds['sinif'] == k)).sum())}" for k, c in CLASSES.items())
          + f"; bunların bölünmüş aday olanı: {int((zero & blds['bolunmus_aday']).sum())}")
    q = blds["alan_m2"].quantile([0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1]).round(1)
    print("  alan (m²) yüzdelikleri: " + ", ".join(f"p{int(k * 100)}={v}" for k, v in q.items()))
    for thr in (5, 10, 20):
        s = blds["alan_m2"] < thr
        print(f"  < {thr} m²: {s.sum()} (%{100 * s.mean():.2f}); sınıf: "
              + ", ".join(f"{c}={int((s & (blds['sinif'] == k)).sum())}" for k, c in CLASSES.items()))
    print("  sınıf bazında medyan alan (m²): " + ", ".join(
        f"{c}={blds.loc[blds['sinif'] == k, 'alan_m2'].median():.1f}" for k, c in CLASSES.items()))

    if tz is not None:
        print("\n== Piksel etiketleri (target, Türkiye karoları) ==")
        print("  değerler ve piksel sayıları: " + ", ".join(f"{v}: {n}" for v, n in sorted(target_values.items())))
        print(f"  GeoTIFF bağlaması JSON ile uyuşmayan karo: {georef_mismatch}")
        cm = pd.crosstab(blds["sinif"], blds["piksel_cogunluk"])
        print("  instance sınıfı (satır) x ayak izindeki piksel çoğunluğu (sütun):")
        print("    " + cm.to_string().replace("\n", "\n    "))
        has_px = blds["raster_px"] > 0
        agree = (blds.loc[has_px, "sinif"] == blds.loc[has_px, "piksel_cogunluk"]).mean()
        print(f"  uyum (en az 1 pikselli binalarda): %{100 * agree:.2f}")
        print(f"  target>0 ama hiçbir ayak izinde değil: {int(tiles['etiketsiz_bina_pikseli'].sum())} piksel; "
              f"ayak izinde ama target=0: {int(tiles['bina_disi_hedef_pikseli'].sum())} piksel")
    print(f"\nYazıldı: {out / 'olaylar.csv'}, {out / 'turkiye_karolar.csv'}, {out / 'turkiye_binalar.csv'}")


if __name__ == "__main__":
    main()
