"""F1 veri pilotu: Türkiye karolarını coğrafi bloklara ayırır; aday havuzu, test ve tamponu kurar.

Girdi: etiket_sayimi.py çıktıları (turkiye_karolar.csv, turkiye_binalar.csv).
Çıktı:
  splits/split_manifest.csv     karo başına şehir, blok, bölme; tampondaki ve sıfır pikselli binaların kimlikleri
  splits/split_manifest.sha256  manifestin SHA-256 özeti
  docs/img/blok_haritasi.png    şehir başına blok haritası

Yalnız türetilmiş CSV'leri okur, indirilmiş veriye dokunmaz. Repo kökünden:
  python scripts/bolme.py --counts outputs/f1
"""
import argparse
import hashlib
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# Karo kümelerinin merkezleri (UTM 37N, m). Adlar OpenStreetMap ters kodlamasıyla doğrulandı (1 Kasım 2026).
CITIES = {
    "antakya": ("Antakya", 244194, 4010517),
    "osmaniye": ("Osmaniye", 256040, 4106543),
    "islahiye": ("İslahiye", 289334, 4100266),
    "kahramanmaras": ("Kahramanmaraş", 316704, 4161015),
    "gaziantep": ("Gaziantep", 354051, 4106128),
    "adiyaman": ("Adıyaman", 436094, 4179709),
    "malatya": ("Malatya", 439438, 4244506),
}
BLOCK_TILES = 3  # blok = 3 x 3 karo; kenarı şehre göre 0,94–1,08 km
MIN_TEST_BLOCK = 100  # daha az geçerli binası olan blok test adayı olmaz (şehir kenarındaki parçalar)
TEST_FRACTION = 0.25  # her şehirde test adayı blokların payı
BUFFER_M = 100  # test karolarına bu mesafedeki aday binalar tampona alınır
# ROADMAP Bölüm 6. Blok sayısı yalnız yıkılmış içeren bloklarla tutulur: yıkılmış recall'a ötekiler katkı vermez.
MIN_TEST_DESTROYED, MIN_TEST_BLOCKS, MIN_TEST_CITIES = 300, 15, 2
SHARE_RANGE = (0.20, 0.30)  # testin bina ve yıkılmış payı bu aralıkta kalmalı
SIDES = {"sol": (-1, 0), "sag": (1, 0), "ust": (0, -1), "alt": (0, 1)}
COLORS = {"aday": "#2a78d6", "test": "#eb6834", "tampon": "#0b0b0b", "cizgi": "#52514e", "soluk": "#898781",
          "zemin": "#fcfcfb"}


def assign_blocks(tiles):
    """Karoyu en yakın şehre, şehir ızgarasındaki yerine (gx, gy) ve BLOCK_TILES x BLOCK_TILES karoluk bloğa atar."""
    cx, cy = (tiles.x_min + tiles.x_max) / 2, (tiles.y_min + tiles.y_max) / 2
    centers = np.array([(e, n) for _, e, n in CITIES.values()])
    d = np.hypot(cx.to_numpy()[:, None] - centers[:, 0], cy.to_numpy()[:, None] - centers[:, 1])
    assert d.min(axis=1).max() < 10_000, "şehir merkezine 10 km'den uzak karo var"
    tiles["sehir"] = np.array(list(CITIES))[d.argmin(axis=1)]
    for city, g in tiles.groupby("sehir"):
        w = (g.x_max - g.x_min).iloc[0]
        gx, gy = (g.x_min - g.x_min.min()) / w, (g.y_max.max() - g.y_max) / w  # gy kuzeyden sayılır
        assert np.allclose(gx, gx.round(), atol=1e-3) and np.allclose(gy, gy.round(), atol=1e-3), city
        tiles.loc[g.index, "gx"], tiles.loc[g.index, "gy"] = gx.round(), gy.round()
    tiles[["gx", "gy"]] = tiles[["gx", "gy"]].astype(int)
    tiles["blok"] = [f"{s}_{x // BLOCK_TILES:02d}{y // BLOCK_TILES:02d}" for s, x, y in zip(tiles.sehir, tiles.gx, tiles.gy)]
    return tiles


def pick_test(blocks, seed):
    """Her şehirde test adayı blokları yıkılmış oranına göre sıralar, ardışık dörtlü gruplardan birer blok çeker."""
    rng = np.random.default_rng(seed)
    step = round(1 / TEST_FRACTION)
    test = []
    for city in sorted(CITIES):
        g = blocks[(blocks.sehir == city) & (blocks.n >= MIN_TEST_BLOCK)]
        g = g.iloc[rng.permutation(len(g))].sort_values("oran", ascending=False, kind="stable")
        for s in range(0, len(g), step):
            grp = g.iloc[s:s + step]
            if len(grp) == step or rng.random() < len(grp) / step:  # eksik son grup, boyuyla orantılı şansla
                test.append(grp.index[rng.integers(len(grp))])
    return test


def acceptable(blocks, test):
    t = blocks.loc[test]
    share_n, share_d = t.n.sum() / blocks.n.sum(), t.des.sum() / blocks.des.sum()
    return (t.des.sum() >= MIN_TEST_DESTROYED and (t.des > 0).sum() >= MIN_TEST_BLOCKS and t.sehir.nunique() >= MIN_TEST_CITIES
            and all(SHARE_RANGE[0] <= s <= SHARE_RANGE[1] for s in (share_n, share_d)))


def buffer_mask(tiles, blds):
    """Test karosuna BUFFER_M'den yakın ya da test karosuyla paylaştığı kenara değen aday binalar."""
    mask = np.zeros(len(blds), dtype=bool)
    for city in CITIES:
        rects = tiles.loc[(tiles.sehir == city) & tiles.test, ["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        idx = np.where((blds.sehir == city) & ~blds.test)[0]
        if len(rects) == 0 or len(idx) == 0:
            continue
        x, y = blds.x.to_numpy()[idx, None], blds.y.to_numpy()[idx, None]
        dx = np.maximum(0, np.maximum(rects[:, 0] - x, x - rects[:, 2]))
        dy = np.maximum(0, np.maximum(rects[:, 1] - y, y - rects[:, 3]))
        mask[idx] = np.hypot(dx, dy).min(axis=1) <= BUFFER_M
    test_cells = set(zip(tiles.sehir[tiles.test], tiles.gx[tiles.test], tiles.gy[tiles.test]))
    for side, (ox, oy) in SIDES.items():
        nb_test = np.array([(s, x + ox, y + oy) in test_cells for s, x, y in zip(blds.sehir, blds.gx, blds.gy)])
        mask |= ~blds.test.to_numpy() & blds[f"kenar_{side}"].to_numpy() & nb_test
    return mask


def draw_map(tiles, blds, path, seed):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6), facecolor=COLORS["zemin"])
    for ax, city in zip(axes.flat, sorted(CITIES)):
        g, b = tiles[tiles.sehir == city], blds[(blds.sehir == city) & blds.tampon]
        ox, oy, w = g.x_min.min(), g.y_max.max(), (g.x_max - g.x_min).iloc[0]
        for r in g.itertuples():
            ax.add_patch(Rectangle(((r.x_min - ox) / 1000, (r.y_min - oy) / 1000), w / 1000, w / 1000,
                                   facecolor=COLORS["test" if r.test else "aday"], edgecolor=COLORS["zemin"], lw=0.5))
        bs = BLOCK_TILES * w / 1000
        for bx, by in {(x // BLOCK_TILES, y // BLOCK_TILES) for x, y in zip(g.gx, g.gy)}:
            ax.add_patch(Rectangle((bx * bs, -(by + 1) * bs), bs, bs, fill=False, edgecolor=COLORS["cizgi"], lw=0.9))
        ax.scatter((b.x - ox) / 1000, (b.y - oy) / 1000, s=0.6, color=COLORS["tampon"], linewidths=0)
        t = g[g.test]
        ax.set_title(f"{CITIES[city][0]}: {t.blok.nunique()} test bloğu", fontsize=11, color="#0b0b0b", loc="left")
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_facecolor(COLORS["zemin"])
        ax.tick_params(colors=COLORS["soluk"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
        ax.set_xlabel("km", fontsize=8, color=COLORS["soluk"])
    city_axes = axes.flat[:len(CITIES)]
    sx = max(np.ptp(ax.get_xlim()) for ax in city_axes)
    sy = max(np.ptp(ax.get_ylim()) for ax in city_axes)
    for ax in city_axes:  # bütün paneller aynı ölçekte
        ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[0] + sx)
        ax.set_ylim(ax.get_ylim()[1] - sy, ax.get_ylim()[1])
    leg = axes.flat[-1]
    leg.axis("off")
    leg.legend(handles=[Patch(color=COLORS["test"], label="test karosu"), Patch(color=COLORS["aday"], label="aday havuzu karosu"),
                        Line2D([], [], color=COLORS["cizgi"], lw=0.9, label=f"blok sınırı ({BLOCK_TILES}×{BLOCK_TILES} karo)"),
                        Line2D([], [], ls="", marker="o", ms=3, color=COLORS["tampon"], label=f"tampon binası (test karosuna ≤{BUFFER_M} m)")],
               loc="upper left", frameon=False, fontsize=10)
    leg.text(0, 0.35, f"Karo kenarı 312–358 m. Kuzey yukarıda.\nBölme tohumu: {seed}", fontsize=9, color=COLORS["cizgi"],
             transform=leg.transAxes, va="top")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=COLORS["zemin"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True, help="etiket_sayimi.py çıktı klasörü")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--map", default="docs/img/blok_haritasi.png")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tiles = assign_blocks(pd.read_csv(Path(args.counts) / "turkiye_karolar.csv"))
    blds = pd.read_csv(Path(args.counts) / "turkiye_binalar.csv")
    blds = blds.merge(tiles[["karo", "sehir", "blok", "gx", "gy"]], on="karo")
    valid = blds[blds.raster_px > 0]
    blocks = valid.groupby("blok").agg(sehir=("sehir", "first"), n=("sinif", "size"), des=("sinif", lambda s: int((s == 3).sum())))
    blocks["oran"] = blocks.des / blocks.n

    seed = next((s for s in range(1000) if acceptable(blocks, pick_test(blocks, s))), None)
    if seed is None:
        sys.exit("Koşulları sağlayan bölme bulunamadı; parametreleri gözden geçir.")
    test_blocks = pick_test(blocks, seed)
    tiles["test"] = tiles.blok.isin(test_blocks)
    blds["test"] = blds.blok.isin(test_blocks)
    blds["tampon"] = buffer_mask(tiles, blds) & (blds.raster_px > 0)
    blds["bolme"] = np.select([blds.raster_px == 0, blds.test, blds.tampon], ["sifir_piksel", "test", "tampon"], "aday")

    ids = lambda kind: blds[blds.bolme == kind].groupby("karo").ann_id.agg(lambda s: ";".join(map(str, sorted(s))))
    manifest = tiles[["karo", "sehir", "blok"]].assign(bolme=np.where(tiles.test, "test", "aday"))
    manifest["tampon_ann_id"] = manifest.karo.map(ids("tampon")).fillna("")
    manifest["sifir_piksel_ann_id"] = manifest.karo.map(ids("sifir_piksel")).fillna("")
    out = Path(args.splits)
    out.mkdir(parents=True, exist_ok=True)
    manifest.sort_values("karo").to_csv(out / "split_manifest.csv", index=False, lineterminator="\n")
    digest = hashlib.sha256((out / "split_manifest.csv").read_bytes()).hexdigest()
    (out / "split_manifest.sha256").write_text(f"{digest}  split_manifest.csv\n", encoding="utf-8", newline="\n")
    draw_map(tiles, blds, Path(args.map), seed)

    # --- Özet ---
    cls = {1: "hasarsiz", 2: "hasarli", 3: "yikilmis"}
    print(f"Tohum: {seed} | blok: {BLOCK_TILES}x{BLOCK_TILES} karo | test payı: {TEST_FRACTION} | tampon: {BUFFER_M} m")
    tab = pd.crosstab([blds.sehir, blds.bolme], blds.sinif).rename(columns=cls)
    tab["toplam"] = tab.sum(axis=1)
    print(f"Bloklar: {len(blocks)}; test adayı (>= {MIN_TEST_BLOCK} bina): {(blocks.n >= MIN_TEST_BLOCK).sum()}; test: {len(test_blocks)}")
    per_city = tiles.groupby("sehir").agg(piksel_m=("piksel_m", "first"), karo=("karo", "size"), blok=("blok", "nunique"),
                                          test_karo=("test", "sum"), test_blok=("blok", lambda s: s[tiles.loc[s.index, "test"]].nunique()))
    per_city = per_city.join(pd.crosstab(blds.sehir, blds.sinif).rename(columns=cls))
    print("\n== Şehir başına karo, blok ve bina (bölmeden önce) ==")
    print(per_city.round(4).to_string())
    print("\n== Şehir x bölme, sınıf bazında bina ==")
    print(tab.to_string())
    tot = pd.crosstab(blds.bolme, blds.sinif, margins=True, margins_name="toplam").rename(columns=cls)
    print("\n== Toplam ==")
    print(tot.to_string())
    n_p = int((blds.bolme == "aday").sum())
    t = blds[blds.bolme == "test"]
    print(f"\nN_P (aday havuzu) = {n_p}; %1 = {round(0.01 * n_p)}, %5 = {round(0.05 * n_p)} bina")
    print("\n== Yeterlilik ==")
    sizes = blds[blds.test & (blds.raster_px > 0)].groupby("blok").agg(n=("sinif", "size"), des=("sinif", lambda s: int((s == 3).sum())))
    checks = [("testte yıkılmış", int((t.sinif == 3).sum()), MIN_TEST_DESTROYED),
              ("yıkılmış içeren test bloğu", int((sizes.des > 0).sum()), MIN_TEST_BLOCKS),
              ("testte şehir", t.sehir.nunique(), MIN_TEST_CITIES)]
    for name, got, need in checks:
        print(f"  {name}: {got} (hedef >= {need}) {'TAMAM' if got >= need else 'SAĞLANMADI'}")
    print(f"  test bloklarında bina: en az {sizes.n.min()}, medyan {int(sizes.n.median())}, en çok {sizes.n.max()}; "
          f"yıkılmışı olmayan test bloğu: {(sizes.des == 0).sum()}")
    print(f"\nYazıldı: {out / 'split_manifest.csv'} (sha256 {digest}), {args.map}")


if __name__ == "__main__":
    main()
