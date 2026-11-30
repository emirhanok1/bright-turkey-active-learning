"""First static maps of the test area (ROADMAP, December target 4; P5 prototype): one figure per settlement.

Panels: true label, the untrained model, the upper bound (seed 0) and the three arms at 5 % (seed 0), which are the
map models fixed before the main experiment (EXPERIMENT_PROTOCOL section 7). Footprints are drawn as centroids.

Two steps, because the first reads Kaggle outputs (run with -I) and matplotlib does not load under -I:
  python -I scripts/make_static_maps.py prepare --upper-bound <root> --p3 <root>   # checked predictions -> map_data.csv
  python    scripts/make_static_maps.py plot                                         # map_data.csv -> one PNG per city
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

OUT = Path("outputs/maps/static")
PANELS = [("truth", "Gerçek etiket"), ("zero_shot", "Sıfır örnekli model"),
          ("upper_bound", "Üst sınır: bütün havuz (tohum 0)"), ("random", "Rastgele, %5 etiket (tohum 0)"),
          ("entropy", "Entropi, %5 etiket (tohum 0)"), ("kcenter", "k-center, %5 etiket (tohum 0)")]
DISCLAIMER = ("Bu harita araştırma amaçlı geliştirilmiş bir prototiptir. Gösterilen tahminler resmî bina hasar tespit "
              "sonuçları değildir.")
CREDIT = "Etiketler: BRIGHT (Chen vd., 2025), CC BY-NC 4.0. Yalnız test bölgesindeki binalar; noktalar bina merkezleri."
CITY = {"adiyaman": "Adıyaman", "antakya": "Antakya", "gaziantep": "Gaziantep", "islahiye": "İslahiye",
        "kahramanmaras": "Kahramanmaraş", "malatya": "Malatya", "osmaniye": "Osmaniye"}


def prepare(a) -> None:
    from bright_al.predictions import KEY, last_round, read_checked, vote_aggregator, zero_shot
    from bright_al.splits import SplitManifest

    agg = vote_aggregator(sorted((a.upper_bound / "configs").glob("*.yaml")) + sorted((a.p3 / "configs").glob("*.yaml")))
    zs = zero_shot(a.upper_bound, agg)
    table = zs[KEY + ["label"]].rename(columns={"label": "truth"}).assign(zero_shot=zs.pred.to_numpy())
    cols = {"upper_bound": last_round(a.upper_bound / "runs" / "p1_upper_bound_s0" / "full", agg)}
    run = a.p3 / "runs" / "p3_core_s0"
    for arm in ("random", "entropy", "kcenter"):
        cols[arm] = read_checked(run / arm / "test_buildings_r4.csv", run / arm / "result_r4.json", agg)
    for name, df in cols.items():
        table = table.merge(df[KEY + ["pred"]].rename(columns={"pred": name}), on=KEY, how="left")
    blds = pd.read_csv(a.buildings)[KEY + ["x", "y", "area_m2"]]
    table = table.merge(blds, on=KEY, how="left")
    manifest = SplitManifest.load(a.manifest)
    table["city"] = [manifest[t].city for t in table.tile]
    if table.isna().any().any():
        raise RuntimeError("some test buildings lack a prediction or a position")
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "map_data.csv", index=False)
    print(f"wrote {OUT / 'map_data.csv'}: {len(table)} buildings, {int((table.truth == 3).sum())} destroyed")


def plot(_a) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # severity ramp separated by lightness (readable in greyscale and with colour-vision deficiency), plus marker size
    style = {1: ("#d9d9d9", 4, 0.6), 2: ("#f2a541", 14, 0.95), 3: ("#7a0019", 22, 1.0)}
    labels = {1: "hasarsız", 2: "hasarlı", 3: "yıkılmış"}
    df = pd.read_csv(OUT / "map_data.csv")
    for city, d in df.groupby("city"):
        aspect = min(max((d.x.max() - d.x.min()) / max(d.y.max() - d.y.min(), 1.0), 0.45), 2.5)   # width / height
        fig, axes = plt.subplots(2, 3, figsize=(max(3 * 4.6 * aspect + 0.5, 13.0), 2 * 4.6 + 1.6),
                                 constrained_layout=True)        # narrow cities still get readable panel titles
        for ax, (col, title) in zip(axes.flat, PANELS):
            for cls in (1, 2, 3):                                  # destroyed drawn last, on top
                s = d[d[col] == cls]
                colour, size, alpha = style[cls]
                ax.scatter(s.x, s.y, s=size, c=colour, alpha=alpha, linewidths=0, marker="s" if cls == 3 else "o")
            n_true = int((d.truth == 3).sum())
            n_pred, n_hit = int((d[col] == 3).sum()), int(((d[col] == 3) & (d.truth == 3)).sum())
            sub = (f"yıkılmış: {n_true}" if col == "truth" else f"yıkılmış denen {n_pred}, doğru {n_hit} / {n_true}")
            ax.set_title(f"{title}\n{sub}", fontsize=10)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for side in ax.spines.values():
                side.set_color("#bbbbbb")
        span_km = (d.x.max() - d.x.min()) / 1000
        handles = [Line2D([], [], marker="s" if c == 3 else "o", ls="", color=style[c][0], markersize=8, label=labels[c])
                   for c in (1, 2, 3)]
        fig.legend(handles=handles, loc="outside upper right", ncol=3, frameon=False, fontsize=11)
        fig.suptitle(f"{CITY.get(city, city)}: test bölgesi ({len(d)} bina, doğu–batı yaklaşık {span_km:.1f} km)",
                     fontsize=14, x=0.02, ha="left")
        fig.text(0.01, -0.01, DISCLAIMER + "\n" + CREDIT, fontsize=9, color="#555555", ha="left", va="top")
        fig.savefig(OUT / f"{city}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print("wrote", OUT / f"{city}.png")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--upper-bound", required=True, type=Path)
    p.add_argument("--p3", required=True, type=Path)
    p.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    p.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    sub.add_parser("plot")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    {"prepare": prepare, "plot": plot}[a.step](a)


if __name__ == "__main__":
    main()
