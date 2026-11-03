"""F1 data pilot: group Türkiye tiles into geographic blocks and build the pool, test and buffer.

Input: outputs of count_labels.py (turkey_tiles.csv, turkey_buildings.csv).
Outputs:
  splits/split_manifest.csv     per tile: city, block, split, ids of buffer and zero-pixel buildings
  splits/split_manifest.sha256  SHA-256 of the manifest
  docs/img/block_map.png        block map per city

Reads derived CSVs only (no downloaded data). From the repo root:
  python scripts/make_split.py --counts outputs/f1
"""
import argparse
import hashlib
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

# Tile cluster centres (UTM 37N, m). Names verified by OpenStreetMap reverse geocoding (1 Nov 2026).
CITIES = {
    "antakya": ("Antakya", 244194, 4010517),
    "osmaniye": ("Osmaniye", 256040, 4106543),
    "islahiye": ("İslahiye", 289334, 4100266),
    "kahramanmaras": ("Kahramanmaraş", 316704, 4161015),
    "gaziantep": ("Gaziantep", 354051, 4106128),
    "adiyaman": ("Adıyaman", 436094, 4179709),
    "malatya": ("Malatya", 439438, 4244506),
}
BLOCK_TILES = 3  # block = 3 x 3 tiles; side 0.94-1.08 km depending on the city
MIN_TEST_BLOCK = 100  # blocks with fewer valid buildings are never test (edge fragments)
TEST_FRACTION = 0.25  # share of candidate blocks per city that goes to test
BUFFER_M = 100  # pool buildings this close to a test tile are buffered out
# ROADMAP section 6. Blocks count only if they hold destroyed buildings: others add nothing to destroyed recall.
MIN_TEST_DESTROYED, MIN_TEST_BLOCKS, MIN_TEST_CITIES = 300, 15, 2
SHARE_RANGE = (0.20, 0.30)  # test share of buildings and of destroyed buildings must stay in this range
TURKEY_TILE_NOTE = "Tile side 312–358 m"
SIDES = {"left": (-1, 0), "right": (1, 0), "top": (0, -1), "bottom": (0, 1)}
COLORS = {"pool": "#2a78d6", "test": "#eb6834", "buffer": "#0b0b0b", "line": "#52514e", "muted": "#898781",
          "surface": "#fcfcfb"}


@dataclass(frozen=True)
class SplitRules:
    """Acceptance rules of a split; the defaults are the Türkiye rules of ROADMAP section 6."""
    min_test_destroyed: int = MIN_TEST_DESTROYED
    min_test_blocks: int = MIN_TEST_BLOCKS       # test blocks that hold destroyed buildings
    min_test_cities: int = MIN_TEST_CITIES
    share_range: tuple[float, float] = SHARE_RANGE


def assign_blocks(tiles: pd.DataFrame, cities: dict = CITIES, block_tiles: int = BLOCK_TILES) -> pd.DataFrame:
    """Assign each tile to its nearest city, its cell (gx, gy) in the city grid and its block."""
    cx, cy = (tiles.x_min + tiles.x_max) / 2, (tiles.y_min + tiles.y_max) / 2
    centers = np.array([(e, n) for _, e, n in cities.values()])
    d = np.hypot(cx.to_numpy()[:, None] - centers[:, 0], cy.to_numpy()[:, None] - centers[:, 1])
    assert d.min(axis=1).max() < 10_000, "a tile lies more than 10 km from every city centre"
    tiles["city"] = np.array(list(cities))[d.argmin(axis=1)]
    for city, g in tiles.groupby("city"):
        w = (g.x_max - g.x_min).iloc[0]
        gx, gy = (g.x_min - g.x_min.min()) / w, (g.y_max.max() - g.y_max) / w  # gy counts from the north
        assert np.allclose(gx, gx.round(), atol=1e-3) and np.allclose(gy, gy.round(), atol=1e-3), city
        tiles.loc[g.index, "gx"], tiles.loc[g.index, "gy"] = gx.round(), gy.round()
    tiles[["gx", "gy"]] = tiles[["gx", "gy"]].astype(int)
    tiles["block"] = [f"{s}_{x // block_tiles:02d}{y // block_tiles:02d}" for s, x, y in zip(tiles.city, tiles.gx, tiles.gy)]
    return tiles


def pick_test(blocks: pd.DataFrame, seed: int, cities: dict = CITIES) -> list[str]:
    """Per city, sort candidate blocks by destroyed ratio and draw one block from each consecutive group of four."""
    rng = np.random.default_rng(seed)
    step = round(1 / TEST_FRACTION)
    test = []
    for city in sorted(cities):
        g = blocks[(blocks.city == city) & (blocks.n >= MIN_TEST_BLOCK)]
        g = g.iloc[rng.permutation(len(g))].sort_values("ratio", ascending=False, kind="stable")
        for s in range(0, len(g), step):
            grp = g.iloc[s:s + step]
            if len(grp) == step or rng.random() < len(grp) / step:  # short last group: chance proportional to size
                test.append(grp.index[rng.integers(len(grp))])
    return test


def acceptable(blocks: pd.DataFrame, test: list[str], rules: SplitRules = SplitRules()) -> bool:
    t = blocks.loc[test]
    share_n, share_d = t.n.sum() / blocks.n.sum(), t.des.sum() / blocks.des.sum()
    lo, hi = rules.share_range
    return (t.des.sum() >= rules.min_test_destroyed and (t.des > 0).sum() >= rules.min_test_blocks
            and t.city.nunique() >= rules.min_test_cities and all(lo <= s <= hi for s in (share_n, share_d)))


def buffer_mask(tiles: pd.DataFrame, blds: pd.DataFrame, cities: dict = CITIES) -> np.ndarray:
    """Pool buildings within BUFFER_M of a test tile, or touching an edge shared with a test tile."""
    mask = np.zeros(len(blds), dtype=bool)
    for city in cities:
        rects = tiles.loc[(tiles.city == city) & tiles.test, ["x_min", "y_min", "x_max", "y_max"]].to_numpy()
        idx = np.where((blds.city == city) & ~blds.test)[0]
        if len(rects) == 0 or len(idx) == 0:
            continue
        x, y = blds.x.to_numpy()[idx, None], blds.y.to_numpy()[idx, None]
        dx = np.maximum(0, np.maximum(rects[:, 0] - x, x - rects[:, 2]))
        dy = np.maximum(0, np.maximum(rects[:, 1] - y, y - rects[:, 3]))
        mask[idx] = np.hypot(dx, dy).min(axis=1) <= BUFFER_M
    test_cells = set(zip(tiles.city[tiles.test], tiles.gx[tiles.test], tiles.gy[tiles.test]))
    for side, (ox, oy) in SIDES.items():
        nb_test = np.array([(s, x + ox, y + oy) in test_cells for s, x, y in zip(blds.city, blds.gx, blds.gy)])
        mask |= ~blds.test.to_numpy() & blds[f"edge_{side}"].to_numpy() & nb_test
    return mask


def draw_map(tiles: pd.DataFrame, blds: pd.DataFrame, path: Path, seed: int, cities: dict = CITIES,
             tile_note: str = TURKEY_TILE_NOTE, block_tiles: int = BLOCK_TILES) -> None:
    ncols = min(4, len(cities) + 1)                  # one panel per city plus the legend; Türkiye: 2 x 4
    nrows = math.ceil((len(cities) + 1) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4.3 * nrows), facecolor=COLORS["surface"],
                             squeeze=False)
    for ax, city in zip(axes.flat, sorted(cities)):
        g, b = tiles[tiles.city == city], blds[(blds.city == city) & blds.buffer]
        ox, oy, w = g.x_min.min(), g.y_max.max(), (g.x_max - g.x_min).iloc[0]
        for r in g.itertuples():
            ax.add_patch(Rectangle(((r.x_min - ox) / 1000, (r.y_min - oy) / 1000), w / 1000, w / 1000,
                                   facecolor=COLORS["test" if r.test else "pool"], edgecolor=COLORS["surface"], lw=0.5))
        bs = block_tiles * w / 1000
        for bx, by in {(x // block_tiles, y // block_tiles) for x, y in zip(g.gx, g.gy)}:
            ax.add_patch(Rectangle((bx * bs, -(by + 1) * bs), bs, bs, fill=False, edgecolor=COLORS["line"], lw=0.9))
        ax.scatter((b.x - ox) / 1000, (b.y - oy) / 1000, s=0.6, color=COLORS["buffer"], linewidths=0)
        ax.set_title(f"{cities[city][0]}: {g[g.test].block.nunique()} test blocks", fontsize=11, color="#0b0b0b", loc="left")
        ax.set_aspect("equal")
        ax.autoscale_view()
        ax.set_facecolor(COLORS["surface"])
        ax.tick_params(colors=COLORS["muted"], labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
        ax.set_xlabel("km", fontsize=8, color=COLORS["muted"])
    city_axes = axes.flat[:len(cities)]
    sx = max(np.ptp(ax.get_xlim()) for ax in city_axes)
    sy = max(np.ptp(ax.get_ylim()) for ax in city_axes)
    for ax in city_axes:  # same scale in every panel
        ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[0] + sx)
        ax.set_ylim(ax.get_ylim()[1] - sy, ax.get_ylim()[1])
    for ax in axes.flat[len(cities) + 1:]:
        ax.axis("off")
    leg = axes.flat[len(cities)]
    leg.axis("off")
    leg.legend(handles=[Patch(color=COLORS["test"], label="test tile"), Patch(color=COLORS["pool"], label="pool tile"),
                        Line2D([], [], color=COLORS["line"], lw=0.9, label=f"block boundary ({block_tiles}×{block_tiles} tiles)"),
                        Line2D([], [], ls="", marker="o", ms=3, color=COLORS["buffer"],
                               label=f"buffer building (≤{BUFFER_M} m from a test tile)")],
               loc="upper left", frameon=False, fontsize=10)
    leg.text(0, 0.35, f"{tile_note}. North is up.\nSplit seed: {seed}", fontsize=9, color=COLORS["line"],
             transform=leg.transAxes, va="top")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=COLORS["surface"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", required=True, help="output folder of count_labels.py")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--map", default="docs/img/block_map.png")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    tiles = assign_blocks(pd.read_csv(Path(args.counts) / "turkey_tiles.csv"))
    blds = pd.read_csv(Path(args.counts) / "turkey_buildings.csv")
    blds = blds.merge(tiles[["tile", "city", "block", "gx", "gy"]], on="tile")
    valid = blds[blds.raster_px > 0]
    blocks = valid.groupby("block").agg(city=("city", "first"), n=("label", "size"),
                                        des=("label", lambda s: int((s == 3).sum())))
    blocks["ratio"] = blocks.des / blocks.n

    seed = next((s for s in range(1000) if acceptable(blocks, pick_test(blocks, s))), None)
    if seed is None:
        sys.exit("No split satisfies the requirements; revisit the parameters.")
    test_blocks = pick_test(blocks, seed)
    tiles["test"] = tiles.block.isin(test_blocks)
    blds["test"] = blds.block.isin(test_blocks)
    blds["buffer"] = buffer_mask(tiles, blds) & (blds.raster_px > 0)
    blds["split"] = np.select([blds.raster_px == 0, blds.test, blds.buffer], ["zero_pixel", "test", "buffer"], "pool")

    ids = lambda kind: blds[blds.split == kind].groupby("tile").ann_id.agg(lambda s: ";".join(map(str, sorted(s))))
    manifest = tiles[["tile", "city", "block"]].assign(split=np.where(tiles.test, "test", "pool"))
    manifest["buffer_ann_ids"] = manifest.tile.map(ids("buffer")).fillna("")
    manifest["zero_pixel_ann_ids"] = manifest.tile.map(ids("zero_pixel")).fillna("")
    out = Path(args.splits)
    out.mkdir(parents=True, exist_ok=True)
    manifest.sort_values("tile").to_csv(out / "split_manifest.csv", index=False, lineterminator="\n")
    digest = hashlib.sha256((out / "split_manifest.csv").read_bytes()).hexdigest()
    (out / "split_manifest.sha256").write_text(f"{digest}  split_manifest.csv\n", encoding="utf-8", newline="\n")
    draw_map(tiles, blds, Path(args.map), seed)

    # --- Summary ---
    cls = {1: "intact", 2: "damaged", 3: "destroyed"}
    print(f"Seed: {seed} | block: {BLOCK_TILES}x{BLOCK_TILES} tiles | test fraction: {TEST_FRACTION} | buffer: {BUFFER_M} m")
    tab = pd.crosstab([blds.city, blds.split], blds.label).rename(columns=cls)
    tab["total"] = tab.sum(axis=1)
    print(f"Blocks: {len(blocks)}; test candidates (>= {MIN_TEST_BLOCK} buildings): "
          f"{(blocks.n >= MIN_TEST_BLOCK).sum()}; test: {len(test_blocks)}")
    per_city = tiles.groupby("city").agg(pixel_m=("pixel_m", "first"), tiles=("tile", "size"), blocks=("block", "nunique"),
                                         test_tiles=("test", "sum"),
                                         test_blocks=("block", lambda s: s[tiles.loc[s.index, "test"]].nunique()))
    per_city = per_city.join(pd.crosstab(blds.city, blds.label).rename(columns=cls))
    print("\n== Tiles, blocks and buildings per city (before the split) ==")
    print(per_city.round(4).to_string())
    print("\n== City x split, buildings per class ==")
    print(tab.to_string())
    tot = pd.crosstab(blds.split, blds.label, margins=True, margins_name="total").rename(columns=cls)
    print("\n== Total ==")
    print(tot.to_string())
    n_p = int((blds.split == "pool").sum())
    t = blds[blds.split == "test"]
    print(f"\nN_P (candidate pool) = {n_p}; 1% = {round(0.01 * n_p)}, 5% = {round(0.05 * n_p)} buildings")
    print("\n== Requirements ==")
    sizes = blds[blds.test & (blds.raster_px > 0)].groupby("block").agg(n=("label", "size"),
                                                                       des=("label", lambda s: int((s == 3).sum())))
    checks = [("destroyed in test", int((t.label == 3).sum()), MIN_TEST_DESTROYED),
              ("test blocks with destroyed buildings", int((sizes.des > 0).sum()), MIN_TEST_BLOCKS),
              ("cities in test", t.city.nunique(), MIN_TEST_CITIES)]
    for name, got, need in checks:
        print(f"  {name}: {got} (target >= {need}) {'OK' if got >= need else 'NOT MET'}")
    print(f"  buildings per test block: min {sizes.n.min()}, median {int(sizes.n.median())}, max {sizes.n.max()}; "
          f"test blocks without destroyed buildings: {(sizes.des == 0).sum()}")
    print(f"\nWritten: {out / 'split_manifest.csv'} (sha256 {digest}), {args.map}")


if __name__ == "__main__":
    main()
