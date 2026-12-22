"""Error analysis (EXPERIMENT_PROTOCOL section 7): blind, controlled review sample and image crops.

Groups come from the upper bound's three seeds agreeing: KY missed destroyed, BY found destroyed, YA false alarm,
DY correct "not destroyed". KY, BY and YA are drawn uniformly; every YA gets a DY partner from the same tile and
class where possible, so false alarms are compared with correct buildings seen under the same imaging conditions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DESTROYED = 3
GROUPS = ("KY", "BY", "YA", "DY")
MATCH_LEVELS = ("tile_class", "tile", "city_class")  # DY partner, in order of preference


def groups(truth: np.ndarray, preds: np.ndarray) -> np.ndarray:
    """Group per building ('' when the seeds disagree); preds is (seeds, buildings) of labels 1..3."""
    called = preds == DESTROYED
    every, none = called.all(axis=0), ~called.any(axis=0)
    destroyed = truth == DESTROYED
    out = np.full(truth.shape, "", dtype=object)
    out[destroyed & none], out[destroyed & every] = "KY", "BY"
    out[~destroyed & every], out[~destroyed & none] = "YA", "DY"
    return out


def draw_sample(frame: pd.DataFrame, rng: np.random.Generator, k: int = 40) -> pd.DataFrame:
    """frame: one row per building with columns group, tile, label, city. Returns the sampled rows (frame index
    kept) with columns group, partner (frame index of the YA a DY is matched to) and match (its level)."""
    picked = []
    for g in ("KY", "BY", "YA"):
        pool = frame.index[frame.group == g].to_numpy()
        if len(pool) < k:
            raise ValueError(f"group {g} has {len(pool)} buildings, {k} needed")
        picked += [(i, g, -1, "") for i in rng.choice(pool, k, replace=False)]
    used = {i for i, *_ in picked}
    dy = frame[frame.group == "DY"]
    for ya, *_ in [p for p in picked if p[1] == "YA"]:
        row = frame.loc[ya]
        tests = {"tile_class": (dy.tile == row.tile) & (dy.label == row.label),
                 "tile": dy.tile == row.tile,
                 "city_class": (dy.city == row.city) & (dy.label == row.label)}
        for level in MATCH_LEVELS:
            pool = np.array([i for i in dy.index[tests[level]] if i not in used])
            if len(pool):
                i = rng.choice(pool)
                picked.append((i, "DY", ya, level))
                used.add(i)
                break
        else:
            raise ValueError(f"no DY partner for building {ya}")
    idx, g, partner, match = map(list, zip(*picked))
    out = frame.loc[idx].copy()
    out["group"], out["partner"], out["match"] = g, partner, match
    return out


def display_order(n: int, rng: np.random.Generator, repeats: int = 10) -> np.ndarray:
    """Positions 0..n-1 shuffled; `repeats` of the first half shown again, mixed into the second half."""
    order = rng.permutation(n)
    half = n // 2
    again = order[rng.choice(half, repeats, replace=False)]
    return np.concatenate([order[:half], rng.permutation(np.concatenate([order[half:], again]))])


def crop_window(polygon, width: int, height: int, min_side: int = 200, factor: float = 3.0) -> tuple[int, int, int]:
    """(x0, y0, side) of a square centred on the footprint's bounding box, then shifted to lie inside the tile
    (a building near the edge sits off-centre instead of beside a black margin); only a side larger than the
    tile still reaches past it."""
    p = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    lo, hi = p.min(axis=0), p.max(axis=0)
    side = max(min_side, int(np.ceil(factor * (hi - lo).max())))
    cx, cy = (lo + hi) / 2
    x0 = min(max(int(round(cx - side / 2)), 0), max(width - side, 0))
    y0 = min(max(int(round(cy - side / 2)), 0), max(height - side, 0))
    return x0, y0, side


def cut(image: np.ndarray, x0: int, y0: int, side: int) -> np.ndarray:
    """side x side window of an (H, W[, C]) image; outside the tile is black."""
    out = np.zeros((side, side) + image.shape[2:], dtype=image.dtype)
    h, w = image.shape[:2]
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if xa < xb and ya < yb:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = image[ya:yb, xa:xb]
    return out


def stretch(sar: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linear stretch of SAR amplitude to 0-255 between two values (the tile's 2nd and 98th percentiles)."""
    if hi <= lo:
        return np.zeros(sar.shape, dtype=np.uint8)
    return (np.clip((sar.astype(np.float64) - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8)


def reference_pairs(frame: pd.DataFrame, rng: np.random.Generator, min_area: float, n: int = 4) -> pd.DataFrame:
    """Reference card: n tiles from distinct settlements, one intact and one destroyed building each.

    frame: candidate (pool) buildings with columns tile, city, label, area_m2, tile_edge. Eligible buildings are
    at least min_area and off the tile edge; tiles holding both classes are shuffled and walked in order,
    skipping a settlement already used. Returns 2n rows (frame index kept) with a `pair` column 1..n."""
    ok = frame[(frame.area_m2 >= min_area) & ~frame.tile_edge.astype(bool) & frame.label.isin([1, DESTROYED])]
    both = ok.groupby("tile").label.nunique()
    tiles = np.array(sorted(both.index[both == 2]))
    picked, cities = [], set()
    for tile in rng.permutation(tiles):
        rows = ok[ok.tile == tile]
        if rows.city.iloc[0] in cities:
            continue
        cities.add(rows.city.iloc[0])
        for label in (1, DESTROYED):
            picked.append((rng.choice(rows.index[rows.label == label].to_numpy()), len(cities)))
        if len(cities) == n:
            break
    if len(cities) < n:
        raise ValueError(f"only {len(cities)} settlements have both classes, {n} needed")
    out = frame.loc[[i for i, _ in picked]].copy()
    out["pair"] = [p for _, p in picked]
    return out
