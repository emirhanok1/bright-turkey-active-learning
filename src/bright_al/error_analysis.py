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


def check_items(sample: pd.DataFrame, k: int = 20) -> list[str]:
    """Short label check (change 4): the first k KY, BY and YA by item id and the DY partners of those YA."""
    s = sample.sort_values("item")
    first = {g: s.item[s.group == g].head(k).tolist() for g in ("KY", "BY", "YA")}
    if any(len(v) < k for v in first.values()):
        raise ValueError(f"fewer than {k} items in a group")
    partners = s.item[(s.group == "DY") & s.partner.isin(first["YA"])].tolist()
    if len(partners) != k:
        raise ValueError("every chosen YA needs exactly one DY partner")
    return sorted(first["KY"] + first["BY"] + first["YA"] + partners)


def nodata_mask(sar: np.ndarray, min_region: int = 10_000) -> np.ndarray:
    """Zero-valued 4-connected regions of at least min_region pixels (outside the SAR swath)."""
    from scipy import ndimage
    lab, n = ndimage.label(sar == 0)
    if n == 0:
        return np.zeros(sar.shape, dtype=bool)
    big = np.bincount(lab.ravel()) >= min_region
    big[0] = False
    return big[lab]


def percentile_ranks(sar: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Mid-rank percentile (0-100) of each valid 8-bit pixel among the tile's valid pixels; NaN elsewhere."""
    counts = np.bincount(sar[valid].ravel(), minlength=256).astype(np.float64)
    mid = (np.cumsum(counts) - counts / 2) / counts.sum() * 100
    out = np.full(sar.shape, np.nan)
    out[valid] = mid[sar[valid]]
    return out


def building_signals(footprint, cover: np.ndarray, ranks: np.ndarray, attach_px: int, ring_px: int,
                     min_valid: float = 0.5) -> dict:
    """Attachment and SAR measures (A1, A3-A6) of one building.

    footprint: (y0, x0, mask) as returned by footprints.rasterize; cover: how many buildings of the tile cover
    each pixel (this one included), so overlapping footprints count as attached. attached: another building's
    pixel within attach_px of the footprint. The ring is every non-footprint pixel within ring_px. SAR measures
    are NaN when under min_valid of the footprint or ring pixels have a rank."""
    from scipy import ndimage
    fy, fx, mask = footprint
    if not mask.any():
        raise ValueError("building has no pixels")
    pad = max(attach_px, ring_px) + 1
    y0, x0 = max(fy - pad, 0), max(fx - pad, 0)
    y1, x1 = min(fy + mask.shape[0] + pad, cover.shape[0]), min(fx + mask.shape[1] + pad, cover.shape[1])
    own = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    own[fy - y0:fy - y0 + mask.shape[0], fx - x0:fx - x0 + mask.shape[1]] = mask
    others = cover[y0:y1, x0:x1] - own > 0
    r = ranks[y0:y1, x0:x1]
    dist = ndimage.distance_transform_edt(~own)
    attached = bool((others & (dist <= attach_px)).any())
    fp, ring = r[own], r[~own & (dist <= ring_px)]
    nan = float("nan")
    out = {"attached": attached, "sar_median": nan, "fp_bright": nan, "ring_bright": nan, "ring_dark": nan}
    if np.isnan(fp).mean() > 1 - min_valid or np.isnan(ring).mean() > 1 - min_valid:
        return out
    fp, ring = fp[~np.isnan(fp)], ring[~np.isnan(ring)]
    out.update(sar_median=float(np.median(fp)), fp_bright=float((fp > 90).mean()),
               ring_bright=float((ring > 90).mean()), ring_dark=float((ring < 10).mean()))
    return out


def _unit_sums(v, sel, ui, si, shape):
    s, c = np.zeros(shape), np.zeros(shape)
    np.add.at(s, (ui[sel], si[sel]), v[sel])
    np.add.at(c, (ui[sel], si[sel]), 1)
    return s, c


def compare(values, group, unit, a: str, b: str, strata=None, n_resamples: int | None = None,
            seed: int | None = None) -> dict:
    """Mean of group a minus the mean of group b standardised to a's strata shares (no strata: the plain
    difference), with the 95 % percentile interval of a bootstrap that resamples units (blocks). NaN values
    are left out; resamples in which a stratum of a has no b are NaN and counted in nan_share."""
    from bright_al.stats import BOOTSTRAP_SEED, N_RESAMPLES, bootstrap_weights
    v, g = np.asarray(values, dtype=np.float64), np.asarray(group)
    ok = ~np.isnan(v)
    _, ui = np.unique(np.asarray(unit), return_inverse=True)
    _, si = np.unique(np.zeros(len(v)) if strata is None else np.asarray(strata), return_inverse=True)
    shape = (ui.max() + 1, si.max() + 1)
    sa, ca = _unit_sums(v, ok & (g == a), ui, si, shape)
    sb, cb = _unit_sums(v, ok & (g == b), ui, si, shape)

    def est(m):
        with np.errstate(invalid="ignore", divide="ignore"):
            na, nb = m @ ca, m @ cb
            mean_a = (m @ sa).sum(axis=1) / na.sum(axis=1)
            share = na / na.sum(axis=1, keepdims=True)
            mean_b = np.where(share > 0, share * ((m @ sb) / nb), 0).sum(axis=1)
        return mean_a, mean_b

    mean_a, mean_b = est(np.ones((1, shape[0])))
    ba, bb = est(bootstrap_weights(shape[0], n_resamples or N_RESAMPLES, BOOTSTRAP_SEED if seed is None else seed))
    boot = ba - bb
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return {"a": a, "b": b, "n_a": int(ca.sum()), "n_b": int(cb.sum()), "mean_a": float(mean_a[0]),
            "mean_b": float(mean_b[0]), "diff": float(mean_a[0] - mean_b[0]), "lo": float(lo), "hi": float(hi),
            "nan_share": float(np.isnan(boot).mean())}


ANSWERS = ("intact", "damaged", "destroyed", "cant")


def _shares(s5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row of (R, n) answers: 'destroyed' share among decided answers and 'cant' share among answered."""
    answered = s5 != ""
    decided = answered & (s5 != "cant")
    with np.errstate(invalid="ignore", divide="ignore"):
        destroyed = (s5 == "destroyed").sum(axis=-1) / decided.sum(axis=-1)
        cant = (s5 == "cant").sum(axis=-1) / answered.sum(axis=-1)
    return destroyed, cant


def label_check(frame: pd.DataFrame, n_resamples: int = 10_000, seed: int = 0) -> dict:
    """Short label check (change 4). frame: one row per building with item, group, label, partner (the YA item
    of a DY) and s5 ('' when unanswered). 'destroyed' and 'cant' shares per group; KY - BY resampling each
    group on its own, YA - DY resampling YA-DY pairs; 95 % percentile intervals."""
    s5 = frame.s5.fillna("").to_numpy(dtype=object)
    if not np.isin(s5, ("",) + ANSWERS).all():
        raise ValueError("unknown answer")
    g = frame.group.to_numpy()
    rng = np.random.default_rng(seed)
    out = {"groups": {}, "comparisons": []}
    for name in ("KY", "BY", "YA", "DY"):
        v = s5[g == name]
        d, c = _shares(v[None, :])
        out["groups"][name] = {"n": int(v.size), "answered": int((v != "").sum()),
                               **{a: int((v == a).sum()) for a in ANSWERS},
                               "destroyed_share": float(d[0]), "cant_share": float(c[0])}

    def interval(boot_a, boot_b):
        diff = boot_a - boot_b
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        return float(lo), float(hi), float(np.isnan(diff).mean())

    ky, by = s5[g == "KY"], s5[g == "BY"]
    bk = _shares(ky[rng.integers(0, ky.size, (n_resamples, ky.size))])
    bb = _shares(by[rng.integers(0, by.size, (n_resamples, by.size))])
    ya = frame[frame.group == "YA"].set_index("item")
    dy = frame[frame.group == "DY"].set_index("partner")
    if set(dy.index) != set(ya.index):
        raise ValueError("every YA needs its DY partner")
    pa = ya.s5.fillna("").to_numpy(dtype=object)
    pd_ = dy.loc[ya.index].s5.fillna("").to_numpy(dtype=object)
    idx = rng.integers(0, pa.size, (n_resamples, pa.size))
    bya, bdy = _shares(pa[idx]), _shares(pd_[idx])
    for (a, b), (ba, bb_) in ((("KY", "BY"), (bk, bb)), (("YA", "DY"), (bya, bdy))):
        for k, measure in enumerate(("destroyed_share", "cant_share")):
            lo, hi, nan = interval(ba[k], bb_[k])
            out["comparisons"].append({"a": a, "b": b, "measure": measure,
                                       "diff": out["groups"][a][measure] - out["groups"][b][measure],
                                       "lo": lo, "hi": hi, "nan_share": nan})
    table = pd.crosstab(frame.label, frame.s5.replace("", "unanswered"))
    out["answer_by_label"] = {int(k): {a: int(n) for a, n in row.items()} for k, row in table.iterrows()}
    return out
