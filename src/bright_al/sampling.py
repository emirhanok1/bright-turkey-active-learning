"""Training sample plan of one round (EXPERIMENT_PROTOCOL section 2).

The whole round is drawn up front from (train seed, round), so an interrupted round resumes by skipping the
samples already used, with no random state to restore.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

CROP = 640
TILE_SIZE = 1024          # every Türkiye tile is 1024 x 1024 (data_summary section 2)
CAT_MAX_RATIO = 0.75      # BRIGHT imutils.random_crop


@dataclass(frozen=True)
class Sample:
    tile: str
    source: bool          # True: fully labelled source-event tile with BRIGHT's crop rule
    y0: int               # crop origin; -1 for source samples (chosen at load time from the label)
    x0: int
    flip_lr: bool         # BRIGHT order: crop, left-right flip, up-down flip, rotation
    flip_ud: bool
    rot_k: int            # always rotated, k in {1, 2, 3} as in BRIGHT
    seed: int             # source crop draws


def plan_rng(train_seed: int, round_: int) -> np.random.Generator:
    return np.random.default_rng([train_seed, round_])


def centroid_window(c: float, size: int, crop: int, rng: np.random.Generator) -> int:
    """Uniform crop start such that the pixel holding coordinate c lies inside [start, start + crop)."""
    p = int(math.floor(min(max(c, 0.0), size - 1e-6)))
    lo, hi = max(0, p - crop + 1), min(size - crop, p)
    return int(rng.integers(lo, hi + 1))


def make_plan(labelled: pd.DataFrame, n_samples: int, rng: np.random.Generator, *, source_tiles=(),
              rho: float = 0.0, crop: int = CROP, tile_size: int = TILE_SIZE) -> list[Sample]:
    """n_samples crops: round(rho * n) from source tiles, the rest centred on a uniformly drawn labelled building.

    labelled: rows of BuildingIndex.frame (tile, cx, cy) for the buildings opened so far.
    """
    if not 0 <= rho <= 1:
        raise ValueError("rho must be in [0, 1]")
    if len(labelled) == 0 or (rho > 0 and len(source_tiles) == 0):
        raise ValueError("need labelled buildings, and source tiles when rho > 0")
    is_source = rng.permutation(n_samples) < round(rho * n_samples)
    tiles, cx, cy = labelled["tile"].to_numpy(), labelled["cx"].to_numpy(), labelled["cy"].to_numpy()
    plan = []
    for src in is_source:
        flips = rng.random(2) > 0.5
        k = int(rng.integers(3)) + 1
        seed = int(rng.integers(2 ** 31))
        if src:
            plan.append(Sample(str(source_tiles[rng.integers(len(source_tiles))]), True, -1, -1, *map(bool, flips), k, seed))
        else:
            i = int(rng.integers(len(tiles)))
            y0, x0 = centroid_window(cy[i], tile_size, crop, rng), centroid_window(cx[i], tile_size, crop, rng)
            plan.append(Sample(str(tiles[i]), False, y0, x0, *map(bool, flips), k, seed))
    return plan


def bright_crop(label: np.ndarray, crop: int, rng: np.random.Generator, ignore: int = 255,
                cat_max_ratio: float = CAT_MAX_RATIO, tries: int = 10) -> tuple[int, int]:
    """BRIGHT's random_crop box: up to `tries` draws, keep the first whose largest class is < cat_max_ratio of
    the labelled pixels, else the last draw. (BRIGHT's `len(cnt > 1)` only tests that some class is present.)"""
    h, w = label.shape
    if h < crop or w < crop:
        raise ValueError("tile smaller than the crop")
    for _ in range(tries):
        y0, x0 = int(rng.integers(h - crop + 1)), int(rng.integers(w - crop + 1))
        values, counts = np.unique(label[y0:y0 + crop, x0:x0 + crop], return_counts=True)
        counts = counts[values != ignore]
        if len(counts) and counts.max() / counts.sum() < cat_max_ratio:
            break
    return y0, x0
