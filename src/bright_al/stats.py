"""Block bootstrap and the pre-registered decision rules (ROADMAP section 6, EXPERIMENT_PROTOCOL section 7).

Units are test blocks: buildings in a block are not independent, so whole blocks are resampled. All arms and
seeds are scored on the same resamples (paired). Recall in a resample is pooled: sum of hits / sum of totals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_RESAMPLES, BOOTSTRAP_SEED = 10_000, 0
DESTROYED = 3


@dataclass(frozen=True)
class UnitCounts:
    """Per-unit totals of one class and, per arm, per-seed hits (correct predictions of that class)."""
    units: tuple[str, ...]
    total: np.ndarray               # (U,)
    hits: dict[str, np.ndarray]     # arm -> (S, U)


def unit_counts(unit_of_building, truth, preds: dict[str, np.ndarray], cls: int = DESTROYED) -> UnitCounts:
    """Keeps only units that contain the class: the others add nothing to its recall.

    unit_of_building, truth: (N,) per test building. preds: arm -> (S, N) predicted labels per seed.
    """
    unit_of_building, truth = np.asarray(unit_of_building), np.asarray(truth)
    units = tuple(sorted(set(unit_of_building[truth == cls].tolist())))
    col = {u: j for j, u in enumerate(units)}
    keep = truth == cls
    idx = np.array([col[u] for u in unit_of_building[keep]], dtype=np.int64)
    total = np.bincount(idx, minlength=len(units))
    hits = {}
    for arm, p in preds.items():
        p = np.atleast_2d(p)
        if p.shape[1] != truth.size:
            raise ValueError(f"{arm}: {p.shape[1]} predictions for {truth.size} buildings")
        hits[arm] = np.stack([np.bincount(idx, weights=(row[keep] == cls), minlength=len(units)) for row in p])
    return UnitCounts(units, total, hits)


def bootstrap_weights(n_units: int, n_resamples: int = N_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """(R, U) multiplicities: each row draws n_units units with replacement."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_units, np.full(n_units, 1 / n_units), size=n_resamples)


def recall(hits: np.ndarray, total: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Pooled recall per seed, (S,); with weights (R, U) -> (R, S)."""
    if weights is None:
        return hits.sum(axis=1) / total.sum()
    return (weights @ hits.T) / (weights @ total)[:, None]


@dataclass(frozen=True)
class Comparison:
    delta: float                 # seed-mean recall difference (arm - baseline) on the full test set
    per_seed: tuple[float, ...]
    lower: float
    upper: float
    level: float                 # two-sided confidence level of [lower, upper]
    supported: bool


def _compare(counts: UnitCounts, arm: str, baseline: str, level: float, threshold: float,
             weights: np.ndarray | None) -> Comparison:
    if weights is None:
        weights = bootstrap_weights(len(counts.units))
    a, b = counts.hits[arm], counts.hits[baseline]
    if a.shape != b.shape:
        raise ValueError("arm and baseline need the same seeds")
    per_seed = recall(a, counts.total) - recall(b, counts.total)
    boot = (recall(a, counts.total, weights) - recall(b, counts.total, weights)).mean(axis=1)
    tail = (1 - level) / 2 * 100
    lower, upper = np.percentile(boot, [tail, 100 - tail])
    supported = bool(lower > threshold and np.all(per_seed > threshold))
    return Comparison(float(per_seed.mean()), tuple(map(float, per_seed)), float(lower), float(upper), level, supported)


def h1(counts: UnitCounts, arm: str, baseline: str = "random", n_comparisons: int = 2,
       weights: np.ndarray | None = None) -> Comparison:
    """Supported iff the Bonferroni-corrected (95 % / n) lower bound > 0 and the difference is > 0 in every seed."""
    return _compare(counts, arm, baseline, 1 - 0.05 / n_comparisons, 0.0, weights)


def h3(counts: UnitCounts, arm: str = "K3", baseline: str = "K2", margin: float = -0.03,
       weights: np.ndarray | None = None) -> Comparison:
    """Non-inferiority: supported iff the 95 % lower bound > margin and the difference is > margin in every seed."""
    return _compare(counts, arm, baseline, 0.95, margin, weights)


def super_block(block: str) -> str:
    """2 x 2 merge of 3 x 3-tile blocks: 'city_BXBY' -> 'city_(BX//2)(BY//2)' (EXPERIMENT_PROTOCOL section 7)."""
    city, code = block.rsplit("_", 1)
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"unexpected block id {block!r}")
    return f"{city}_{int(code[:2]) // 2:02d}{int(code[2:]) // 2:02d}"
