"""Block bootstrap and the pre-registered decision rules (ROADMAP section 6, EXPERIMENT_PROTOCOL section 7).

Units are test blocks: buildings in a block are not independent, so whole blocks are resampled. All arms and
seeds are scored on the same resamples (paired). Recall in a resample is pooled: sum of hits / sum of totals.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_RESAMPLES, BOOTSTRAP_SEED = 10_000, 0
DESTROYED = 3
MAX_PRECISION_DROP = 0.03        # H1 condition (c): 3 percentage points (EXPERIMENT_PROTOCOL section 7)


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


def h1_recall(counts: UnitCounts, arm: str, baseline: str = "random", n_comparisons: int = 2,
              weights: np.ndarray | None = None) -> Comparison:
    """H1 conditions (a) and (b): the Bonferroni-corrected (95 % / n) lower bound > 0 and the difference > 0 in
    every seed. Not the H1 decision on its own; h1() adds the precision condition (c)."""
    return _compare(counts, arm, baseline, 1 - 0.05 / n_comparisons, 0.0, weights)


def difference(counts: UnitCounts, arm: str, baseline: str, level: float = 0.95,
               weights: np.ndarray | None = None) -> Comparison:
    """Descriptive recall difference arm - baseline with its block-bootstrap interval; no decision rule
    (supported only says: lower bound > 0 and positive in every seed)."""
    return _compare(counts, arm, baseline, level, 0.0, weights)


def precision(truth, preds, cls: int = DESTROYED) -> np.ndarray:
    """Pooled precision per seed on the whole test set, (S,): correct calls of cls / calls of cls; NaN if none."""
    truth, preds = np.asarray(truth), np.atleast_2d(preds)
    if preds.shape[1] != truth.size:
        raise ValueError(f"{preds.shape[1]} predictions for {truth.size} buildings")
    called = (preds == cls).sum(axis=1)
    correct = ((preds == cls) & (truth == cls)).sum(axis=1)
    return np.where(called > 0, correct / np.maximum(called, 1), np.nan)


@dataclass(frozen=True)
class PrecisionCheck:
    arm: tuple[float, ...]       # per-seed destroyed precision
    baseline: tuple[float, ...]
    gap: float                   # seed-mean arm - seed-mean baseline; NaN if a seed made no destroyed call
    max_drop: float
    passed: bool


def precision_check(truth, arm_preds, baseline_preds, max_drop: float = MAX_PRECISION_DROP) -> PrecisionCheck:
    """H1 condition (c): seed-mean precision of the arm at most max_drop below the baseline's (boundary passes)."""
    a, b = precision(truth, arm_preds), precision(truth, baseline_preds)
    if a.shape != b.shape:
        raise ValueError("arm and baseline need the same seeds")
    gap = float(a.mean() - b.mean())
    passed = bool(np.isfinite(gap) and gap >= -max_drop - 1e-12)    # tolerance: 0.42 - 0.45 is not exactly -0.03
    return PrecisionCheck(tuple(map(float, a)), tuple(map(float, b)), gap, max_drop, passed)


@dataclass(frozen=True)
class H1Result:
    recall: Comparison           # conditions (a) and (b)
    precision: PrecisionCheck    # condition (c)

    @property
    def supported(self) -> bool:
        return self.recall.supported and self.precision.passed


def h1(unit_of_building, truth, preds: dict[str, np.ndarray], arm: str, baseline: str = "random",
       n_comparisons: int = 2, max_precision_drop: float = MAX_PRECISION_DROP,
       weights: np.ndarray | None = None) -> H1Result:
    """The H1 decision (ROADMAP section 6): supported iff (a), (b) and (c) all hold.

    unit_of_building, truth: (N,) per test building. preds: arm -> (S, N) predicted labels per seed.
    """
    counts = unit_counts(unit_of_building, truth, {k: preds[k] for k in (arm, baseline)})
    return H1Result(h1_recall(counts, arm, baseline, n_comparisons, weights),
                    precision_check(truth, preds[arm], preds[baseline], max_precision_drop))


def h3(counts: UnitCounts, arm: str = "K3", baseline: str = "K2", margin: float = -0.03,
       weights: np.ndarray | None = None) -> Comparison:
    """Non-inferiority: supported iff the 95 % lower bound > margin and the difference is > margin in every seed."""
    return _compare(counts, arm, baseline, 0.95, margin, weights)


def unit_confusion(unit_of_building, truth, preds) -> tuple[tuple[str, ...], np.ndarray]:
    """(units, (S, U, 3, 3)) confusion counts per seed and unit over every unit; rows true label 1..3, columns prediction."""
    unit_of_building, truth, preds = np.asarray(unit_of_building), np.asarray(truth), np.atleast_2d(preds)
    if preds.shape[1] != truth.size or unit_of_building.size != truth.size:
        raise ValueError("one unit, label and prediction per building")
    units = tuple(sorted(set(unit_of_building.tolist())))
    col = {u: j for j, u in enumerate(units)}
    idx = np.array([col[u] for u in unit_of_building], dtype=np.int64)
    out = np.zeros((preds.shape[0], len(units), 3, 3))
    for s, row in enumerate(preds):
        np.add.at(out[s], (idx, truth - 1, row - 1), 1)
    return units, out


def pooled_confusion(conf: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """(S, U, 3, 3) -> (S, 3, 3) summed over units; with weights (R, U) -> (R, S, 3, 3) per resample."""
    return conf.sum(axis=1) if weights is None else np.einsum("ru,suij->rsij", weights, conf)


def f1_scores(conf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(destroyed F1, macro F1 over the three damage levels) from confusion counts (..., 3, 3); an empty class scores 0."""
    tp = np.diagonal(conf, axis1=-2, axis2=-1)
    denom = 2 * tp + (conf.sum(axis=-2) - tp) + (conf.sum(axis=-1) - tp)
    f1 = np.where(denom > 0, 2 * tp / np.where(denom > 0, denom, 1), 0.0)
    return f1[..., DESTROYED - 1], f1.mean(axis=-1)


def f1_comparison(unit_of_building, truth, arm_preds, baseline_preds, n_comparisons: int = 2,
                  weights: np.ndarray | None = None) -> Comparison:
    """Destroyed F1 difference arm - baseline: per seed on the whole test set, seed mean, and a Bonferroni block-
    bootstrap interval over every unit (stratified arm, EXPERIMENT_PROTOCOL section 7). Both arms share the seeds
    and the resamples. supported: lower bound > 0 and positive in every seed."""
    units, conf_a = unit_confusion(unit_of_building, truth, arm_preds)
    _, conf_b = unit_confusion(unit_of_building, truth, baseline_preds)
    if conf_a.shape != conf_b.shape:
        raise ValueError("arm and baseline need the same seeds")
    if weights is None:
        weights = bootstrap_weights(len(units))
    per_seed = f1_scores(pooled_confusion(conf_a))[0] - f1_scores(pooled_confusion(conf_b))[0]
    boot = (f1_scores(pooled_confusion(conf_a, weights))[0] - f1_scores(pooled_confusion(conf_b, weights))[0]).mean(axis=1)
    level = 1 - 0.05 / n_comparisons
    tail = (1 - level) / 2 * 100
    lower, upper = np.percentile(boot, [tail, 100 - tail])
    supported = bool(lower > 0 and np.all(per_seed > 0))
    return Comparison(float(per_seed.mean()), tuple(map(float, per_seed)), float(lower), float(upper), level, supported)


NONINFERIORITY_MARGIN = 0.03     # stratified arm: 3 F1 points, the H3 margin (EXPERIMENT_PROTOCOL section 7)


def stratified_verdict(c: Comparison, margin: float = NONINFERIORITY_MARGIN) -> str:
    """The stratified arm's rule, tried in order: better, not worse (within the margin), worse, not distinguished."""
    if c.lower > 0 and all(d > 0 for d in c.per_seed):
        return "better"
    if c.lower > -margin and all(d > -margin for d in c.per_seed):
        return "not worse"
    if c.upper < 0:
        return "worse"
    return "not distinguished"


def auc(score, positive) -> float:
    """Area under the ROC curve (Mann-Whitney, ties count half); NaN without both classes."""
    from scipy.stats import rankdata

    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(score, positive) -> float:
    """Average precision over distinct score thresholds (step-wise, as scikit-learn); NaN without positives."""
    score, positive = np.asarray(score, dtype=float), np.asarray(positive, dtype=bool)
    if not positive.any():
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s, p = score[order], positive[order]
    last = np.r_[np.flatnonzero(np.diff(s)), s.size - 1]             # end of each run of equal scores
    tp = np.cumsum(p)[last]
    precision, recall = tp / (last + 1), tp / p.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def super_block(block: str) -> str:
    """2 x 2 merge of 3 x 3-tile blocks: 'city_BXBY' -> 'city_(BX//2)(BY//2)' (EXPERIMENT_PROTOCOL section 7)."""
    city, code = block.rsplit("_", 1)
    if len(code) != 4 or not code.isdigit():
        raise ValueError(f"unexpected block id {block!r}")
    return f"{city}_{int(code[:2]) // 2:02d}{int(code[2:]) // 2:02d}"
