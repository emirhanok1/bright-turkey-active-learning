"""Pixel metrics (identical to BRIGHT's Evaluator) and building-level damage metrics."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CLASSES = 4          # 0 background, 1 intact, 2 damaged, 3 destroyed
DAMAGE_LABELS = (1, 2, 3)
_EPS = 1e-7            # same epsilon as BRIGHT util_func/metrics.py


class PixelConfusion:
    """Pooled pixel confusion matrix; IoU and mIoU follow BRIGHT's Evaluator (mean over all 4 classes)."""

    def __init__(self, n_classes: int = N_CLASSES):
        self.n = n_classes
        self.matrix = np.zeros((n_classes, n_classes), dtype=np.int64)

    def update(self, target: np.ndarray, pred: np.ndarray) -> None:
        if target.shape != pred.shape:
            raise ValueError(f"shape mismatch {target.shape} vs {pred.shape}")
        valid = (target >= 0) & (target < self.n)
        idx = self.n * target[valid].astype(np.int64) + pred[valid].astype(np.int64)
        self.matrix += np.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def iou(self) -> np.ndarray:
        tp = np.diag(self.matrix)
        return tp / (self.matrix.sum(axis=1) + self.matrix.sum(axis=0) - tp + _EPS)

    def miou(self) -> float:
        return float(np.nanmean(self.iou()))


def footprint_pixels(damage_probs: np.ndarray, crop: tuple[int, int, np.ndarray]) -> np.ndarray:
    """(3, n) damage-class probabilities of the n pixels of one footprint.

    damage_probs: (3, H, W) softmax over the intact/damaged/destroyed logits, i.e. background dropped and the
    three classes renormalised per pixel (ROADMAP section 5). crop: (y0, x0, mask) from footprints.rasterize.
    """
    y0, x0, mask = crop
    if not mask.any():
        raise ValueError("empty footprint")
    return damage_probs[:, y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]][:, mask]


def footprint_mean(damage_probs: np.ndarray, crop: tuple[int, int, np.ndarray]) -> np.ndarray:
    """Mean damage-class probabilities over one footprint."""
    return footprint_pixels(damage_probs, crop).mean(axis=1)


@dataclass(frozen=True)
class FootprintSummary:
    """What every aggregation method and the entropy score need, so pixels need not be kept."""
    mean: np.ndarray     # (3,) mean probabilities
    votes: np.ndarray    # (3,) number of pixels whose argmax is each class
    entropy: float       # mean pixel entropy (nats); a mean, not a sum, so large buildings get no advantage


def footprint_summary(damage_probs: np.ndarray, crop: tuple[int, int, np.ndarray]) -> FootprintSummary:
    p = footprint_pixels(damage_probs, crop).astype(np.float64)
    plogp = np.where(p > 0, p * np.log(np.where(p > 0, p, 1.0)), 0.0)
    votes = np.bincount(p.argmax(axis=0), minlength=3)
    return FootprintSummary(p.mean(axis=1), votes, float(-plogp.sum(axis=0).mean()))


def aulc(budgets, values) -> float:
    """Area under a learning curve divided by the budget span (trapezoid rule), i.e. in the units of `values`."""
    b, v = np.asarray(budgets, dtype=float), np.asarray(values, dtype=float)
    if b.shape != v.shape or b.size < 2 or np.any(np.diff(b) <= 0):
        raise ValueError("need at least two strictly increasing budgets, one value each")
    return float(np.sum((v[1:] + v[:-1]) / 2 * np.diff(b)) / (b[-1] - b[0]))


def class_auc(truth, scores, label: int = 3) -> float:
    """Rank AUC of one class against the others; equal scores count half."""
    truth, scores = np.asarray(truth), np.asarray(scores, dtype=float)
    positive = truth == label
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        raise ValueError("AUC needs the class and at least one other building")
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def recall_at_share(truth, scores, share: float, label: int = 3) -> float:
    """Recall of one class when the top `share` of buildings by score are flagged; equal scores keep file order."""
    truth, scores = np.asarray(truth), np.asarray(scores, dtype=float)
    positive = truth == label
    if not positive.any() or not 0 < share <= 1:
        raise ValueError("need the class among the buildings and 0 < share <= 1")
    flagged = np.argsort(-scores, kind="stable")[:max(1, round(share * len(truth)))]
    return float(positive[flagged].sum() / positive.sum())


class BuildingConfusion:
    """3 x 3 confusion over damage labels 1..3; rows are truth, columns predictions."""

    def __init__(self):
        self.matrix = np.zeros((3, 3), dtype=np.int64)

    def update(self, truth, pred) -> None:
        np.add.at(self.matrix, (np.asarray(truth) - 1, np.asarray(pred) - 1), 1)

    def recall(self) -> np.ndarray:
        return _ratio(np.diag(self.matrix), self.matrix.sum(axis=1))

    def precision(self) -> np.ndarray:
        return _ratio(np.diag(self.matrix), self.matrix.sum(axis=0))

    def f1(self) -> np.ndarray:
        """2TP / (2TP + FP + FN): the harmonic mean where defined, 0 for a class that exists but is never found,
        NaN only for a class absent from both truth and predictions."""
        tp = np.diag(self.matrix)
        return _ratio(2 * tp, self.matrix.sum(axis=0) + self.matrix.sum(axis=1))

    def summary(self) -> dict:
        names = ("intact", "damaged", "destroyed")
        out = {f"{m}_{n}": float(v) for m, values in (("recall", self.recall()), ("precision", self.precision()),
                                                     ("f1", self.f1())) for n, v in zip(names, values)}
        f1 = self.f1()
        out["macro_f1"] = float(np.nanmean(f1)) if np.isfinite(f1).any() else float("nan")  # all undefined
        out["n_buildings"] = int(self.matrix.sum())
        out["confusion"] = self.matrix.tolist()
        return out


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
