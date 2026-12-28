"""RQ3 condition K4 (EXPERIMENT_PROTOCOL section 8): the upper-bound model K1 tested with the pre-event optical
input set to zero, next to a re-run of K1 that checks the right model and code were used. No decision rule."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .aggregation import Aggregator
from .evaluate import BUILDING_COLUMNS, evaluate
from .splits import TEST, SplitManifest
from .stats import (DESTROYED, auc, average_precision, difference, f1_comparison, f1_scores, pooled_confusion,
                    unit_confusion, unit_counts)
from .tiles import TileStore

CONDITIONS = {"K1": False, "K4": True}      # condition -> optical input zeroed
MAX_CHANGED = 0.001                         # K1 re-run: at most 0.1 % of the test buildings may change label
DAMAGED = 2


def measure_condition(model, store: TileStore, manifest: SplitManifest, device, aggregator: Aggregator,
                      zero_pre: bool, predictions_csv: str | Path, workers: int = 2) -> dict:
    """Building metrics on every test tile (fp32, no TTA); the per-building predictions are saved for the report."""
    res = evaluate(model, store, manifest.tiles(TEST), manifest, device, amp=False, workers=workers, log_every=0,
                   zero_pre=zero_pre)
    pd.DataFrame([b for b in res.buildings if b[3] == TEST], columns=BUILDING_COLUMNS).to_csv(predictions_csv,
                                                                                              index=False)
    return res.building_metrics(TEST, aggregator)


def changed_share(saved, rerun) -> float:
    """Share of buildings whose predicted label differs between two aligned prediction vectors."""
    saved, rerun = np.asarray(saved), np.asarray(rerun)
    if saved.shape != rerun.shape:
        raise ValueError("aligned predictions of the same buildings are needed")
    return float((saved != rerun).mean())


def _per_seed(truth, block, preds, scores) -> dict:
    _, conf = unit_confusion(block, truth, preds)
    c = pooled_confusion(conf)                                   # (S, 3, 3): rows true 1..3, columns predicted
    d, g = DESTROYED - 1, DAMAGED - 1
    f1_d, macro = f1_scores(c)
    return {"recall_destroyed": (c[:, d, d] / c[:, d].sum(axis=1)).tolist(),
            "precision_destroyed": [float(x[d, d] / x[:, d].sum()) if x[:, d].sum() else 0.0 for x in c],
            "f1_destroyed": f1_d.tolist(), "recall_damaged": (c[:, g, g] / c[:, g].sum(axis=1)).tolist(),
            "macro_f1": macro.tolist(), "called_destroyed": c[:, :, d].sum(axis=1).astype(int).tolist(),
            "auc_destroyed": [auc(s, truth == DESTROYED) for s in scores],
            "ap_destroyed": [average_precision(s, truth == DESTROYED) for s in scores],
            "confusion": c.astype(int).tolist()}


def k4_report(block, truth, preds: dict, scores: dict) -> dict:
    """K1 and K4 per seed, and K4 - K1 with 95 % block-bootstrap intervals: destroyed recall over the blocks that
    hold destroyed buildings, destroyed F1 over every block (the H1 units and resamples).

    block, truth: (N,). preds, scores: condition -> (S, N) labels / destroyed scores, seeds in the same order.
    """
    block, truth = np.asarray(block), np.asarray(truth)
    out = {k: _per_seed(truth, block, np.atleast_2d(preds[k]), np.atleast_2d(scores[k])) for k in CONDITIONS}
    r = difference(unit_counts(block, truth, {k: preds[k] for k in CONDITIONS}), "K4", "K1")
    f = f1_comparison(block, truth, preds["K4"], preds["K1"], n_comparisons=1)
    out["K4_minus_K1"] = {name: {"delta": c.delta, "per_seed": list(c.per_seed), "ci95": [c.lower, c.upper]}
                          for name, c in (("recall_destroyed", r), ("f1_destroyed", f))}
    return out
