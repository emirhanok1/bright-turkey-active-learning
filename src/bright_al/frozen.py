"""Frozen-feature test (EXPERIMENT_PROTOCOL section 4): do the unseen model's building features separate damage?"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .buildings import BuildingIndex
from .metrics import BuildingConfusion, class_auc, recall_at_share
from .models import FEATURE_CHANNELS
from .noto import DECISION_ROUND, NOTO_BUDGETS, PROXY_SEEDS
from .pool_pass import pool_pass
from .selection import initial_set, select
from .splits import POOL, TEST
from .tiles import TileStore

AUC_THRESHOLD = 0.70
PRIMARY_C, SENSITIVITY_C = 1.0, (0.01, 0.1, 10.0)


def building_features(model: torch.nn.Module, store: TileStore, index: BuildingIndex, device: torch.device,
                      workers: int = 2) -> np.ndarray:
    """(N, D) features of every pool and test building, by building id; fp32 like evaluation."""
    out = np.full((len(index), FEATURE_CHANNELS), np.nan, dtype=np.float32)
    for split in (POOL, TEST):
        scores = pool_pass(model, store, index, device, features=True, amp=False, workers=workers, split=split)
        out[scores.ids] = scores.features
    if not np.isfinite(out).all():
        raise RuntimeError("a building has no finite feature")
    return out


def labelled_rounds(pool_ids: np.ndarray, seed: int, budgets=NOTO_BUDGETS) -> list[np.ndarray]:
    """The random arm's labelled sets of a seed, built with the loop's own selection calls."""
    sets = [initial_set(pool_ids, budgets[0], seed)]
    for r in range(1, len(budgets)):
        query = select("random", None, pool_ids, sets[-1], budgets[r] - budgets[r - 1], seed, r)
        sets.append(np.concatenate([sets[-1], query]))
    return sets


def damage_probabilities(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, c: float = PRIMARY_C) -> np.ndarray:
    """(N, 3) probabilities of labels 1..3: balanced logistic regression on standardised features."""
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
    clf.fit(train_x, train_y)
    probs = np.zeros((len(test_x), 3))
    probs[:, clf.classes_ - 1] = clf.predict_proba(test_x)
    return probs


def scores(truth: np.ndarray, probs: np.ndarray, share: float) -> dict:
    """Decision metric, supporting metrics and the argmax decision on one set of buildings."""
    bc = BuildingConfusion()
    bc.update(truth, probs.argmax(axis=1) + 1)
    summary = bc.summary()
    return {"auc_destroyed": class_auc(truth, probs[:, 2]), "auc_damaged": class_auc(truth, probs[:, 1], label=2),
            "recall_at_share": recall_at_share(truth, probs[:, 2], share),
            **{k: summary[k] for k in ("recall_destroyed", "recall_damaged", "precision_destroyed", "macro_f1")}}


def frozen_table(index: BuildingIndex, features: np.ndarray, seeds=PROXY_SEEDS, budgets=NOTO_BUDGETS) -> pd.DataFrame:
    """Test scores per seed, round and C, plus a shuffled-label control at the last round."""
    labels = index.frame["label"].to_numpy()
    pool, test = index.ids(POOL), index.ids(TEST)
    share = float((labels[pool] == 3).mean())

    def row(seed, r, n, c, control, y, x):
        probs = damage_probabilities(x, y, features[test], c)
        return {"seed": seed, "round": r, "n_labelled": n, "c": c, "control": control,
                "train_auc_destroyed": class_auc(y, damage_probabilities(x, y, x, c)[:, 2]),
                **scores(labels[test], probs, share)}

    rows = []
    for seed in seeds:
        rounds = labelled_rounds(pool, seed, budgets)
        for r, ids in enumerate(rounds):
            for c in (PRIMARY_C, *SENSITIVITY_C):
                rows.append(row(seed, r, len(ids), c, False, labels[ids], features[ids]))
        ids = rounds[-1]
        shuffled = np.random.default_rng([seed, 99]).permutation(labels[ids])
        rows.append(row(seed, len(rounds) - 1, len(ids), PRIMARY_C, True, shuffled, features[ids]))
    return pd.DataFrame(rows)


def decide_frozen(table: pd.DataFrame, seeds=PROXY_SEEDS, threshold: float = AUC_THRESHOLD) -> dict:
    """Protocol rule: mean destroyed AUC at the third round, C = 1, real labels, against the threshold."""
    sub = table[(table["round"] == DECISION_ROUND) & (table["c"] == PRIMARY_C) & ~table["control"]]
    if sorted(sub["seed"]) != sorted(seeds):
        raise ValueError(f"need exactly seeds {tuple(seeds)}, got {sorted(sub['seed'])}")
    mean = float(sub["auc_destroyed"].mean())
    return {"mean_auc_destroyed": mean, "threshold": threshold, "features_separate": mean >= threshold - 1e-9}
