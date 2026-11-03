"""Query strategies (EXPERIMENT_PROTOCOL section 5). Every function returns building ids in selection order."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

ARMS = ("random", "entropy", "kcenter", "hybrid")


def query_rng(seed: int, round_: int) -> np.random.Generator:
    """Query randomness of one round, derived from the query seed; needs no saved state to resume."""
    return np.random.default_rng([seed, round_])


@dataclass(frozen=True)
class PoolScores:
    """One pool pass of the current model, for every pool building (aligned arrays)."""
    ids: np.ndarray                      # (N,) building ids
    entropy: np.ndarray                  # (N,) mean pixel entropy
    features: np.ndarray | None = None   # (N, D) L2-normalised building features (k-center only)


def initial_set(pool_ids: np.ndarray, n: int, seed: int) -> np.ndarray:
    """Round-0 labelled set, shared by every arm of a seed."""
    return select_random(np.asarray(pool_ids), n, query_rng(seed, 0))


def select_random(candidates: np.ndarray, q: int, rng: np.random.Generator) -> np.ndarray:
    _check(candidates, q)
    return rng.choice(candidates, size=q, replace=False)


def select_entropy(candidates: np.ndarray, entropy: np.ndarray, q: int) -> np.ndarray:
    """Highest mean entropy first; ties by building id."""
    _check(candidates, q)
    order = np.lexsort((candidates, -np.asarray(entropy, dtype=float)))
    return candidates[order[:q]]


def select_kcenter(candidates: np.ndarray, cand_features: np.ndarray, center_features: np.ndarray, q: int,
                   device: str | torch.device = "cpu", chunk: int = 4096) -> np.ndarray:
    """Greedy k-center (Sener and Savarese 2018, Algorithm 1): repeatedly take the candidate farthest from the
    current centres, which start as all labelled buildings. Euclidean distance; ties to the lower position."""
    _check(candidates, q)
    x = torch.as_tensor(cand_features, dtype=torch.float32, device=device)
    c = torch.as_tensor(center_features, dtype=torch.float32, device=device)
    min_d = torch.full((len(x),), float("inf"), device=device)
    for start in range(0, len(c), chunk):  # nearest labelled centre, chunked to bound memory
        block = c[start:start + chunk]
        for i in range(0, len(x), chunk):
            min_d[i:i + chunk] = torch.minimum(min_d[i:i + chunk], torch.cdist(x[i:i + chunk], block).min(dim=1).values)
    picked = []
    for _ in range(q):
        j = int(torch.argmax(min_d))
        picked.append(j)
        min_d = torch.minimum(min_d, torch.linalg.vector_norm(x - x[j], dim=1))
        min_d[j] = -1.0  # never pick twice
    return candidates[np.array(picked, dtype=np.int64)]


def select_hybrid(candidates: np.ndarray, entropy: np.ndarray, q: int, rng: np.random.Generator) -> np.ndarray:
    """ceil(q/2) by entropy, the rest uniformly from the remaining candidates."""
    _check(candidates, q)
    top = select_entropy(candidates, entropy, math.ceil(q / 2))
    rest = candidates[~np.isin(candidates, top)]
    return np.concatenate([top, select_random(rest, q - len(top), rng)])


def select(arm: str, scores: PoolScores | None, pool_ids: np.ndarray, labelled: np.ndarray, q: int,
           seed: int, round_: int, device: str | torch.device = "cpu") -> np.ndarray:
    """Query of one arm in round_ >= 1. scores may be None for the random arm (no pool pass needed)."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    pool_ids, labelled = np.asarray(pool_ids), np.asarray(labelled)
    if arm == "random":
        return select_random(pool_ids[~np.isin(pool_ids, labelled)], q, query_rng(seed, round_))
    if scores is None:
        raise ValueError(f"{arm} needs pool scores")
    if not np.isin(labelled, scores.ids).all():
        raise ValueError("pool scores do not cover every labelled building")
    unl = ~np.isin(scores.ids, labelled)
    if arm == "entropy":
        return select_entropy(scores.ids[unl], scores.entropy[unl], q)
    if arm == "hybrid":
        return select_hybrid(scores.ids[unl], scores.entropy[unl], q, query_rng(seed, round_))
    if scores.features is None:
        raise ValueError("kcenter needs pool features")
    return select_kcenter(scores.ids[unl], scores.features[unl], scores.features[~unl], q, device)


def _check(candidates: np.ndarray, q: int) -> None:
    if q < 0 or q > len(candidates):
        raise ValueError(f"cannot select {q} of {len(candidates)} candidates")
