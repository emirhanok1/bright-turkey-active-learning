"""Query strategies (EXPERIMENT_PROTOCOL section 5). Every function returns building ids in selection order."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

MATCHED = ("matched_entropy", "matched_kcenter")   # class-matched random controls (protocol section 7)
STRATIFIED = "stratified"                           # random within predicted strata (protocol section 7)
QUERY_ARMS = ("random", "entropy", "kcenter", "hybrid")   # choose through select()
ARMS = QUERY_ARMS + (STRATIFIED,) + MATCHED
CLASSES = (1, 2, 3)                                 # intact, damaged, destroyed


def query_rng(seed: int, round_: int) -> np.random.Generator:
    """Query randomness of one round, derived from the query seed; needs no saved state to resume."""
    return np.random.default_rng([seed, round_])


def matched_rng(seed: int, round_: int, arm: str) -> np.random.Generator:
    """Like query_rng, with one stream per matched arm, so the two controls of a seed draw independently."""
    return np.random.default_rng([seed, round_, 1 + MATCHED.index(arm)])


def reference_arm(arm: str) -> str:
    """The strategy whose class counts a matched arm copies."""
    if arm not in MATCHED:
        raise ValueError(f"{arm!r} is not a matched arm")
    return arm.removeprefix("matched_")


def class_counts(labels: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Buildings of each class in CLASSES among ids; any other label is an error."""
    lab = np.asarray(labels)[np.asarray(ids, dtype=np.int64)]
    if not np.isin(lab, CLASSES).all():
        raise ValueError(f"labels outside {CLASSES}: {sorted(set(lab.tolist()) - set(CLASSES))}")
    return np.array([(lab == c).sum() for c in CLASSES])


def matched_counts(labels: np.ndarray, reference: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """Buildings per class to add so that the labelled set gets the reference set's class counts."""
    need = class_counts(labels, reference) - class_counts(labels, labelled)
    if (need < 0).any():
        raise ValueError(f"the labelled set already has more buildings of some class than the reference: {need}")
    return need


def select_matched(pool_ids: np.ndarray, labels: np.ndarray, labelled: np.ndarray, counts, rng: np.random.Generator) -> np.ndarray:
    """Class-matched random control: counts[k] buildings of class CLASSES[k], drawn uniformly without replacement
    from the unlabelled pool buildings of that class; classes in CLASSES order."""
    pool_ids = np.asarray(pool_ids)
    unl = pool_ids[~np.isin(pool_ids, labelled)]
    lab = np.asarray(labels)[unl]
    return np.concatenate([select_random(unl[lab == c], int(n), rng) for c, n in zip(CLASSES, counts, strict=True)])


@dataclass(frozen=True)
class PoolScores:
    """One pool pass of the current model, for every pool building (aligned arrays)."""
    ids: np.ndarray                      # (N,) building ids
    entropy: np.ndarray                  # (N,) mean pixel entropy
    features: np.ndarray | None = None   # (N, D) L2-normalised building features (k-center only)
    mean: np.ndarray | None = None       # (N, 3) mean damage-class probabilities, for the building prediction
    votes: np.ndarray | None = None      # (N, 3) pixel argmax votes, for the building prediction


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


def select_stratified(candidates: np.ndarray, predicted: np.ndarray, q: int, rng: np.random.Generator) -> np.ndarray:
    """ceil(q/2) uniformly from the candidates predicted damaged or destroyed (all of them if fewer), the rest
    uniformly from those predicted intact. The picks from the damage stratum come first."""
    _check(candidates, q)
    predicted = np.asarray(predicted)
    if predicted.shape != candidates.shape or not np.isin(predicted, CLASSES).all():
        raise ValueError("one predicted damage label (1-3) per candidate")
    high = candidates[predicted >= 2]
    n_high = min(math.ceil(q / 2), len(high))
    return np.concatenate([select_random(high, n_high, rng), select_random(candidates[predicted == 1], q - n_high, rng)])


def select(arm: str, scores: PoolScores | None, pool_ids: np.ndarray, labelled: np.ndarray, q: int,
           seed: int, round_: int, device: str | torch.device = "cpu") -> np.ndarray:
    """Query of one arm in round_ >= 1. scores may be None for the random arm (no pool pass needed)."""
    if arm not in QUERY_ARMS:
        raise ValueError(f"arm must be one of {QUERY_ARMS} (matched arms use select_matched), got {arm!r}")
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
