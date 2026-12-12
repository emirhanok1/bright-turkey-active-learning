"""Counting analysis (EXPERIMENT_PROTOCOL section 7, exploratory; defined 1 Dec, before any result).

How well can the number of destroyed buildings be estimated from a model's predictions f and a small audit sample
whose true labels y an expert checks? Simulated on the test labels: each audit is a random sample, the estimate and
its 95 % interval are compared with the true total.

Designs: D1 simple random sample of n without replacement; D2 two strata by the model's prediction ("destroyed" /
the rest), half of n from the first (all of it if smaller), the rest from the second.
Estimators: E0 the model's raw count sum(f) (no audit); E1 the audit alone (Horvitz-Thompson, stratum weights in D2);
E2 the difference estimator sum(f) + the weighted audit sum of (y - f). Intervals: normal approximation with the
finite-population correction and the stratified variance.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054
DESIGNS = ("D1", "D2")


def allocation(design: str, n: int, sizes: list[int]) -> list[int]:
    """Audit size per stratum. D1: one stratum. D2: n // 2 from the first stratum (all of it if smaller), the rest
    from the second."""
    if design == "D1":
        if len(sizes) != 1 or n > sizes[0]:
            raise ValueError("D1 takes one stratum of at least n buildings")
        return [n]
    if design != "D2" or len(sizes) != 2:
        raise ValueError(f"unknown design {design!r} or not two strata")
    first = min(n // 2, sizes[0])
    if n - first > sizes[1]:
        raise ValueError("the second stratum is smaller than its share of the audit")
    return [first, n - first]


def draw_samples(rng: np.random.Generator, sizes: list[int], takes: list[int], draws: int) -> list[np.ndarray]:
    """Per stratum a (draws, take) matrix of positions within the stratum, each row drawn without replacement."""
    out = []
    for size, take in zip(sizes, takes, strict=True):
        if take > size:
            raise ValueError("cannot take more buildings than a stratum holds")
        out.append(np.stack([rng.choice(size, take, replace=False) for _ in range(draws)])
                   if take else np.empty((draws, 0), dtype=np.int64))
    return out


def stratified_total(values: list[np.ndarray], samples: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Estimated total and standard error per draw: sum_h N_h * mean_h, var = sum_h N_h^2 (1 - n_h / N_h) s_h^2 / n_h.
    A stratum taken whole adds its exact total and no variance; an empty stratum adds nothing."""
    total = np.zeros(samples[0].shape[0])
    var = np.zeros_like(total)
    for v, s in zip(values, samples, strict=True):
        size, take = len(v), s.shape[1]
        if take == 0:
            if size:
                raise ValueError("a non-empty stratum needs audit buildings")
            continue
        x = np.asarray(v, dtype=float)[s]
        total += size * x.mean(axis=1)
        if take < size:
            if take < 2:
                raise ValueError("a sampled stratum needs at least two audit buildings for its variance")
            var += size ** 2 * (1 - take / size) * x.var(axis=1, ddof=1) / take
    return total, np.sqrt(var)


@dataclass(frozen=True)
class Summary:
    bias: float          # mean estimate - true total
    rmse: float
    coverage: float      # share of draws whose 95 % interval holds the true total; NaN for E0 (no interval)
    half_width: float    # mean 95 % interval half-width; NaN for E0


def summarise(total: np.ndarray, se: np.ndarray | None, target: float) -> Summary:
    err = np.asarray(total, dtype=float) - target
    if se is None:
        return Summary(float(err.mean()), float(np.sqrt((err ** 2).mean())), float("nan"), float("nan"))
    hw = Z95 * np.asarray(se, dtype=float)
    return Summary(float(err.mean()), float(np.sqrt((err ** 2).mean())), float((np.abs(err) <= hw).mean()),
                   float(hw.mean()))


def simulate(y, called, prob, design: str, n: int, draws: int, rng: np.random.Generator) -> dict[str, Summary]:
    """One model, design and audit size: E0, E1, E2 with f = called (0/1, the primary f) and E0, E2 with f = prob
    (the mean destroyed probability, secondary), all on the same audits. y: 0/1 truly destroyed."""
    y, called, prob = (np.asarray(a, dtype=float) for a in (y, called, prob))
    if not (y.shape == called.shape == prob.shape) or not np.isin(called, (0, 1)).all():
        raise ValueError("y, called and prob need one value per building; called is 0/1")
    strata = [np.arange(y.size)] if design == "D1" else [np.flatnonzero(called == 1), np.flatnonzero(called == 0)]
    sizes = [len(s) for s in strata]
    samples = draw_samples(rng, sizes, allocation(design, n, sizes), draws)
    target = y.sum()
    out = {"E1": summarise(*stratified_total([y[s] for s in strata], samples), target)}
    for name, f in (("bin", called), ("prob", prob)):
        out[f"E0_{name}"] = summarise(np.full(draws, f.sum()), None, target)
        diff, se = stratified_total([(y - f)[s] for s in strata], samples)
        out[f"E2_{name}"] = summarise(f.sum() + diff, se, target)
    return out
