"""P3 core experiment (EXPERIMENT_PROTOCOL sections 5 and 6): three arms of one seed, budgets 1 % to 5 %.

Round 0 is trained once by its own process; each arm then runs as a separate process in the same run directory,
so the session runner can spread the arms over the two GPUs. Arms only read round 0 and write their own folder.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import RunConfig
from .noto import FROZEN
from .training import round_samples

EXPERIMENT = "p3_core"
CORE_ARMS = ("random", "entropy", "kcenter")
T1_MAX_INITIAL_DESTROYED = 5        # T1: at most 5 destroyed buildings in the initial set of a seed


def p3_config(seed: int, paths: dict, class_weights, workers: int = 2, arms=CORE_ARMS) -> dict:
    """One seed of the core experiment as a YAML-ready dict: the frozen P1 settings, budgets 1-5 % of the pool."""
    cfg = {"experiment": EXPERIMENT, "seed": seed, "arms": list(arms), **FROZEN, "class_weights": list(class_weights),
           "budgets_pct": [1, 2, 3, 4, 5], "workers": workers, "paths": dict(paths)}
    RunConfig.from_dict(cfg)
    return cfg


def arm_cost(run_dir: str | Path, arm: str, budgets: list[int], epochs: int, batch: int = 4) -> int:
    """Training samples of the rounds (1..) of an arm that have no result file yet: the balance key, 0 when done."""
    d = Path(run_dir) / arm
    return sum(round_samples(n, epochs, batch=batch) for r, n in enumerate(budgets) if r
               and not (d / f"result_r{r}.json").exists())


def curve(run_dir: str | Path, arm: str, rounds: int = 5, key: str = "recall_destroyed") -> list[float]:
    """One arm's metric per round, round 0 taken from the shared folder (the 1 % to 5 % curve)."""
    d = Path(run_dir)
    return [json.loads((d / ("shared" if r == 0 else arm) / f"result_r{r}.json").read_text(encoding="utf-8"))[key]
            for r in range(rounds)]


def aulc(values) -> float:
    """Area under a curve over equally spaced budgets (trapezoid), divided by the span: in recall units (protocol 7)."""
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        raise ValueError("need at least two budgets")
    return float((v[1:] + v[:-1]).sum() / 2 / (v.size - 1))


def cold_start(frame: pd.DataFrame) -> pd.DataFrame:
    """Per seed: destroyed buildings in the initial set (T1) and those picked by the entropy and random arms in
    queries 1 and 2 (T2). Uses only pool labels opened by the queries, never test labels."""
    rows = []
    for seed, g in frame.groupby("seed"):
        r0 = g[(g.arm == "shared") & (g["round"] == 0)]
        q = g[g["round"].isin([1, 2])].groupby("arm").query_destroyed.sum()
        initial = int(r0.destroyed_in_labelled.iloc[0]) if len(r0) else None
        rows.append({"seed": seed, "initial_destroyed": initial,
                     "t1": initial is not None and initial <= T1_MAX_INITIAL_DESTROYED,
                     "entropy_q12_destroyed": q.get("entropy"), "random_q12_destroyed": q.get("random"),
                     "entropy_below_random": (q.get("entropy") is not None and q.get("random") is not None
                                              and q["entropy"] < q["random"])})
    out = pd.DataFrame(rows)
    out.attrs["t2"] = int(out.entropy_below_random.sum()) >= 2          # T2 needs at least two of the three seeds
    return out
