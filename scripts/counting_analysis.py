"""Counting analysis (EXPERIMENT_PROTOCOL section 7, exploratory; defined in d5f0c13 before any result).

Models: the zero-shot model, the upper bound (3 seeds, epoch 3) and the three P3 core arms at 5 % (3 seeds each);
every prediction file is checked against its saved confusion matrix and aligned on one building order. For each
model, seed, design (D1, D2) and audit size n: 2,000 simulated audits of the test buildings; per settlement the same
with n in {100, 250}. Writes every row (per seed) and the seed means.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/counting_analysis.py --core-roots <root> [<root> ...] --upper-root <root> [--out outputs/counting]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_decision import load  # noqa: E402
from bright_al.counting import DESIGNS, simulate  # noqa: E402
from bright_al.predictions import KEY, last_round, vote_aggregator, zero_shot  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402

DESTROYED, DRAWS, SEED = 3, 2000, 0
SIZES_ALL, SIZES_CITY = (100, 250, 500, 1000), (100, 250)
UPPER_EPOCH = 3


def aligned(df: pd.DataFrame, keys: pd.DataFrame, truth: np.ndarray, name: str) -> pd.DataFrame:
    out = keys.merge(df, on=KEY, how="left")
    if out.pred.isna().any() or not np.array_equal(out.label.to_numpy(), truth):
        raise ValueError(f"{name}: test buildings differ from the core runs")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--upper-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--out", default=Path("outputs/counting"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()

    _, seeds, keys, truth, P, SCORE, _ = load(a.core_roots)
    agg = vote_aggregator([p for r in (*a.core_roots, a.upper_root) for p in (r / "configs").glob("*.yaml")])
    models = {"zero_shot": [], "upper_bound": [], **{arm: [] for arm in P}}
    zs = aligned(zero_shot(a.upper_root, agg), keys, truth, "zero-shot")
    models["zero_shot"].append((zs.pred.to_numpy(), zs.p_destroyed.to_numpy()))
    for s in seeds:
        run = a.upper_root / "runs" / f"p1_upper_bound_s{s}" / "full"
        last = max(int(p.stem.split("_r")[1]) for p in run.glob("result_r*.json"))
        if last != UPPER_EPOCH:
            raise ValueError(f"{run}: the upper bound is epoch {UPPER_EPOCH}, the folder ends at {last}")
        ub = aligned(last_round(run, agg), keys, truth, f"upper bound s{s}")
        models["upper_bound"].append((ub.pred.to_numpy(), ub.p_destroyed.to_numpy()))
    for arm in P:
        models[arm] = [(P[arm][i], SCORE[arm][i]) for i in range(len(seeds))]

    manifest = SplitManifest.load(a.manifest)
    city = np.array([manifest[t].city for t in keys.tile])
    scopes = [("all", np.ones(truth.size, bool), SIZES_ALL)] + [(c, city == c, SIZES_CITY) for c in sorted(set(city))]
    y = (truth == DESTROYED).astype(int)
    rows = []
    for i_scope, (scope, mask, sizes) in enumerate(scopes):
        for i_model, (model, runs) in enumerate(models.items()):
            for i_seed, (pred, prob) in enumerate(runs):
                called = (pred == DESTROYED).astype(int)
                for i_design, design in enumerate(DESIGNS):
                    for n in sizes:
                        rng = np.random.default_rng([SEED, i_scope, i_model, i_seed, i_design, n])
                        res = simulate(y[mask], called[mask], prob[mask], design, n, DRAWS, rng)
                        for est, s in res.items():
                            rows.append({"scope": scope, "model": model, "seed": i_seed, "design": design, "n": n,
                                         "estimator": est, "target": int(y[mask].sum()), "n_buildings": int(mask.sum()),
                                         "model_calls": int(called[mask].sum()), "bias": s.bias, "rmse": s.rmse,
                                         "coverage": s.coverage, "half_width": s.half_width})
    frame = pd.DataFrame(rows)
    mean = frame.groupby(["scope", "model", "design", "n", "estimator"], sort=False).agg(
        target=("target", "first"), n_buildings=("n_buildings", "first"), model_calls=("model_calls", "mean"),
        seeds=("seed", "nunique"), bias=("bias", "mean"), rmse=("rmse", "mean"), coverage=("coverage", "mean"),
        half_width=("half_width", "mean")).reset_index()
    a.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out / "counting_per_seed.csv", index=False)
    mean.to_csv(a.out / "counting.csv", index=False)
    print(f"{len(frame)} rows, {DRAWS} audits each, {time.time() - t0:.0f} s; wrote {a.out}")
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(mean[mean.scope == "all"].drop(columns=["scope", "n_buildings"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
