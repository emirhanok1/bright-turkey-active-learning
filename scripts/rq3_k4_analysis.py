"""RQ3 K4 report (EXPERIMENT_PROTOCOL section 8, 28 Dec note) from the K4 notebook's output and the upper bound's.

Checks every prediction file against its saved confusion matrix and the K1 re-run against the saved K1 (at most
0.1 % of the buildings may change label per seed; otherwise nothing is reported). K1 is the saved upper bound.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/rq3_k4_analysis.py --k4-root <p4_rq3_k4 folder> [--out outputs/rq3_k4/report.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.predictions import KEY, read_checked, vote_aggregator  # noqa: E402
from bright_al.rq3 import CONDITIONS, MAX_CHANGED, changed_share, k4_report  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.upper_bound import EPOCHS, FULL, SEEDS  # noqa: E402

UB = Path("outputs/p1_upper_bound/session3/p1_upper_bound")


def aligned(keys, df, what: str):
    out = keys.merge(df, on=KEY, how="left")
    if out.pred.isna().any():
        raise ValueError(f"{what}: test buildings differ from the saved K1")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k4-root", required=True, type=Path)
    ap.add_argument("--ub-root", default=UB, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    agg = vote_aggregator(sorted((a.ub_root / "configs").glob("*.yaml")))
    keys = truth = None
    preds, scores, changed = {k: [] for k in CONDITIONS}, {k: [] for k in CONDITIONS}, {}
    for s in SEEDS:
        run = a.ub_root / "runs" / f"p1_upper_bound_s{s}" / FULL
        saved = read_checked(run / f"test_buildings_r{EPOCHS}.csv", run / f"result_r{EPOCHS}.json", agg)
        if keys is None:
            keys, truth = saved[KEY], saved.label.to_numpy()
        saved = aligned(keys, saved, f"seed {s} saved K1")
        got = {k: aligned(keys, read_checked(a.k4_root / f"{k}_s{s}_test_buildings.csv", a.k4_root / f"{k}_s{s}.json",
                                             agg), f"seed {s} {k}") for k in CONDITIONS}
        changed[s] = changed_share(saved.pred.to_numpy(), got["K1"].pred.to_numpy())
        print(f"seed {s}: K1 re-run changed {100 * changed[s]:.3f} % of {len(keys)} test buildings")
        if changed[s] > MAX_CHANGED:
            raise SystemExit(f"K1 check failed for seed {s} (> {100 * MAX_CHANGED} %): K4 is not reported")
        for k, df in (("K1", saved), ("K4", got["K4"])):
            preds[k].append(df.pred.to_numpy().astype(int))
            scores[k].append(df.p_destroyed.to_numpy())

    manifest = SplitManifest.load(a.manifest)
    block = np.array([manifest[t].block for t in keys.tile])
    report = {"seeds": list(SEEDS), "n_test": int(truth.size), "n_destroyed": int((truth == 3).sum()),
              "k1_rerun_changed_share": changed,
              **k4_report(block, truth, {k: np.stack(v) for k, v in preds.items()},
                          {k: np.stack(v) for k, v in scores.items()})}
    for k in CONDITIONS:
        m = report[k]
        print(f"{k}: " + "  ".join(f"{name} {100 * np.mean(m[name]):.1f} {[round(100 * x, 1) for x in m[name]]}"
                                   for name in ("recall_destroyed", "precision_destroyed", "f1_destroyed",
                                                "recall_damaged", "macro_f1"))
              + f"  AUC {np.mean(m['auc_destroyed']):.3f}  AP {np.mean(m['ap_destroyed']):.3f}"
              + f"  called destroyed {m['called_destroyed']}")
    for name, d in report["K4_minus_K1"].items():
        print(f"K4 - K1 {name}: {100 * d['delta']:+.1f} pts, 95 % CI [{100 * d['ci95'][0]:+.1f}; "
              f"{100 * d['ci95'][1]:+.1f}], per seed {[round(100 * x, 1) for x in d['per_seed']]}")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
