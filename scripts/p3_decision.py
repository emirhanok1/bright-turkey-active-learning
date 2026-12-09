"""H1 decision and the P3 reports (ROADMAP section 6, EXPERIMENT_PROTOCOL section 7) from the saved runs.

Reads every runs/p3_core_s<seed>/ folder under the given roots (read only). Before reporting it checks every final
prediction file against its saved confusion matrix and that all seeds ran with the same frozen settings. Reports:
  - H1 per strategy on 3 x 3 test blocks (the decision) and 2 x 2 super-blocks (sensitivity);
  - the seed spread of the difference; secondary metrics with 95 % intervals over all 34 test blocks;
  - AULC and the per-seed curves; the cold-start signals T1 and T2;
  - exploratory: destroyed recall per distance band and per neighbourhood stratum.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/p3_decision.py --roots <root> [<root> ...] [--out outputs/p3_core/decision.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.neighbourhood import STRATA, strata  # noqa: E402
from bright_al.p3 import CORE_ARMS, aulc, cold_start, curve  # noqa: E402
from bright_al.predictions import KEY, read_checked, vote_aggregator  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.stats import (auc, average_precision, bootstrap_weights, f1_scores, h1, pooled_confusion,  # noqa: E402
                             super_block, unit_confusion)

STRATEGIES, LAST, DESTROYED = ("entropy", "kcenter"), 4, 3
FROZEN_FIELDS = ("epochs", "rho", "lr", "background", "aggregation", "loss_weighted", "manifest_sha256",
                 "bright_commit", "n_labelled", "train_samples")


def load(roots: list[Path], pattern: str = "p3_core_s*", arms=CORE_ARMS, base=None):
    """Seed -> run folder, the shared vote, and per arm the (S, N) final labels aligned on one building order;
    base = (keys, truth) of an earlier load aligns these runs to its order."""
    runs = {}
    for root in roots:
        for d in sorted((root / "runs").glob(pattern)):
            seed = json.loads((d / "shared" / "result_r0.json").read_text(encoding="utf-8"))["seed"]
            if seed in runs:
                raise ValueError(f"seed {seed} appears twice: {runs[seed]} and {d}")
            runs[seed] = d
    agg = vote_aggregator([p for root in roots for p in (root / "configs").glob("*.yaml")])
    (keys, truth), seeds, results = base or (None, None), sorted(runs), {}
    preds, scores = {a: [] for a in arms}, {a: [] for a in arms}
    for s in seeds:
        for arm in arms:
            res = runs[s] / arm / f"result_r{LAST}.json"
            df = read_checked(runs[s] / arm / f"test_buildings_r{LAST}.csv", res, agg)
            if keys is None:
                keys, truth = df[KEY], df.label.to_numpy()
            df = keys.merge(df, on=KEY, how="left")
            if df.pred.isna().any() or not np.array_equal(df.label.to_numpy(), truth):
                raise ValueError(f"seed {s} {arm}: test buildings differ from the first run")
            preds[arm].append(df.pred.to_numpy().astype(int))
            scores[arm].append(df.p_destroyed.to_numpy())
            results[(s, arm)] = json.loads(res.read_text(encoding="utf-8"))
    for field in FROZEN_FIELDS:
        values = {r.get(field) for r in results.values()}
        if len(values) != 1:
            raise ValueError(f"runs differ in {field}: {values}")
    return (runs, seeds, keys, truth, {a: np.stack(v) for a, v in preds.items()},
            {a: np.stack(v) for a, v in scores.items()}, results)


def interval(values: np.ndarray, level: float = 0.95) -> list[float]:
    tail = (1 - level) / 2 * 100
    return [float(x) for x in np.percentile(values, [tail, 100 - tail])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--bands", default="splits/test_distance_bands.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    runs, seeds, keys, truth, P, SCORE, results = load(a.roots)
    manifest = SplitManifest.load(a.manifest)
    block = np.array([manifest[t].block for t in keys.tile])
    report = {"seeds": seeds, "git_commit": {s: results[(s, "random")]["git_commit"] for s in seeds},
              "n_test": int(truth.size), "n_destroyed": int((truth == DESTROYED).sum())}
    print(f"seeds {seeds}; commits {report['git_commit']}; {report['n_test']} test buildings, {report['n_destroyed']} destroyed")

    # H1: decision on 3 x 3 blocks, 2 x 2 super-blocks as the sensitivity analysis
    report["h1"] = {}
    for name, unit in (("blocks_3x3", block), ("super_blocks_2x2", np.array([super_block(b) for b in block]))):
        for arm in STRATEGIES:
            r = h1(unit, truth, P, arm)
            d = np.array(r.recall.per_seed)
            row = {"delta": r.recall.delta, "lower": r.recall.lower, "upper": r.recall.upper, "level": r.recall.level,
                   "per_seed": list(r.recall.per_seed), "sd": float(d.std(ddof=1)) if d.size > 1 else None,
                   "min": float(d.min()), "max": float(d.max()), "a_and_b": r.recall.supported,
                   "precision_arm": list(r.precision.arm), "precision_random": list(r.precision.baseline),
                   "precision_gap": r.precision.gap, "c": r.precision.passed, "supported": r.supported}
            report["h1"][f"{name}/{arm}"] = row
            print(f"H1 {name:17s} {arm:8s} delta {100 * row['delta']:+5.1f} pts  {100 * row['level']:.1f}% CI "
                  f"[{100 * row['lower']:+5.1f}, {100 * row['upper']:+5.1f}]  per seed {[round(100 * float(x), 1) for x in d]}  "
                  f"(a)+(b) {row['a_and_b']}  (c) gap {100 * row['precision_gap']:+.1f} {row['c']}  -> "
                  f"{'SUPPORTED' if row['supported'] else 'not supported'}")

    # secondary metrics: seed mean +- sd, and 95 % intervals over all 34 blocks for destroyed F1 and macro F1
    report["metrics"] = {}
    units, _ = unit_confusion(block, truth, P["random"])
    w = bootstrap_weights(len(units))
    for arm in CORE_ARMS:
        _, conf = unit_confusion(block, truth, P[arm])
        f1_d, macro = f1_scores(pooled_confusion(conf))
        for s, (fd, fm) in enumerate(zip(f1_d, macro)):          # the decision code and the training code agree
            saved = results[(seeds[s], arm)]
            assert abs(fd - saved["f1_destroyed"]) < 1e-9 and abs(fm - saved["macro_f1"]) < 1e-9, (arm, seeds[s])
        bf1, bmac = (x.mean(axis=1) for x in f1_scores(pooled_confusion(conf, w)))
        m = {k: [results[(s, arm)][k] for s in seeds] for k in
             ("recall_destroyed", "precision_destroyed", "f1_destroyed", "recall_damaged", "macro_f1", "miou_test")}
        m["f1_destroyed_ci95"], m["macro_f1_ci95"] = interval(bf1), interval(bmac)
        # threshold-free ranking of destroyed buildings (added 1 Dec, before seeds 1-2 were seen): a recall gain that
        # comes with a higher AUC / AP is not only a shift of the decision threshold
        m["auc_destroyed"] = [auc(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["ap_destroyed"] = [average_precision(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["destroyed_in_labelled"] = [results[(s, arm)]["destroyed_in_labelled"] for s in seeds]
        m["curve"] = {s: curve(runs[s], arm) for s in seeds}
        m["aulc"] = {s: aulc(m["curve"][s]) for s in seeds}
        report["metrics"][arm] = m
        print(f"{arm:8s} recall {np.mean(m['recall_destroyed']):.3f}  precision {np.mean(m['precision_destroyed']):.3f}  "
              f"F1 {np.mean(m['f1_destroyed']):.3f} {np.round(m['f1_destroyed_ci95'], 3).tolist()}  "
              f"macro F1 {np.mean(m['macro_f1']):.3f} {np.round(m['macro_f1_ci95'], 3).tolist()}  "
              f"AULC {np.mean(list(m['aulc'].values())):.3f}  AUC {np.mean(m['auc_destroyed']):.3f}  "
              f"AP {np.mean(m['ap_destroyed']):.3f}  labelled destroyed {np.mean(m['destroyed_in_labelled']):.0f}")
        for i, s in enumerate(seeds):
            print(f"    seed {s}: curve {[round(x, 3) for x in m['curve'][s]]}  AULC {m['aulc'][s]:.3f}  "
                  f"AUC {m['auc_destroyed'][i]:.3f}  AP {m['ap_destroyed'][i]:.3f}  "
                  f"labelled destroyed {m['destroyed_in_labelled'][i]}")
    for arm in STRATEGIES:                                         # ranking differences, per seed and mean
        d_auc = np.subtract(report["metrics"][arm]["auc_destroyed"], report["metrics"]["random"]["auc_destroyed"])
        d_ap = np.subtract(report["metrics"][arm]["ap_destroyed"], report["metrics"]["random"]["ap_destroyed"])
        report["metrics"][arm]["delta_auc_vs_random"], report["metrics"][arm]["delta_ap_vs_random"] = list(d_auc), list(d_ap)
        print(f"{arm:8s} vs random: AUC {np.round(d_auc, 3).tolist()} (mean {d_auc.mean():+.3f})  "
              f"AP {np.round(d_ap, 3).tolist()} (mean {d_ap.mean():+.3f})")

    # cold-start signals from the query records (pool labels only)
    frame = pd.DataFrame([json.loads(p.read_text(encoding="utf-8")) for s in seeds
                          for p in runs[s].glob("*/result_r*.json")])
    signals = cold_start(frame)
    report["cold_start"] = {"per_seed": signals.to_dict(orient="records"), "t2": bool(signals.attrs["t2"])}
    print(signals.to_string(index=False), "| T2:", signals.attrs["t2"])

    # exploratory: destroyed recall per distance band, neighbourhood stratum and footprint size (seeds pooled)
    bands = keys.merge(pd.read_csv(a.bands), on=KEY, how="left").band.to_numpy()
    blds = pd.read_csv(a.buildings)
    idx = blds.reset_index().merge(keys, on=KEY, how="right")["index"].to_numpy()
    stratum = strata(blds[["x", "y"]].to_numpy(), blds.label.to_numpy(), idx, 30.0)
    area = blds.area_m2.to_numpy()[idx]
    edges = np.quantile(area, [0.25, 0.5, 0.75])               # quartiles of every test building: no labels used
    names = [f"Q1 <{edges[0]:.0f} m2", f"Q2 {edges[0]:.0f}-{edges[1]:.0f}", f"Q3 {edges[1]:.0f}-{edges[2]:.0f}",
             f"Q4 >={edges[2]:.0f} m2"]
    size = np.array(names)[np.searchsorted(edges, area, side="right")]
    report["exploratory"] = {}
    for name, groups, order in (("distance_band", bands, sorted(set(bands))), ("neighbourhood_30m", stratum, STRATA),
                                ("size_quartile", size, names)):
        rows = {}
        for g in order:
            sel = (groups == g) & (truth == DESTROYED)
            if sel.any():
                rows[g] = {"n_destroyed": int(sel.sum()),
                           **{arm: float((P[arm][:, sel] == DESTROYED).mean()) for arm in CORE_ARMS}}
        report["exploratory"][name] = rows
        print(f"\n{name}: destroyed recall per group (seeds pooled)")
        print(pd.DataFrame(rows).T.round(3).to_string())

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
