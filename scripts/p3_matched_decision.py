"""Class-composition control (EXPERIMENT_PROTOCOL section 7, written before the matched runs) from the saved runs.

Reads the P3 core runs (runs/p3_core_s<seed>/) and the matched runs (runs/p3_matched_s<seed>/), read only. Checks
first: every final prediction file against its saved confusion matrix, the same frozen settings and seeds, the same
round 0, and in every round the same intact / damaged / destroyed counts as the strategy it copies. Reports:
  - the decision on delta_selection = A - R(A) per strategy A: Bonferroni 97.5 % block bootstrap over the 23 test
    blocks with destroyed buildings, (a) lower bound > 0 and (b) positive in every seed; 2 x 2 super-blocks as
    sensitivity;
  - delta_composition = R(A) - random with the same interval (no decision); A - random equals their sum;
  - precision, F1, macro F1, AUC, AP and AULC per arm and the A - R(A) differences; distinct labelled tiles.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/p3_matched_decision.py --core-roots <root> [<root> ...] --matched-root <root>
         [--out outputs/p3_matched/decision.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_decision import FROZEN_FIELDS, load  # noqa: E402
from bright_al.p3 import CORE_ARMS, aulc, curve  # noqa: E402
from bright_al.selection import MATCHED, class_counts, reference_arm  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.stats import auc, average_precision, h1_recall, super_block, unit_counts  # noqa: E402

LAST, DESTROYED, N_POOL, N_TEST = 4, 3, 84_668, 26_326
KEYS = ("recall_destroyed", "precision_destroyed", "f1_destroyed", "macro_f1")


def building_index(manifest: SplitManifest, buildings_csv: Path) -> pd.DataFrame:
    """The runs' building index rebuilt from the F1 building table: usable buildings sorted by (tile, ann_id), the row
    position being the building id. main() checks it against every saved destroyed count before using it."""
    b = pd.read_csv(buildings_csv, dtype={"tile": str})
    b = b[[t in manifest and manifest[t].usable(a) for t, a in zip(b.tile, b.ann_id)]]
    b = b.assign(split=[manifest[t].split for t in b.tile]).sort_values(["tile", "ann_id"], kind="stable")
    b = b.reset_index(drop=True)
    if ((b.split == "pool").sum(), (b.split == "test").sum()) != (N_POOL, N_TEST):
        raise ValueError("the rebuilt index does not have the split's pool and test sizes")
    return b


def verdict(c) -> str:
    """The protocol's wording for delta_selection."""
    if c.supported:
        return "not only class composition"
    if c.upper < 0:
        return "within-class selection worse than random"
    return "explained by class composition; selection effect not shown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--matched-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    core, seeds, keys, truth, P, SCORE, results = load(a.core_roots)
    mruns, mseeds, _, _, MP, MSCORE, mresults = load([a.matched_root], "p3_matched_s*", MATCHED, base=(keys, truth))
    if mseeds != seeds:
        raise ValueError(f"matched seeds {mseeds} differ from the core seeds {seeds}")
    P, SCORE, results = {**P, **MP}, {**SCORE, **MSCORE}, {**results, **mresults}
    runs = {(s, arm): (mruns if arm in MATCHED else core)[s] for s in seeds for arm in CORE_ARMS + MATCHED}
    for field in FROZEN_FIELDS:
        values = {r.get(field) for r in results.values()}
        if len(values) != 1:
            raise ValueError(f"core and matched runs differ in {field}: {values}")

    # same round 0; per round the copied class counts; the rebuilt index must reproduce every saved destroyed count
    manifest = SplitManifest.load(a.manifest)
    index = building_index(manifest, a.buildings)
    labels, tiles = index.label.to_numpy(), index.tile.to_numpy()
    for s in seeds:
        for name in ("result_r0.json", "labelled_r0.npy"):
            if (core[s] / "shared" / name).read_bytes() != (mruns[s] / "shared" / name).read_bytes():
                raise ValueError(f"seed {s}: round 0 ({name}) is not the core run's")
        for arm in CORE_ARMS + MATCHED:
            for r in range(1, LAST + 1):
                lab = np.load(runs[(s, arm)] / arm / f"labelled_r{r}.npy")
                saved = json.loads((runs[(s, arm)] / arm / f"result_r{r}.json").read_text(encoding="utf-8"))
                if saved["destroyed_in_labelled"] != class_counts(labels, lab)[2]:
                    raise ValueError(f"seed {s} {arm} round {r}: the rebuilt index disagrees with the run")
                if arm in MATCHED:
                    ref = np.load(core[s] / reference_arm(arm) / f"labelled_r{r}.npy")
                    if not np.array_equal(class_counts(labels, lab), class_counts(labels, ref)):
                        raise ValueError(f"seed {s} {arm} round {r}: class counts differ from {reference_arm(arm)}")
    print(f"seeds {seeds}; core commits {sorted({results[(s, 'random')]['git_commit'] for s in seeds})}, matched commits "
          f"{sorted({results[(s, m)]['git_commit'] for s in seeds for m in MATCHED})}; checks passed: round 0, class "
          f"counts in all {len(seeds) * len(MATCHED) * LAST} matched rounds, frozen settings")

    report = {"seeds": seeds, "n_test": int(truth.size), "n_destroyed": int((truth == DESTROYED).sum()),
              "selection": {}, "composition": {}, "metrics": {}}
    block = np.array([manifest[t].block for t in keys.tile])
    for name, unit in (("blocks_3x3", block), ("super_blocks_2x2", np.array([super_block(b) for b in block]))):
        for arm in ("entropy", "kcenter"):
            matched = f"matched_{arm}"
            counts = unit_counts(unit, truth, {k: P[k] for k in (arm, matched, "random")})
            for kind, (x, y) in (("selection", (arm, matched)), ("composition", (matched, "random"))):
                c = h1_recall(counts, x, y, n_comparisons=2)
                row = {"delta": c.delta, "lower": c.lower, "upper": c.upper, "level": c.level, "per_seed": list(c.per_seed),
                       "a": c.lower > 0, "b": all(d > 0 for d in c.per_seed)}
                if kind == "selection":
                    row["verdict"] = verdict(c)
                report[kind][f"{name}/{arm}"] = row
                print(f"{kind:11s} {name:16s} {x:15s} - {y:15s} {100 * c.delta:+5.1f} pts  {100 * c.level:.1f}% CI "
                      f"[{100 * c.lower:+5.1f}, {100 * c.upper:+5.1f}]  per seed {[round(100 * d, 1) for d in c.per_seed]}"
                      + (f"  (a) {row['a']} (b) {row['b']} -> {row['verdict']}" if kind == "selection" else ""))

    # reported, no decision: the other metrics per arm, the A - R(A) differences and the labelled tiles
    for arm in CORE_ARMS + MATCHED:
        m = {k: [results[(s, arm)][k] for s in seeds] for k in KEYS}
        m["auc_destroyed"] = [auc(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["ap_destroyed"] = [average_precision(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["aulc"] = [aulc(curve(runs[(s, arm)], arm)) for s in seeds]
        m["labelled_counts"] = [class_counts(labels, np.load(runs[(s, arm)] / arm / f"labelled_r{LAST}.npy")).tolist()
                                for s in seeds]
        m["labelled_tiles"] = [int(len(set(tiles[np.load(runs[(s, arm)] / arm / f"labelled_r{LAST}.npy")])))
                               for s in seeds]
        report["metrics"][arm] = m
        print(f"{arm:15s} " + "  ".join(f"{k.replace('_destroyed', '')} {np.mean(m[k]):.3f}" for k in
                                         (*KEYS, "auc_destroyed", "ap_destroyed", "aulc"))
              + f"  labelled tiles {np.mean(m['labelled_tiles']):.0f}  classes {m['labelled_counts']}")
    for arm in ("entropy", "kcenter"):
        diff = {k: list(np.subtract(report["metrics"][arm][k], report["metrics"][f"matched_{arm}"][k]))
                for k in (*KEYS[1:], "auc_destroyed", "ap_destroyed", "aulc")}
        report["metrics"][arm]["minus_matched"] = diff
        print(f"{arm} - matched_{arm}: " + "  ".join(f"{k.replace('_destroyed', '')} {np.round(v, 3).tolist()}"
                                                     for k, v in diff.items()))

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
