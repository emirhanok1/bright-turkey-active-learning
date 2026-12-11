"""Stratified arm (EXPERIMENT_PROTOCOL section 7, written before the arm ran) from the saved runs.

Reads the P3 core runs (runs/p3_core_s<seed>/) and the stratified runs (runs/p3_stratified_s<seed>/), read only.
Checks first: every final prediction file against its saved confusion matrix, the same frozen settings and seeds,
the same round 0, the stratum records of every round, and that the rebuilt building index reproduces every saved
destroyed count. Reports:
  - the decision on D = stratified - A for A in entropy and k-center: destroyed F1, seed mean, Bonferroni 97.5 %
    block bootstrap over all 34 test blocks, tried in order: better / not worse (-0.03 margin) / worse / not
    distinguished;
  - stratified - random in destroyed F1 and recall with the same level (no decision);
  - recall, precision, macro F1, AUC, AP, AULC per arm; recall at each strategy's own number of destroyed calls;
    labelled class counts and tiles; per round the damage stratum, the picks drawn there and their true classes.

Run from the repo root (it reads Kaggle outputs, hence -I):
  python -I scripts/p3_stratified_decision.py --core-roots <root> [<root> ...] --stratified-root <root>
         [--out outputs/p3_stratified/decision.json]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3_decision import FROZEN_FIELDS, load  # noqa: E402
from p3_matched_decision import KEYS, building_index  # noqa: E402
from bright_al.p3 import CORE_ARMS, aulc, curve  # noqa: E402
from bright_al.selection import STRATIFIED, class_counts  # noqa: E402
from bright_al.splits import SplitManifest  # noqa: E402
from bright_al.stats import (auc, average_precision, f1_comparison, h1_recall, stratified_verdict,  # noqa: E402
                             unit_counts)

LAST, DESTROYED = 4, 3
ARMS = CORE_ARMS + (STRATIFIED,)


def recall_at(score: np.ndarray, destroyed: np.ndarray, k: int) -> float:
    """Share of the destroyed buildings among the k highest scores."""
    return float(destroyed[np.argsort(-score, kind="mergesort")[:k]].sum() / destroyed.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--core-roots", nargs="+", required=True, type=Path)
    ap.add_argument("--stratified-root", required=True, type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    core, seeds, keys, truth, P, SCORE, results = load(a.core_roots)
    sruns, sseeds, _, _, SP, SS, sresults = load([a.stratified_root], "p3_stratified_s*", (STRATIFIED,), base=(keys, truth))
    if sseeds != seeds:
        raise ValueError(f"stratified seeds {sseeds} differ from the core seeds {seeds}")
    P, SCORE, results = {**P, **SP}, {**SCORE, **SS}, {**results, **sresults}
    runs = {(s, arm): (sruns if arm == STRATIFIED else core)[s] for s in seeds for arm in ARMS}
    for field in FROZEN_FIELDS:
        values = {r.get(field) for r in results.values()}
        if len(values) != 1:
            raise ValueError(f"core and stratified runs differ in {field}: {values}")

    # same round 0; stratum records consistent with the rule; the rebuilt index reproduces the saved counts
    manifest = SplitManifest.load(a.manifest)
    index = building_index(manifest, a.buildings)
    labels, tiles = index.label.to_numpy(), index.tile.to_numpy()
    strata = {}
    for s in seeds:
        for name in ("result_r0.json", "labelled_r0.npy"):
            if (core[s] / "shared" / name).read_bytes() != (sruns[s] / "shared" / name).read_bytes():
                raise ValueError(f"seed {s}: round 0 ({name}) is not the core run's")
        for arm in ARMS:
            for r in range(1, LAST + 1):
                lab = np.load(runs[(s, arm)] / arm / f"labelled_r{r}.npy")
                saved = json.loads((runs[(s, arm)] / arm / f"result_r{r}.json").read_text(encoding="utf-8"))
                if saved["destroyed_in_labelled"] != class_counts(labels, lab)[2]:
                    raise ValueError(f"seed {s} {arm} round {r}: the rebuilt index disagrees with the run")
        prev = np.load(sruns[s] / "shared" / "labelled_r0.npy")
        for r in range(1, LAST + 1):
            lab = np.load(sruns[s] / STRATIFIED / f"labelled_r{r}.npy")
            st = json.loads((sruns[s] / STRATIFIED / f"strata_r{r}.json").read_text(encoding="utf-8"))
            q = len(lab) - len(prev)
            if (st["round"], st["query_size"], st["unlabelled"]) != (r, q, len(labels[index.split == "pool"]) - len(prev)) \
                    or st["query_from_damage"] != min(-(-q // 2), st["predicted_damage"]):
                raise ValueError(f"seed {s} round {r}: stratum record {st} does not follow the rule")
            picks = lab[len(prev):]
            strata[(s, r)] = {**st, "drawn_from_damage_classes": class_counts(labels, picks[:st["query_from_damage"]]).tolist(),
                              "drawn_from_intact_classes": class_counts(labels, picks[st["query_from_damage"]:]).tolist()}
            prev = lab
    print(f"seeds {seeds}; core commits {sorted({results[(s, 'random')]['git_commit'] for s in seeds})}, stratified "
          f"commits {sorted({results[(s, STRATIFIED)]['git_commit'] for s in seeds})}; checks passed: round 0, "
          f"{len(strata)} stratum records, frozen settings, rebuilt index")

    report = {"seeds": seeds, "n_test": int(truth.size), "n_destroyed": int((truth == DESTROYED).sum()),
              "decision": {}, "versus_random": {}, "metrics": {}, "recall_at_calls": {},
              "strata": {f"s{s}_r{r}": v for (s, r), v in strata.items()}}
    block = np.array([manifest[t].block for t in keys.tile])
    for arm in ("entropy", "kcenter"):                        # the decision: destroyed F1, all 34 blocks
        c = f1_comparison(block, truth, P[STRATIFIED], P[arm], n_comparisons=2)
        report["decision"][arm] = {"delta": c.delta, "lower": c.lower, "upper": c.upper, "level": c.level,
                                   "per_seed": list(c.per_seed), "verdict": stratified_verdict(c)}
        print(f"DECISION stratified - {arm:8s} destroyed F1 {100 * c.delta:+5.1f} pts  {100 * c.level:.1f}% CI "
              f"[{100 * c.lower:+5.1f}, {100 * c.upper:+5.1f}]  per seed {[round(100 * d, 1) for d in c.per_seed]}  "
              f"-> {stratified_verdict(c)}")
    f1r = f1_comparison(block, truth, P[STRATIFIED], P["random"], n_comparisons=2)
    rec = h1_recall(unit_counts(block, truth, {k: P[k] for k in (STRATIFIED, "random")}), STRATIFIED, "random")
    for name, c in (("f1_destroyed", f1r), ("recall_destroyed", rec)):
        report["versus_random"][name] = {"delta": c.delta, "lower": c.lower, "upper": c.upper, "level": c.level,
                                         "per_seed": list(c.per_seed)}
        print(f"reported   stratified - random   {name:16s} {100 * c.delta:+5.1f} pts  {100 * c.level:.1f}% CI "
              f"[{100 * c.lower:+5.1f}, {100 * c.upper:+5.1f}]  per seed {[round(100 * d, 1) for d in c.per_seed]}")

    for arm in ARMS:
        m = {k: [results[(s, arm)][k] for s in seeds] for k in KEYS}
        m["auc_destroyed"] = [auc(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["ap_destroyed"] = [average_precision(SCORE[arm][i], truth == DESTROYED) for i in range(len(seeds))]
        m["aulc"] = [aulc(curve(runs[(s, arm)], arm)) for s in seeds]
        m["destroyed_calls"] = [int((P[arm][i] == DESTROYED).sum()) for i in range(len(seeds))]
        final = [np.load(runs[(s, arm)] / arm / f"labelled_r{LAST}.npy") for s in seeds]
        m["labelled_counts"] = [class_counts(labels, f).tolist() for f in final]
        m["labelled_tiles"] = [int(len(set(tiles[f]))) for f in final]
        report["metrics"][arm] = m
        print(f"{arm:10s} " + "  ".join(f"{k.replace('_destroyed', '')} {np.mean(m[k]):.3f}" for k in
                                        (*KEYS, "auc_destroyed", "ap_destroyed", "aulc"))
              + f"  calls {m['destroyed_calls']}  labelled tiles {np.mean(m['labelled_tiles']):.0f}  classes {m['labelled_counts']}")
    destroyed = truth == DESTROYED
    for ref in ("entropy", "kcenter", STRATIFIED):            # each arm at the reference's own number of calls
        row = {arm: [recall_at(SCORE[arm][i], destroyed, report["metrics"][ref]["destroyed_calls"][i])
                     for i in range(len(seeds))] for arm in ARMS}
        report["recall_at_calls"][ref] = row
        print(f"recall at {ref}'s calls: " + "  ".join(f"{arm} {np.mean(v):.3f}" for arm, v in row.items()))
    for (s, r), st in strata.items():
        print(f"seed {s} round {r}: predicted damage {st['predicted_damage']} of {st['unlabelled']}; "
              f"{st['query_from_damage']} of {st['query_size']} drawn there, classes {st['drawn_from_damage_classes']}; "
              f"rest {st['drawn_from_intact_classes']}")

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print("\nwrote", a.out)


if __name__ == "__main__":
    main()
