"""Distance bands of the test buildings (EXPERIMENT_PROTOCOL section 7, spatial-dependence analysis).

Writes splits/test_distance_bands.csv (tile, ann_id, city, distance_m, band) from building positions only, after
checking the band sizes fixed in the protocol before any result. With --run-root it also reports destroyed recall
per band for the lower and upper bound (exploratory; P3 reports the arms the same way).

Run from the repo root (it reads label-derived tables, hence -I):
  python -I scripts/make_distance_bands.py [--run-root outputs/p1_upper_bound/session3/p1_upper_bound]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.distance import BANDS, bands, nearest_distance  # noqa: E402
from bright_al.predictions import KEY, last_round, vote_aggregator, zero_shot  # noqa: E402
from bright_al.splits import POOL, TEST, SplitManifest  # noqa: E402

EXPECTED = {"100-200": 6911, "200-400": 12220, "400+": 7195}   # protocol section 7, fixed 9 Nov
N_POOL, N_TEST, DESTROYED = 84668, 26326, 3


def usable(blds: pd.DataFrame, manifest: SplitManifest, split: str) -> pd.DataFrame:
    keep = [t in manifest and manifest[t].split == split and manifest[t].usable(a) for t, a in zip(blds.tile, blds.ann_id)]
    out = blds[keep].copy()
    out["city"] = [manifest[t].city for t in out.tile]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--buildings", default="outputs/f1/turkey_buildings.csv", type=Path)
    ap.add_argument("--manifest", default="splits/split_manifest.csv", type=Path)
    ap.add_argument("--out", default="splits/test_distance_bands.csv", type=Path)
    ap.add_argument("--run-root", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    manifest = SplitManifest.load(a.manifest)
    blds = pd.read_csv(a.buildings)
    pool, test = usable(blds, manifest, POOL), usable(blds, manifest, TEST)
    if (len(pool), len(test)) != (N_POOL, N_TEST):
        raise RuntimeError(f"pool/test sizes {len(pool)}/{len(test)} != {N_POOL}/{N_TEST}")
    test["distance_m"] = nearest_distance(test[["x", "y"]], test.city, pool[["x", "y"]], pool.city)
    test["band"] = bands(test.distance_m)
    counts = test.band.value_counts().to_dict()
    print(f"min {test.distance_m.min():.1f} m, median {test.distance_m.median():.1f} m; bands {counts}")
    if counts != EXPECTED:
        raise RuntimeError(f"band sizes {counts} differ from the protocol {EXPECTED}; nothing written")
    test[KEY + ["city"]].assign(distance_m=test.distance_m.round(2), band=test.band).to_csv(a.out, index=False)
    print("wrote", a.out)

    if a.run_root:
        agg = vote_aggregator(sorted((a.run_root / "configs").glob("*.yaml")))
        models = {"zero_shot": [zero_shot(a.run_root, agg)],
                  "upper_bound": [last_round(r, agg) for r in sorted((a.run_root / "runs").glob("*/full"))]}
        band_of = test.set_index(KEY).band
        for name, tables in models.items():
            d = pd.concat(tables, ignore_index=True)
            d = d[d.label == DESTROYED].assign(band=lambda x: band_of.loc[list(zip(x.tile, x.ann_id))].to_numpy())
            g = d.groupby("band").pred
            rep = pd.DataFrame({"n_destroyed": g.size() / len(tables), "destroyed_recall": g.apply(lambda p: (p == DESTROYED).mean())})
            print(f"\n== {name} ({len(tables)} seed(s)): destroyed recall per band")
            print(rep.reindex(list(BANDS)).round(3).to_string())


if __name__ == "__main__":
    main()
