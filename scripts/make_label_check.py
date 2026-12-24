"""Data for the short label-check page (EXPERIMENT_PROTOCOL section 7, error analysis change 4).

Takes the 80 buildings of `check_items` from the review page built by make_error_crops.py, keeps the display
order of order.json restricted to them, and repacks their crops (pre-event optical, smoothed SAR, post-event
optical) in packs of 20. Writes items.json, packs/ and reference.json under --out.

Run from the repo root:  python -I scripts/make_label_check.py
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.error_analysis import check_items  # noqa: E402

PACK, KINDS = 20, ("pre", "sars", "post")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", default=Path("outputs/error_analysis"), type=Path)
    ap.add_argument("--page", default=Path("outputs/error_analysis/page"), type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis/check_page"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    sample = pd.read_csv(a.sample_dir / "sample.csv", keep_default_na=False)
    chosen = check_items(sample)
    order = [i for i in json.loads((a.sample_dir / "order.json").read_text(encoding="utf-8")) if i in set(chosen)]
    review = json.loads((a.page / "items.json").read_text(encoding="utf-8"))
    by_item = {it["item"]: it for it in review["items"]}
    uris = {}
    for f in sorted((a.page / "packs").glob("pack_*.json")):
        uris.update(json.loads(f.read_text(encoding="utf-8")))

    items = []
    for k, item in enumerate(chosen):
        it = {**by_item[item], "pack": k // PACK + 1}
        if not it.get("post"):
            raise ValueError(f"{item} has no post-event optical")
        items.append(it)
    if a.out.exists():
        shutil.rmtree(a.out)
    (a.out / "packs").mkdir(parents=True)
    for k in sorted({it["pack"] for it in items}):
        content = {it["item"]: {kind: uris[it["item"]][kind] for kind in KINDS} for it in items if it["pack"] == k}
        (a.out / "packs" / f"pack_{k:02d}.json").write_text(json.dumps(content), encoding="utf-8")
    (a.out / "items.json").write_text(json.dumps({"order": order, "items": items}, ensure_ascii=False),
                                      encoding="utf-8")
    shutil.copy(a.page / "reference.json", a.out / "reference.json")
    groups = sample.set_index("item").loc[chosen].group.value_counts().to_dict()
    size = sum(p.stat().st_size for p in (a.out / "packs").iterdir()) / 1e6
    print(f"{len(items)} buildings {groups}, {len(order)} shown ({len(order) - len(items)} repeats), "
          f"{len(list((a.out / 'packs').iterdir()))} packs ({size:.1f} MB); wrote {a.out}")


if __name__ == "__main__":
    main()
