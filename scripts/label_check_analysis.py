"""Short label check, analysis (EXPERIMENT_PROTOCOL section 7, error analysis change 4 (B); defined in 7f10eae).

Reads the answers exported from the page's `check` collection (one JSON document per line with id and data),
uses each building's first showing, and reports the 'destroyed' and 'cant' shares per group, KY - BY and
YA - DY with bootstrap intervals, the answer x BRIGHT label table and agreement on the repeated showings.

Run from the repo root:  python -I scripts/label_check_analysis.py
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.error_analysis import check_items, label_check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-dir", default=Path("outputs/error_analysis"), type=Path)
    ap.add_argument("--answers", default=Path("outputs/error_analysis/check_answers.jsonl"), type=Path)
    ap.add_argument("--out", default=Path("outputs/error_analysis/label_check.json"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    sample = pd.read_csv(a.sample_dir / "sample.csv", keep_default_na=False)
    chosen = check_items(sample)
    docs = {}
    for line in a.answers.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            docs[d["id"]] = d["data"]
    first = {i: (docs.get(i) or {}).get("s5") or "" for i in chosen}
    repeats = {i: ((docs.get(i) or {}).get("s5"), docs[f"{i}r"].get("s5")) for i in chosen if f"{i}r" in docs}
    if any(k.rstrip("r") not in chosen for k in docs):
        raise ValueError("answers for items outside the label check")

    frame = sample.set_index("item").loc[chosen, ["group", "label", "partner"]].reset_index()
    frame["s5"] = frame.item.map(first)
    out = label_check(frame)
    both = {i: p for i, p in repeats.items() if p[0] and p[1]}
    out["repeats"] = {"n": len(both), "same": sum(x == y for x, y in both.values()),
                      "pairs": {i: list(p) for i, p in both.items()}}
    out["missing_first_showing"] = [i for i in chosen if not first[i]]
    a.out.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")

    print(pd.DataFrame(out["groups"]).T.loc[["KY", "BY", "YA", "DY"]].to_string())
    print(pd.DataFrame(out["comparisons"]).round(3).to_string(index=False))
    print("answer x label:", out["answer_by_label"])
    print(f"repeats: {out['repeats']['same']} / {out['repeats']['n']} identical; "
          f"unanswered first showings: {out['missing_first_showing']}; wrote {a.out}")


if __name__ == "__main__":
    main()
