"""Writes splits/source_tiles.txt (+ .sha256) from BRIGHT's standard_ML lists at the pinned commit.

The lists are downloaded files, hence -I. From the repo root:
  python -I scripts/make_source_tiles.py --lists <folder with train_set.txt and test_set.txt>
"""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.sources import EXPECTED_INSTANCE_LABELS, event_of, read_list, source_tiles  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lists", required=True)
    ap.add_argument("--out", default="splits/source_tiles.txt")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    lists = Path(args.lists)
    tiles = source_tiles(read_list(lists / "train_set.txt"), read_list(lists / "test_set.txt"))
    per_event = {e: sum(event_of(t) == e for t in tiles) for e in EXPECTED_INSTANCE_LABELS}
    if per_event != EXPECTED_INSTANCE_LABELS:  # train + test is exactly the instance-labelled part of each event
        sys.exit(f"unexpected per-event counts: {per_event}")
    out = Path(args.out)
    out.write_text("\n".join(tiles) + "\n", encoding="utf-8", newline="\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(f"{digest}  {out.name}\n", encoding="utf-8", newline="\n")
    print(f"{len(tiles)} source tiles -> {out} (sha256 {digest})")
    print(per_event)


if __name__ == "__main__":
    main()
