"""Fetches the pre-event optical and post-event SAR images of the error-analysis tiles (tiles.txt) from the
Hugging Face mirror; every member's size and CRC32 must equal the Zenodo v2.4 archive's (bright_al.dataset).
Files already on disk with the reference size and CRC32 are kept, so an interrupted fetch resumes.

Run from the repo root (it writes downloaded data, hence -I):
  python -I scripts/fetch_error_tiles.py [--tiles outputs/error_analysis/tiles.txt] [--out data/raw/error_tiles]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bright_al.dataset import IMAGE_ZIPS, DatasetSpec, Selector, extract_images  # noqa: E402

EVENT = "turkey-earthquake"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default=Path("outputs/error_analysis/tiles.txt"), type=Path)
    ap.add_argument("--out", default=Path("data/raw/error_tiles"), type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    tiles = set(a.tiles.read_text(encoding="utf-8").split())
    if not tiles or any(not t.startswith(EVENT + "_") for t in tiles):
        raise ValueError(f"{a.tiles}: expected {EVENT} tile ids")
    sel = Selector((EVENT,))
    sel.subset = tiles
    for folder in IMAGE_ZIPS.values():
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    steps = extract_images(DatasetSpec(events=(EVENT,)), a.out, sel, skip_verified=True)
    for folder in IMAGE_ZIPS.values():
        got = {p.name.rsplit("_", 2)[0] for p in (a.out / folder).glob("*.tif")}
        if got != tiles:
            raise IOError(f"{folder}: {len(got)} tiles on disk, {len(tiles)} expected")
    (a.out / "provenance.json").write_text(json.dumps({"tiles": sorted(tiles), "steps": steps}, indent=1),
                                           encoding="utf-8")
    print(f"{len(tiles)} tiles in {a.out}")


if __name__ == "__main__":
    main()
