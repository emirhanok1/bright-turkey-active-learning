"""Frozen F1 split manifest (`splits/split_manifest.csv`), verified against its SHA-256 on load."""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

POOL, TEST = "pool", "test"


@dataclass(frozen=True)
class TileSplit:
    tile_id: str
    city: str
    block: str
    split: str
    buffer_ids: frozenset[int]
    zero_pixel_ids: frozenset[int]

    def usable(self, ann_id: int) -> bool:
        """True for buildings that take part in the experiments (neither buffered out nor pixel-less)."""
        return ann_id not in self.buffer_ids and ann_id not in self.zero_pixel_ids


class SplitManifest:
    def __init__(self, tiles: dict[str, TileSplit], sha256: str):
        self._tiles = tiles
        self.sha256 = sha256

    @classmethod
    def load(cls, path: str | Path, verify: bool = True) -> "SplitManifest":
        path = Path(path)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if verify:
            expected = path.with_suffix(".sha256").read_text(encoding="utf-8").split()[0]
            if digest != expected:
                raise ValueError(f"{path.name}: sha256 {digest} != expected {expected}")

        def ids(field: str) -> frozenset[int]:
            return frozenset(int(x) for x in field.split(";") if x)

        tiles = {r["tile"]: TileSplit(r["tile"], r["city"], r["block"], r["split"],
                                      ids(r["buffer_ann_ids"]), ids(r["zero_pixel_ann_ids"]))
                 for r in csv.DictReader(raw.decode("utf-8").splitlines())}
        return cls(tiles, digest)

    def __getitem__(self, tile_id: str) -> TileSplit:
        return self._tiles[tile_id]

    def __contains__(self, tile_id: str) -> bool:
        return tile_id in self._tiles

    def tiles(self, split: str | None = None) -> list[str]:
        return sorted(t for t, s in self._tiles.items() if split is None or s.split == split)
