"""Source events: fully labelled BRIGHT tiles mixed into fine-tuning (rho) and used for the RQ2 pools.

Events other than the target (Türkiye) and the proxy (Noto) whose optical images BRIGHT redistributes on Zenodo
(Mexico, Myanmar and Ukraine are not redistributed and have no instance labels). Tiles: BRIGHT's standard_ML
train + test lists, i.e. exactly the source data the zero-shot models were trained on (zero-shot script, pinned
BRIGHT commit); the val lists equal the 2026 holdout and carry no instance labels (checked 3 Nov 2026).
"""
from __future__ import annotations

from pathlib import Path

SOURCE_EVENTS = ("bata-explosion", "beirut-explosion", "congo-volcano", "haiti-earthquake", "hawaii-wildfire",
                 "la_palma-volcano", "libya-flood", "marshall-wildfire", "morocco-earthquake")
# Counted on 3 Nov 2026 from target.zip and cvprw26_trainval_instance_labels.zip (Zenodo v2.4):
EXPECTED_TILES = {"bata-explosion": 107, "beirut-explosion": 133, "congo-volcano": 123, "haiti-earthquake": 73,
                  "hawaii-wildfire": 65, "la_palma-volcano": 933, "libya-flood": 124, "marshall-wildfire": 77,
                  "morocco-earthquake": 567}
EXPECTED_INSTANCE_LABELS = {"bata-explosion": 93, "beirut-explosion": 116, "congo-volcano": 108,
                            "haiti-earthquake": 63, "hawaii-wildfire": 56, "la_palma-volcano": 836,
                            "libya-flood": 109, "marshall-wildfire": 69, "morocco-earthquake": 508}


def event_of(tile: str) -> str:
    return tile.rsplit("_", 1)[0]


def source_tiles(train_list: list[str], test_list: list[str], events=SOURCE_EVENTS) -> list[str]:
    """Sorted, de-duplicated tiles of the given events from BRIGHT's standard_ML train and test lists."""
    keep = set(events)
    return sorted({t.strip() for t in [*train_list, *test_list] if t.strip() and event_of(t.strip()) in keep})


def read_list(path: str | Path) -> list[str]:
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
