import hashlib
import json
from pathlib import Path

import pytest

from bright_al.dataset import find_dataset
from bright_al.sources import EXPECTED_INSTANCE_LABELS, SOURCE_EVENTS, event_of, read_list, source_tiles

REPO = Path(__file__).resolve().parents[1]


def test_source_tiles_keep_train_and_test_of_source_events_only():
    train = ["bata-explosion_00000002", "turkey-earthquake_00000001", "noto-earthquake_00000003", ""]
    test = ["haiti-earthquake_00000009", "bata-explosion_00000002", "mexico-hurricane_00000001"]
    assert source_tiles(train, test) == ["bata-explosion_00000002", "haiti-earthquake_00000009"]
    assert event_of("la_palma-volcano_00000012") == "la_palma-volcano"
    assert not {"turkey-earthquake", "noto-earthquake", "mexico-hurricane"} & set(SOURCE_EVENTS)


def test_committed_source_list_matches_its_hash_and_event_counts():
    path = REPO / "splits" / "source_tiles.txt"
    expected = (REPO / "splits" / "source_tiles.sha256").read_text(encoding="utf-8").split()[0]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    tiles = read_list(path)
    assert tiles == sorted(set(tiles)) and len(tiles) == 1958
    assert {e: sum(event_of(t) == e for t in tiles) for e in SOURCE_EVENTS} == EXPECTED_INSTANCE_LABELS


def make_root(base, name, tiles):
    root = base / name
    for folder in ("pre-event", "target"):
        (root / folder).mkdir(parents=True)
    (root / "provenance.json").write_text(json.dumps({"tiles": tiles}))
    return root


def test_find_dataset_picks_the_matching_one_among_several(tmp_path):
    sources = make_root(tmp_path, "a_sources", {"bata-explosion": 107})
    target = make_root(tmp_path, "b_target", {"turkey-earthquake": 1114, "noto-earthquake": 79})
    assert find_dataset({"turkey-earthquake": 1114, "noto-earthquake": 79}, tmp_path) == target
    assert find_dataset({"bata-explosion": 107}, tmp_path) == sources
    with pytest.raises(FileNotFoundError):
        find_dataset({"x": 1}, tmp_path)
