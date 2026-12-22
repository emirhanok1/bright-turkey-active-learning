import hashlib
import io
import json
import os
import zipfile

import numpy as np
import pytest
from PIL import Image

from bright_al.dataset import DatasetSpec, Selector, build, extract_images

SIZE = 16
TILES = ["turkey-earthquake_00000001", "turkey-earthquake_00000002", "noto-earthquake_00000005",
         "haiti-earthquake_00000003"]  # haiti is not selected


def tif(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="TIFF")
    return buf.getvalue()


def write_zip(path, members: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return hashlib.md5(path.read_bytes()).hexdigest()


def publish(root, tamper: bool = False) -> dict:
    """Mirror (hf/) and reference (zen/) archives like BRIGHT's: HF names carry a folder prefix, Zenodo's do not."""
    rng = np.random.default_rng(0)
    pre = {t: tif(rng.integers(0, 255, (SIZE, SIZE, 3), dtype=np.uint8)) for t in TILES}
    post = {t: tif(rng.integers(0, 255, (SIZE, SIZE), dtype=np.uint8)) for t in TILES}
    for name, folder, suffix, data in [("pre-event.zip", "pre-event", "_pre_disaster.tif", pre),
                                       ("post-event.zip", "post-event", "_post_disaster.tif", post)]:
        write_zip(root / "hf" / name, {f"{folder}/{t}{suffix}": d for t, d in data.items()})
        ref = dict(data)
        if tamper and name == "pre-event.zip":
            ref[TILES[0]] = tif(np.zeros((SIZE, SIZE, 3), np.uint8))
        write_zip(root / "zen" / name, {f"{t}{suffix}": d for t, d in ref.items()})
    target = tif(np.full((SIZE, SIZE), 1, np.uint8))
    label = json.dumps({"images": [{"sample_id": "x", "width": SIZE, "height": SIZE}], "annotations": []})
    md5 = {"target.zip": write_zip(root / "hf" / "target.zip",
                                   {f"target/{t}_building_damage.tif": target for t in TILES}),
           "labels.zip": write_zip(root / "hf" / "labels.zip",
                                   {f"target_instance_level/{t}_instance_damage.json": label for t in TILES})}
    (root / "models").mkdir()
    (root / "models" / "ckpt.pth").write_bytes(b"weights" * 1000)
    md5["ckpt.pth"] = hashlib.md5(b"weights" * 1000).hexdigest()
    return md5


def spec_for(url: str, md5: dict, **kw) -> DatasetSpec:
    return DatasetSpec(events=("turkey-earthquake", "noto-earthquake"), tile_size=SIZE, workers=2,
                       images_url=f"{url}/hf/{{}}", reference_url=f"{url}/zen/{{}}", labels_url=f"{url}/hf/{{}}",
                       models_url=f"{url}/models/{{}}",
                       label_zips={"labels.zip": ("target_instance_level", md5["labels.zip"]),
                                   "target.zip": ("target", md5["target.zip"])},
                       checkpoints={"ckpt.pth": md5["ckpt.pth"]}, **kw)


def test_build_selects_events_and_verifies_everything(server, tmp_path):
    root, url = server
    md5 = publish(root)
    expected = {"turkey-earthquake": 2, "noto-earthquake": 1}
    log = build(spec_for(url, md5, expected_tiles=expected, expected_labels=expected), tmp_path / "out", tmp_path / "cache")
    assert log["tiles"] == expected and log["instance_labels"] == expected and not log["bad_tiles"]
    assert not list((tmp_path / "out").rglob("haiti-*"))
    assert (tmp_path / "out" / "checkpoints" / "ckpt.pth").exists()
    assert json.loads((tmp_path / "out" / "provenance.json").read_text())["tiles"] == expected


def test_build_rejects_images_that_differ_from_the_reference(server, tmp_path):
    root, url = server
    md5 = publish(root, tamper=True)
    with pytest.raises(IOError):
        build(spec_for(url, md5), tmp_path / "out", tmp_path / "cache")


def test_limit_takes_the_first_labelled_tiles_per_event(server, tmp_path):
    root, url = server
    md5 = publish(root)
    log = build(spec_for(url, md5, limit=1), tmp_path / "out", tmp_path / "cache")
    assert log["tiles"] == {"turkey-earthquake": 1, "noto-earthquake": 1}
    assert (tmp_path / "out" / "target" / "turkey-earthquake_00000001_building_damage.tif").exists()


def test_extract_images_resumes_by_skipping_verified_files(server, tmp_path):
    root, url = server
    spec = spec_for(url, publish(root))
    sel = Selector(spec.events)
    sel.subset = set(TILES[:2])
    out = tmp_path / "out"
    for folder in ("pre-event", "post-event"):
        (out / folder).mkdir(parents=True)
    extract_images(spec, out, sel)
    kept, broken = (out / "pre-event" / f"{t}_pre_disaster.tif" for t in TILES[:2])
    os.utime(kept, ns=(10**9, 10**9))
    right = broken.read_bytes()
    broken.write_bytes(b"broken")
    (out / "post-event" / f"{TILES[0]}_post_disaster.tif").unlink()
    steps = extract_images(spec, out, sel, skip_verified=True)
    assert (steps["pre-event"]["files"], steps["pre-event"]["skipped_verified"]) == (1, 1)
    assert (steps["post-event"]["files"], steps["post-event"]["skipped_verified"]) == (1, 1)
    assert broken.read_bytes() == right and kept.stat().st_mtime_ns == 10**9
    assert (out / "post-event" / f"{TILES[0]}_post_disaster.tif").exists()
