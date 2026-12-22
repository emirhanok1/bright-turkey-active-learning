"""Builds the Kaggle dataset: BRIGHT v2.4 tiles of selected events, their labels and checkpoints, all verified.

Images come from the Hugging Face mirror (fast) and every member's size and CRC32 is checked against the
Zenodo v2.4 archive directory; label zips are md5-checked against Zenodo's values; checkpoints too.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .fetch import download, remote_zip

HF = "https://huggingface.co/datasets/Kullervo/BRIGHT/resolve/main/{}"
ZENODO_DATA = "https://zenodo.org/records/20072020/files/{}?download=1"    # BRIGHT v2.4
ZENODO_MODELS = "https://zenodo.org/records/15349462/files/{}?download=1"  # BRIGHT checkpoints v1.0
LABEL_ZIPS = {  # zip name: (output folder, Zenodo v2.4 md5); instance labels first, they fix a --limit subset
    "cvprw26_trainval_instance_labels.zip": ("target_instance_level", "b8b7e8202856966d0f4ff0e3b3aa9b77"),
    "target.zip": ("target", "d7f48f686e0b01772949c1b5e56e3146"),
}
IMAGE_ZIPS = {"pre-event.zip": "pre-event", "post-event.zip": "post-event"}
CHECKPOINTS = {
    "ckpt_DamageFormer_cross_event_zeroshot_turkey-earthquake.pth": "9276c98af54cd5e570418cdbdfbe0638",
    "ckpt_UNet_cross_event_zeroshot_turkey-earthquake.pth": "9dc559a5f815536f735687aef9da0c35",
    "ckpt_DamageFormer_cross_event_zeroshot_noto-earthquake.pth": "ec9d7263e7d5e4c8800f8399938be451",
    "ckpt_UNet_cross_event_zeroshot_noto-earthquake.pth": "1b046a7b7363cf0dcb79e149d61ca25b",
}


@dataclass
class DatasetSpec:
    events: tuple[str, ...] = ("turkey-earthquake", "noto-earthquake")
    limit: int | None = None             # instance-labelled tiles per event; None = every tile
    workers: int = 8
    tile_size: int = 1024
    images_url: str = HF                 # bulk image source
    reference_url: str = ZENODO_DATA     # CRC32 reference for the image zips
    labels_url: str = HF
    models_url: str = ZENODO_MODELS
    label_zips: dict = field(default_factory=lambda: dict(LABEL_ZIPS))
    checkpoints: dict = field(default_factory=lambda: dict(CHECKPOINTS))
    expected_tiles: dict | None = None   # checked when limit is None
    expected_labels: dict | None = None


def find_dataset(expected_tiles: dict, base: str | Path = "/kaggle/input") -> Path:
    """Root of the attached dataset whose provenance.json lists exactly these tile counts per event.

    Several datasets may be attached (target and sources), so non-matching ones are skipped, not errors.
    """
    found = []
    for p in sorted(Path(base).rglob("provenance.json")):
        if (p.parent / "pre-event").is_dir() and (p.parent / "target").is_dir():
            tiles = json.loads(p.read_text())["tiles"]
            if tiles == expected_tiles:
                return p.parent
            found.append(tiles)
    raise FileNotFoundError(f"no dataset with tiles {expected_tiles} under {base}; found {found}")


def tile_id(name: str) -> str:
    return Path(name).name.rsplit("_", 2)[0]  # e.g. turkey-earthquake_00000123


class Selector:
    """Which zip members belong to the dataset."""

    def __init__(self, events: tuple[str, ...]):
        self.events, self.subset = tuple(events), None

    def of_event(self, name: str) -> bool:
        return Path(name).name.startswith(self.events)

    def keep(self, name: str) -> bool:
        return self.of_event(name) and (self.subset is None or tile_id(name) in self.subset)

    def fix_subset(self, names: list[str], limit: int) -> None:
        ids = sorted({tile_id(n) for n in names})
        self.subset = {t for e in self.events for t in [x for x in ids if x.startswith(e)][:limit]}


def extract_labels(spec: DatasetSpec, out: Path, cache: Path, sel: Selector) -> dict:
    steps = {}
    for name, (folder, md5) in spec.label_zips.items():
        path = cache / name
        rate = download(spec.labels_url.format(name), path, md5)
        with zipfile.ZipFile(path) as z:
            infos = [i for i in z.infolist() if not i.is_dir() and sel.of_event(i.filename)]
            if spec.limit and sel.subset is None:
                sel.fix_subset([i.filename for i in infos], spec.limit)
            infos = [i for i in infos if sel.keep(i.filename)]
            for info in infos:
                (out / folder / Path(info.filename).name).write_bytes(z.read(info))  # zipfile checks CRC32
        steps[folder] = {"files": len(infos), "md5_matches_zenodo": True, "mb_per_s": rate}
        print(f"{name}: md5 ok, {len(infos)} files -> {folder}/", flush=True)
    return steps


def _extract_chunk(url: str, names: list[str], folder: Path) -> int:
    with remote_zip(url, buffer=4 << 20) as z:  # one connection per worker
        for n in names:
            dest = folder / Path(n).name
            tmp = dest.with_name(dest.name + ".part")
            with z.open(n) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)  # zipfile raises BadZipFile on a CRC32 mismatch
            tmp.replace(dest)
    return len(names)


def _matches(path: Path, size: int, crc: int) -> bool:
    return path.exists() and path.stat().st_size == size and zlib.crc32(path.read_bytes()) == crc


def extract_images(spec: DatasetSpec, out: Path, sel: Selector, skip_verified: bool = False) -> dict:
    """skip_verified: keep files already in `out` whose size and CRC32 equal the reference (resumes a fetch)."""
    steps = {}
    for name, folder in IMAGE_ZIPS.items():
        t0 = time.perf_counter()
        with remote_zip(spec.reference_url.format(name), buffer=256 << 10) as z:
            reference = {Path(i.filename).name: (i.file_size, i.CRC) for i in z.infolist()
                         if not i.is_dir() and sel.keep(i.filename)}
        with remote_zip(spec.images_url.format(name), buffer=256 << 10) as z:
            infos = [i for i in z.infolist() if not i.is_dir() and sel.keep(i.filename)]
        differ = [i.filename for i in infos if reference.get(Path(i.filename).name) != (i.file_size, i.CRC)]
        if differ or len(infos) != len(reference):
            raise IOError(f"{name}: {len(differ)} members differ from the reference archive")
        skipped = [i for i in infos if skip_verified and _matches(out / folder / Path(i.filename).name,
                                                                   *reference[Path(i.filename).name])]
        infos = [i for i in infos if i not in skipped]
        names = [i.filename for i in infos]
        with ThreadPoolExecutor(spec.workers) as pool:
            done = sum(pool.map(lambda chunk: _extract_chunk(spec.images_url.format(name), chunk, out / folder),
                                [names[k::spec.workers] for k in range(spec.workers)]))
        mb, sec = sum(i.compress_size for i in infos) / 1e6, time.perf_counter() - t0
        steps[folder] = {"files": done, "crc_matches_reference": True, "mb": round(mb, 1), "seconds": round(sec, 1)}
        if skip_verified:
            steps[folder]["skipped_verified"] = len(skipped)
        print(f"{name}: {done} files, size+CRC32 equal to the reference, {mb:.0f} MB in {sec:.0f} s"
              + (f"; {len(skipped)} already verified" if skip_verified else ""), flush=True)
    return steps


def fetch_checkpoints(spec: DatasetSpec, out: Path) -> dict:
    rates = {}
    for name, md5 in spec.checkpoints.items():
        rates[name] = download(spec.models_url.format(name), out / "checkpoints" / name, md5)
        print(f"{name}: md5 ok", flush=True)
    return {"md5": dict(spec.checkpoints), "mb_per_s": rates}


def _tile_ok(out: Path, tile: str, size: int) -> bool:
    pre = np.asarray(Image.open(out / "pre-event" / f"{tile}_pre_disaster.tif"))
    post = np.asarray(Image.open(out / "post-event" / f"{tile}_post_disaster.tif"))
    target = np.asarray(Image.open(out / "target" / f"{tile}_building_damage.tif"))
    return (pre.dtype == post.dtype == target.dtype == np.uint8 and pre.ndim == 3 and pre.shape[2] >= 3
            and post.ndim == target.ndim == 2 and pre.shape[:2] == post.shape == target.shape == (size, size)
            and set(np.unique(target).tolist()) <= {0, 1, 2, 3})


def validate(spec: DatasetSpec, out: Path) -> dict:
    tiles = sorted(tile_id(p.name) for p in (out / "target").glob("*.tif"))
    with ThreadPoolExecutor(spec.workers) as pool:
        bad = [t for t, ok in zip(tiles, pool.map(lambda t: _tile_ok(out, t, spec.tile_size), tiles)) if not ok]
    counts = {"tiles": {e: sum(t.startswith(e) for t in tiles) for e in spec.events},
              "instance_labels": {e: len(list((out / "target_instance_level").glob(f"{e}_*.json"))) for e in spec.events},
              "bad_tiles": bad}
    if bad:
        raise ValueError(f"{len(bad)} tiles failed the format check: {bad[:5]}")
    if spec.limit is None:
        for key, expected in (("tiles", spec.expected_tiles), ("instance_labels", spec.expected_labels)):
            if expected is not None and counts[key] != expected:
                raise ValueError(f"{key}: {counts[key]} != expected {expected}")
    return counts


def build(spec: DatasetSpec, out: str | Path, cache: str | Path, provenance_extra: dict | None = None) -> dict:
    """Run every step and write out/provenance.json; returns the provenance record."""
    out, cache = Path(out), Path(cache)
    for folder in ("pre-event", "post-event", "target", "target_instance_level", "checkpoints"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    log = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0], "events": list(spec.events),
           "limit": spec.limit, "sources": {"images": spec.images_url, "reference": spec.reference_url,
                                            "labels": spec.labels_url, "models": spec.models_url},
           **(provenance_extra or {})}
    sel = Selector(spec.events)
    log["steps"] = extract_labels(spec, out, cache, sel)
    log["steps"].update(extract_images(spec, out, sel))
    log["steps"]["checkpoints"] = fetch_checkpoints(spec, out)
    log.update(validate(spec, out))
    log["size_gb"] = round(sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9, 2)
    log["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (out / "provenance.json").write_text(json.dumps(log, indent=2))
    return log
