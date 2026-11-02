"""Remote files over HTTP range requests: seekable reads, zip members and verified parallel downloads."""
from __future__ import annotations

import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


class HttpRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests."""

    def __init__(self, url: str, retries: int = 6, timeout: int = 180):
        self.url, self.retries, self.timeout, self.pos = url, retries, timeout, 0
        self.session = requests.Session()
        head = self.session.head(url, allow_redirects=True, timeout=60)
        head.raise_for_status()
        self.size = int(head.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self.pos = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence] + offset
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        data = self.get(self.pos, min(self.pos + len(buf), self.size) - 1)
        buf[:len(data)] = data
        self.pos += len(data)
        return len(data)

    def get(self, start: int, end: int) -> bytes:
        """Bytes start..end inclusive, with retries and exponential back-off."""
        err = ""
        for attempt in range(self.retries):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=self.timeout)
                if r.status_code == 206 and len(r.content) == end - start + 1:
                    return r.content
                err = f"HTTP {r.status_code}, {len(r.content)} bytes"
            except requests.RequestException as e:
                err = repr(e)
            time.sleep(2 ** attempt * 0.5)
        raise IOError(f"range {start}-{end} of {self.url} failed: {err}")


def remote_zip(url: str, buffer: int = 4 << 20) -> zipfile.ZipFile:
    """A zip archive read in place; a small buffer suits directory reads, a large one member reads."""
    return zipfile.ZipFile(io.BufferedReader(HttpRangeFile(url), buffer_size=buffer))


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, md5: str, parts: int = 8, chunk: int = 16 << 20) -> float | None:
    """Parallel ranged download verified by md5; skipped (returns None) if dest already matches. Returns MB/s."""
    dest = Path(dest)
    if dest.exists() and md5_of(dest) == md5:
        return None
    size = HttpRangeFile(url).size
    tmp = dest.with_name(dest.name + ".part")
    with open(tmp, "wb") as f:
        f.truncate(size)
    bounds = [size * i // parts for i in range(parts + 1)]
    t0 = time.perf_counter()

    def fetch(i: int) -> None:
        src = HttpRangeFile(url)  # one connection per worker
        with open(tmp, "r+b") as f:
            for s in range(bounds[i], bounds[i + 1], chunk):
                f.seek(s)
                f.write(src.get(s, min(s + chunk, bounds[i + 1]) - 1))

    with ThreadPoolExecutor(parts) as pool:
        list(pool.map(fetch, range(parts)))
    got = md5_of(tmp)
    if got != md5:
        tmp.unlink()
        raise IOError(f"{dest.name}: md5 {got} != {md5}")
    tmp.replace(dest)
    return size / 1e6 / max(time.perf_counter() - t0, 1e-9)
