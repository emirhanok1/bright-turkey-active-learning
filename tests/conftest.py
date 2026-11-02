"""Shared test helpers: a fixed-output model, synthetic BRIGHT tiles and a local HTTP server with ranges."""
import json
import os
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

BRIGHT_ROOT = os.environ.get("BRIGHT_ROOT")
needs_bright = pytest.mark.skipif(not (BRIGHT_ROOT and Path(BRIGHT_ROOT, "bda_benchmark").exists()),
                                  reason="set BRIGHT_ROOT to a BRIGHT checkout")


class RangeHandler(SimpleHTTPRequestHandler):
    """Static files with single-range support, enough for HTTP range reads."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        rng = self.headers.get("Range")
        if not rng:
            return super().do_GET()
        data = Path(self.translate_path(self.path)).read_bytes()
        start, end = (int(x) for x in rng.removeprefix("bytes=").split("-"))
        body = data[start:end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server(tmp_path):
    """Serves tmp_path/www over HTTP; yields (root directory, base URL)."""
    root = tmp_path / "www"
    root.mkdir()
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


class FixedModel(nn.Module):
    """Predicts 'destroyed' on the left half and 'intact' on the right half of every tile."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(1))

    def forward(self, pre, post):
        b, _, h, w = pre.shape
        logits = torch.zeros(b, 4, h, w) + self.w
        logits[:, 3, :, : w // 2] = 10.0
        logits[:, 1, :, w // 2:] = 10.0
        return {"dam": logits}


def make_tile(root: Path, tile: str, size: int = 16) -> None:
    """A tile with a destroyed building (left), an intact one (right) and a third, intact one below it."""
    target = np.zeros((size, size), np.uint8)
    target[2:6, 2:6] = 3
    target[2:6, 10:14] = 1
    for folder, suffix, arr in [("pre-event", "_pre_disaster.tif", np.zeros((size, size, 3), np.uint8)),
                                ("post-event", "_post_disaster.tif", np.zeros((size, size), np.uint8)),
                                ("target", "_building_damage.tif", target)]:
        (root / folder).mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(root / folder / f"{tile}{suffix}")
    (root / "target_instance_level").mkdir(exist_ok=True)
    doc = {"images": [{"sample_id": tile, "width": size, "height": size}],
           "annotations": [{"id": 1, "category_id": 3, "segmentation": [[2, 2, 6, 2, 6, 6, 2, 6]]},
                           {"id": 2, "category_id": 1, "segmentation": [[10, 2, 14, 2, 14, 6, 10, 6]]},
                           {"id": 3, "category_id": 1, "segmentation": [[10, 8, 14, 8, 14, 12, 10, 12]]}]}
    (root / "target_instance_level" / f"{tile}_instance_damage.json").write_text(json.dumps(doc))
