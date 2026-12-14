"""Build deterministic 3-slot (full + 2 fixed local windows) 384x384 uint8 view cache.

Verifies exact pixel-level SHA-256 non-overlap across train/dev/test splits.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np
import pandas as pd
from PIL import Image

from cohort import DATA, OUT, SIZE, put, sha


def view_images(image: Image.Image) -> np.ndarray:
    """Return [full, left_local, right_local] resized to (SIZE, SIZE) via bicubic interpolation."""
    w, h = image.size
    side = round(0.75 * min(w, h))
    top = (h - side) // 2
    corners = [min(max(0, round(c * w - side / 2)), w - side) for c in (0.30, 0.70)]
    sources = [image, *[image.crop((x, top, x + side, top + side)) for x in corners]]
    return np.stack([np.asarray(v.resize((SIZE, SIZE), Image.Resampling.BICUBIC)) for v in sources])


def build() -> None:
    frame = pd.read_csv(OUT / "cohort.csv")
    protocol = json.loads((OUT / "protocol.json").read_text("utf-8"))
    assert sha(OUT / "cohort.csv") == protocol["cohort_sha256"]

    cache = DATA / "views_384.npy"
    stamp = OUT / "cache_identity.json"
    if cache.exists() and stamp.exists():
        info = json.loads(stamp.read_text("utf-8"))
        assert info["cohort_sha256"] == protocol["cohort_sha256"] and info["cache_sha256"] == sha(cache)
        return

    DATA.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix(".pending")
    out = np.lib.format.open_memmap(temp, mode="w+", dtype=np.uint8, shape=(len(frame), 3, SIZE, SIZE))

    def convert(name: str) -> np.ndarray:
        path = DATA / "original_png" / name
        with Image.open(path) as image:
            return view_images(image.convert("L"))

    split_by_hash = {}
    with ThreadPoolExecutor(5) as pool:
        for i, pixels in enumerate(pool.map(convert, frame.image)):
            out[i] = pixels
            for image in pixels:
                digest = hashlib.sha256(image.tobytes()).hexdigest()
                role = frame.split.iloc[i]
                assert split_by_hash.setdefault(digest, role) == role, "Identical processed image crosses splits"
            if (i + 1) % 500 == 0:
                print(f"cached {i + 1} / {len(frame)}", flush=True)

    out.flush()
    del out
    temp.replace(cache)
    put(
        stamp.name,
        dict(
            cohort_sha256=protocol["cohort_sha256"],
            cache_sha256=sha(cache),
            shape=[len(frame), 3, SIZE, SIZE],
        ),
    )


if __name__ == "__main__":
    build()
