"""Website, part 1: public copies of every photo.

Run:  uv run python -m drone_finder.site_photos

Same resolution as the originals, but WebP and without any embedded data such as GPS.
Writes data/site/assets/photos and data/site/assets/thumbs. Interrupted runs resume.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import polars as pl
from PIL import Image
from tqdm import tqdm

from .config import ASSETS, INDEX

WORKERS = 8


def publish(job: tuple[str, str, str]) -> int:
    """Pixels are copied into a new image, so no metadata can come along."""
    image_id, path, thumb = job
    total = 0
    for kind, source, quality in (("photos", path, 80), ("thumbs", thumb, 75)):
        target = ASSETS / kind / f"{image_id}.webp"
        if not target.exists():
            with Image.open(source) as im:
                pixels = im.convert("RGB")
            clean = Image.new("RGB", pixels.size)
            clean.paste(pixels)
            tmp = target.with_suffix(".tmp")
            clean.save(tmp, "WEBP", quality=quality, method=3)
            os.replace(tmp, target)
        total += target.stat().st_size
    return total


def main() -> None:
    t = pl.read_parquet(INDEX).filter(pl.col("error").is_null())
    for kind in ("photos", "thumbs"):
        for split in t["split"].unique():
            (ASSETS / kind / split).mkdir(parents=True, exist_ok=True)
    jobs = list(t.select("id", "path", "thumb").iter_rows())
    with ProcessPoolExecutor(WORKERS) as pool:
        size = sum(tqdm(pool.map(publish, jobs, chunksize=4), total=len(jobs), unit="img", mininterval=20))
    print(f"{len(jobs)} photos and thumbnails, {size / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
