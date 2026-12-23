"""Step 1: catalogue every image and make thumbnails.

Run:  uv run python -m drone_finder.index
Writes data/index.parquet (one row per image) and data/thumbs/. Safe to re-run:
existing thumbnails are reused.
"""

import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from tqdm import tqdm

from .config import DATASET, INDEX, OUT, THUMBS

THUMB_SIZE = (384, 384)
SCHEMA = {
    "id": pl.String, "split": pl.String, "kind": pl.String, "capture": pl.String,
    "name": pl.String, "path": pl.String, "thumb": pl.String,
    "width": pl.Int32, "height": pl.Int32, "taken": pl.String,
    "lat": pl.Float64, "lon": pl.Float64, "altitude_m": pl.Float64,
    "brightness": pl.Float64, "detail": pl.Float64,
    "box": pl.List(pl.Int32), "error": pl.String,
}


def find_images() -> list[tuple[str, str, Path]]:
    """(split, capture, path) for every photo. Masks are deliberately excluded."""
    found = [("scans", "scans", p) for p in (DATASET / "scans/scans").iterdir()]
    for folder in sorted((DATASET / "images_with_plane/imports_day3").glob("Map_Capture__*")):
        started = folder.name.split("T")[1][:5].replace("-", ":")
        found += [("blind_test", f"flight {started} UTC", p) for p in folder.iterdir()]
    for folder in DATASET.glob("find_plane_synthetic_data*/find_plane_synthetic_data"):
        found += [("synthetic", "synthetic", p) for p in folder.iterdir()]
    return sorted(f for f in found if f[2].suffix.lower() in {".jpg", ".jpeg"})


def degrees(dms, ref) -> float:
    d, m, s = (float(v) for v in dms)
    return (d + m / 60 + s / 3600) * (-1 if ref in ("S", "W") else 1)


def mask_box(image_path: Path) -> list[int] | None:
    """[x, y, w, h] of the plane. The synthetic masks store it in the ALPHA channel."""
    mask_path = image_path.with_name(image_path.stem + "_mask.png")
    if not mask_path.exists():
        return None
    ys, xs = np.nonzero(np.asarray(Image.open(mask_path).getchannel("A")) > 127)
    x, y = int(xs.min()), int(ys.min())
    return [x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1]


def process(job: tuple[str, str, Path]) -> dict:
    split, capture, path = job
    thumb = THUMBS / split / f"{path.stem}.jpg"
    row = {"id": f"{split}/{path.stem}", "split": split, "capture": capture,
           "name": path.name, "path": str(path), "thumb": str(thumb)}
    try:
        with Image.open(path) as im:
            row["width"], row["height"] = im.size
            row["kind"] = "rgb" if im.width > 1000 else "thermal"
            exif = im.getexif()
            row["taken"] = exif.get(306)
            gps = exif.get_ifd(34853)
            if 2 in gps and 4 in gps:
                row["lat"] = degrees(gps[2], gps.get(1))
                row["lon"] = degrees(gps[4], gps.get(3))
                row["altitude_m"] = float(gps[6]) if 6 in gps else None
            if not thumb.exists():
                im.draft("RGB", THUMB_SIZE)  # decode at reduced size: much faster
                small = im.convert("RGB")
                small.thumbnail(THUMB_SIZE)
                tmp = thumb.with_suffix(".tmp")
                small.save(tmp, "JPEG", quality=82)
                tmp.replace(thumb)
        with Image.open(thumb) as t:
            grey = np.asarray(t.convert("L"), dtype=np.float32)
        row["brightness"] = float(grey.mean())
        # Mean step between neighbouring pixels: low = bare sand, high = scrub/debris.
        row["detail"] = float(
            (np.abs(np.diff(grey, axis=0)).mean() + np.abs(np.diff(grey, axis=1)).mean()) / 2
        )
        if split == "synthetic":
            row["box"] = mask_box(path)
    except Exception as exc:  # keep going, but record it so nothing vanishes silently
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def add_thermal_pairs(df: pl.DataFrame) -> pl.DataFrame:
    """RGB S1009194 is followed by its thermal twin S1009195. UUID names can't be paired."""
    kinds = dict(zip(df["id"], df["kind"]))

    def twin(image_id: str) -> str | None:
        m = re.fullmatch(r"(.*/S)(\d+)", image_id)
        if not m or kinds[image_id] != "rgb":
            return None
        other = f"{m[1]}{int(m[2]) + 1:0{len(m[2])}d}"
        return other if kinds.get(other) == "thermal" else None

    return df.with_columns(pl.Series("thermal_id", [twin(i) for i in df["id"]], dtype=pl.String))


def main() -> None:
    if not DATASET.is_dir():
        raise SystemExit(f"Dataset not found: {DATASET}\nSet DRONE_FINDER_DATASET to its folder.")
    OUT.mkdir(exist_ok=True)
    jobs = find_images()
    for split in {j[0] for j in jobs}:
        (THUMBS / split).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor() as pool:
        rows = list(tqdm(pool.map(process, jobs, chunksize=16), total=len(jobs), unit="img"))

    df = pl.DataFrame(rows, schema=SCHEMA)
    if df["id"].n_unique() != len(df):
        raise SystemExit("Two images share an id; refusing to write an ambiguous index.")
    df = add_thermal_pairs(df)
    df.write_parquet(INDEX)

    for split, kind, n in df.group_by("split", "kind").len().sort("split", "kind").iter_rows():
        print(f"{split:<11} {kind or 'unreadable':<11} {n:>5}")
    print(f"with GPS: {df['lat'].count()} | thermal pairs: {df['thermal_id'].count()}")
    bad = df.filter(pl.col("error").is_not_null())
    if len(bad):
        print(f"{len(bad)} images could not be read:")
        for image_id, error in bad.select("id", "error").iter_rows():
            print(f"  {image_id}: {ascii(error)}")


if __name__ == "__main__":
    main()
