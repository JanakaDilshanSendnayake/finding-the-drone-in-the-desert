"""Step 3: score every patch by how unusual it is.

Run:  uv run python -m drone_finder.anomaly

A patch's score is its distance to the centre of its K nearest neighbours among the
other scan photos: common things (sand, bushes) have close neighbours, rare ones don't.
Neighbours come from a random sample of patches, because comparing 205 million patches
with each other is not practical.

Writes data/anomaly/<split>/<name>.npy (217x289 scores) and data/anomaly.parquet (the
most unusual spots in each photo). The blind test is not scored here.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image
from tqdm import tqdm

from .config import ANOMALY, ANOMALY_HITS, INDEX, PCA
from .embed import PATCH, feature_path, prefetch, save

BANK = 100_000  # comparison sample; 300,000 was 3x slower and no better at finding planes
K = 100
SPOTS = 5  # unusual places kept per photo
HEAT = (0.62, 0.78)  # drawn as transparent and as solid; about 10% and 0.01% of patches score higher
APART = 4  # patches; spots closer than this count as one


def load_scale() -> torch.Tensor:
    with np.load(PCA) as f:
        return torch.as_tensor(f["scale"], device="cuda")


def unit(q: np.ndarray, scale: torch.Tensor) -> torch.Tensor:
    z = torch.from_numpy(q).cuda().float() * scale
    return torch.nn.functional.normalize(z, dim=-1)


class Bank:
    """A random sample with the same number of patches from every photo."""

    def __init__(self, ids: list[str], size: int, scale: torch.Tensor):
        self.each = size // len(ids)
        self.position = {image_id: n for n, image_id in enumerate(ids)}

        def sample(image_id):
            rng = np.random.default_rng(self.position[image_id])
            q = np.load(feature_path(image_id), mmap_mode="r").reshape(-1, 128)
            return q[np.sort(rng.choice(len(q), self.each, replace=False))]

        with ThreadPoolExecutor(6) as pool:
            self.patches = unit(np.concatenate(list(pool.map(sample, ids))), scale).half()

    def score(self, z: torch.Tensor, image_id: str, k: int = K) -> torch.Tensor:
        """z: (rows, cols, 128) unit features. A photo is never compared with itself."""
        own = self.position.get("scans/" + image_id.split("/", 1)[1])
        flat, out = z.flatten(0, 1), []
        for x in flat.split(8192):
            similarity = x.half() @ self.patches.T
            if own is not None:
                similarity[:, own * self.each : (own + 1) * self.each] = -2
            nearest = similarity.topk(k, dim=1, sorted=False).indices
            out.append((x - self.patches[nearest].float().mean(1)).norm(dim=-1))
        return torch.cat(out).reshape(z.shape[:2])


def spots(score: torch.Tensor, n: int = SPOTS) -> list[tuple[float, int, int]]:
    """The n highest peaks as (score, x, y), in full-resolution pixels."""
    size = 2 * APART + 1
    highest = torch.nn.functional.max_pool2d(score[None, None], size, 1, APART)[0, 0]
    peaks = torch.where(score == highest, score, -1.0)
    values, where = peaks.flatten().topk(n)
    return [
        (v, i % score.shape[1] * PATCH, i // score.shape[1] * PATCH)
        for v, i in zip(values.tolist(), where.tolist())
    ]


def score_path(image_id: str) -> Path:
    return ANOMALY / f"{image_id}.npy"


def heatmap(image_id: str, _point=None) -> Image.Image:
    """Orange where unusual, see-through where ordinary. Same scale for every photo."""
    s = np.load(score_path(image_id)).astype(np.float32)
    rgba = np.zeros((*s.shape, 4), np.uint8)
    rgba[..., :3] = (255, 96, 0)
    rgba[..., 3] = np.clip((s - HEAT[0]) / (HEAT[1] - HEAT[0]), 0, 1) * 255
    return Image.fromarray(rgba)


def score_in_box(image_id: str, box: list[int]) -> float:
    """The highest score inside [x, y, w, h]."""
    x, y, w, h = box
    s = np.load(score_path(image_id), mmap_mode="r")
    return float(s[y // PATCH : (y + h - 1) // PATCH + 1, x // PATCH : (x + w - 1) // PATCH + 1].max())


def main() -> None:
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb")
    scans = rgb.filter(pl.col("split") == "scans")["id"].to_list()
    todo = rgb.filter(pl.col("split") == "synthetic")["id"].to_list() + scans
    missing = [i for i in todo if not feature_path(i).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} photos have no features; run drone_finder.embed first.")

    started, scale = time.perf_counter(), load_scale()
    bank = Bank(scans, BANK, scale)
    rows = []
    with ThreadPoolExecutor(6) as pool:
        read = lambda i: np.load(feature_path(i))
        for image_id, q in tqdm(prefetch(pool, read, todo), total=len(todo), unit="photo"):
            score = bank.score(unit(q, scale), image_id)
            if not score.isfinite().all():
                raise RuntimeError(f"{image_id}: invalid scores")
            save(score_path(image_id), score.half().cpu().numpy())
            rows += [(image_id, n, *spot) for n, spot in enumerate(spots(score))]
    hits = pl.DataFrame(rows, schema=["id", "spot", "score", "x", "y"], orient="row")
    hits.sort("score", descending=True).write_parquet(ANOMALY_HITS)
    print(f"scored {len(todo)} photos in {(time.perf_counter() - started) / 60:.1f} min")


if __name__ == "__main__":
    main()
