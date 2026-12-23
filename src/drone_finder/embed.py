"""Step 2: DINOv3 features for every 16x16 px patch of every RGB photo.

Try it:   uv run python -m drone_finder.embed --limit 50
Full run: uv run python -m drone_finder.embed

A 4624x3472 photo is exactly 289x217 patches. Raw features (384 half-floats each)
would need about 200 GB, so we keep the top 128 PCA components as 8-bit integers.
DINOv3 also leaks each patch's position within its tile into the feature, which shows
up as a grid. We subtract the average feature per tile position to remove it.
Each photo becomes data/features/<split>/<name>.npy, shape (217, 289, 128).
Interrupted runs resume: finished photos are skipped.
"""

import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import timm
import torch
from PIL import Image
from tqdm import tqdm

from .config import DINO, FEATURES, INDEX, PCA

PATCH = 16
TILE = 40  # patches per tile side (640 px)
MARGIN = 2  # outer patches dropped where tiles meet: they lack context on one side
DIMS = 128
BIAS_PHOTOS = 40  # to measure the tile-position effect
PCA_PHOTOS = 60
MODEL_URL = "https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m"


def load_model() -> torch.nn.Module:
    if not DINO.exists():
        raise SystemExit(f"Missing {DINO}\nDownload model.safetensors from {MODEL_URL}")
    model = timm.create_model(
        "vit_small_patch16_dinov3.lvd1689m", pretrained=True, img_size=TILE * PATCH,
        pretrained_cfg_overlay={"file": str(DINO)},
    )
    return model.eval().cuda()


def load_photo(path: str) -> torch.Tensor:
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.convert("RGB")))


def tile_starts(n: int) -> list[int]:
    """Tile positions, in patches, covering 0..n with overlap; the last one is flush."""
    return [*range(0, n - TILE, TILE - 2 * MARGIN), n - TILE]


@torch.inference_mode()
def dino_tiles(model, photo: torch.Tensor, batch: int = 24):
    """Yields (row, col, tokens) per tile; tokens have shape (TILE, TILE, 384)."""
    rows, cols = photo.shape[0] // PATCH, photo.shape[1] // PATCH
    x = photo.cuda(non_blocking=True)[: rows * PATCH, : cols * PATCH].permute(2, 0, 1).float() / 255
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[:, None, None]
    x = (x - mean) / std

    corners = [(r, c) for r in tile_starts(rows) for c in tile_starts(cols)]
    size = TILE * PATCH
    for i in range(0, len(corners), batch):
        chunk = corners[i : i + batch]
        tiles = torch.stack(
            [x[:, r * PATCH : r * PATCH + size, c * PATCH : c * PATCH + size] for r, c in chunk]
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.forward_features(tiles)[:, model.num_prefix_tokens :]
        tokens = tokens.float().reshape(len(chunk), TILE, TILE, -1)
        yield from ((r, c, t) for (r, c), t in zip(chunk, tokens))


@torch.inference_mode()
def dino_features(model, photo: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Unit-length features, shape (rows, cols, 384), on the GPU."""
    rows, cols = photo.shape[0] // PATCH, photo.shape[1] // PATCH
    out = torch.full((rows, cols, model.num_features), float("nan"), device="cuda")
    for r, c, tokens in dino_tiles(model, photo):
        top, left = (MARGIN if r else 0), (MARGIN if c else 0)
        bottom = TILE - (MARGIN if r + TILE < rows else 0)
        right = TILE - (MARGIN if c + TILE < cols else 0)
        out[r + top : r + bottom, c + left : c + right] = (tokens - bias)[top:bottom, left:right]
    return torch.nn.functional.normalize(out, dim=-1)


class Compressor:
    """PCA to 128 dimensions, then one byte per number. Also holds the position bias."""

    def __init__(self, mean, basis, scale, bias):
        self.mean, self.basis, self.scale, self.bias = (
            torch.as_tensor(v, dtype=torch.float32, device="cuda") for v in (mean, basis, scale, bias)
        )

    @classmethod
    def load(cls) -> "Compressor":
        with np.load(PCA) as f:
            return cls(f["mean"], f["basis"], f["scale"], f["bias"])

    @classmethod
    def fit(cls, x: torch.Tensor, bias: torch.Tensor) -> "Compressor":
        mean = x.mean(0)
        variance, vectors = torch.linalg.eigh(torch.cov((x - mean).T.double()))
        basis = vectors.flip(1)[:, :DIMS].float()
        z = (x - mean) @ basis
        # Clip the rarest 0.1% per component so outliers don't waste the 8-bit range.
        k = int(len(z) * 0.999)
        scale = z.abs().kthvalue(k, dim=0).values / 127
        print(f"PCA keeps {(variance.flip(0)[:DIMS].sum() / variance.sum()).item():.1%} of the variance")
        self = cls(mean, basis, scale, bias)
        tmp = PCA.with_suffix(".tmp.npz")
        np.savez(tmp, mean=mean.cpu(), basis=basis.cpu(), scale=scale.cpu(), bias=bias.cpu())
        tmp.replace(PCA)
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (((x - self.mean) @ self.basis) / self.scale).round().clamp(-127, 127).to(torch.int8)

    def decode(self, q: torch.Tensor) -> torch.Tensor:
        """Back to approximate 384-d unit features."""
        x = (q.float() * self.scale) @ self.basis.T + self.mean
        return torch.nn.functional.normalize(x, dim=-1)


def feature_path(image_id: str) -> Path:
    return FEATURES / f"{image_id}.npy"


def spread(items: list, n: int) -> list:
    return [items[i] for i in np.linspace(0, len(items) - 1, min(n, len(items))).astype(int)]


def prefetch(pool, fn, items, ahead: int = 12):
    """Like pool.map, but only a few photos (48 MB each) wait in memory at once."""
    queue = deque()
    for item in items:
        queue.append((item, pool.submit(fn, item)))
        if len(queue) >= ahead:
            item, future = queue.popleft()
            yield item, future.result()
    for item, future in queue:
        yield item, future.result()


def save(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        np.save(f, array)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only this many scan photos, evenly spread")
    args = parser.parse_args()

    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("error").is_null())
    paths = dict(zip(rgb["id"], rgb["path"]))
    scans = [i for i in paths if i.startswith("scans/")]
    model = load_model()
    read = lambda image_id: load_photo(paths[image_id])

    with ThreadPoolExecutor(6) as pool:
        if PCA.exists():
            compressor = Compressor.load()
        else:  # fitted on scans only, so the blind test influences nothing
            torch.manual_seed(0)
            photos = spread(scans, BIAS_PHOTOS + PCA_PHOTOS)
            rng = np.random.default_rng(0)
            rng.shuffle(photos)
            total, count = 0, 0
            for _, photo in tqdm(prefetch(pool, read, photos[:BIAS_PHOTOS]), total=BIAS_PHOTOS, desc="position bias"):
                for _, _, tokens in dino_tiles(model, photo):
                    total, count = total + tokens, count + 1
            bias = total / count
            bias = bias - bias.mean((0, 1))
            sample = []
            for _, photo in tqdm(prefetch(pool, read, photos[BIAS_PHOTOS:]), total=PCA_PHOTOS, desc="PCA"):
                f = dino_features(model, photo, bias).flatten(0, 1)
                sample.append(f[torch.randperm(len(f), device="cuda")[:8000]])
            compressor = Compressor.fit(torch.cat(sample), bias)

        wanted = spread(scans, args.limit) if args.limit else list(paths)
        todo = [i for i in wanted if not feature_path(i).exists()]
        print(f"{len(wanted) - len(todo)} already done, {len(todo)} to go")
        started, fidelity, writes = time.perf_counter(), [], deque()
        for n, (image_id, photo) in enumerate(tqdm(prefetch(pool, read, todo), total=len(todo), unit="photo")):
            features = dino_features(model, photo, compressor.bias)
            if not features.isfinite().all():
                raise RuntimeError(f"{image_id}: missing or invalid features")
            small = compressor.encode(features)
            if n % 10 == 0:
                fidelity.append((compressor.decode(small) * features).sum(-1).mean().item())
            writes.append(pool.submit(save, feature_path(image_id), small.cpu().numpy()))
            if len(writes) > 12:
                writes.popleft().result()
        for w in writes:
            w.result()
    if todo:
        took = time.perf_counter() - started
        size = sum(feature_path(i).stat().st_size for i in todo) / len(todo)
        print(f"{took / len(todo):.2f} s/photo | {size / 1e6:.1f} MB/photo | "
              f"compressed vs original similarity {np.mean(fidelity):.3f} | "
              f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        print(f"all {len(paths)} photos: about {took / len(todo) * len(paths) / 60:.0f} min, "
              f"{size * len(paths) / 1e9:.0f} GB")


if __name__ == "__main__":
    main()
