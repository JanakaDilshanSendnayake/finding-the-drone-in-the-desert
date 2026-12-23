"""Look at DINOv3 features, and find patches that resemble a chosen one."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
from PIL import Image

from .config import PCA
from .embed import PATCH, feature_path, prefetch


def _scale() -> np.ndarray:
    with np.load(PCA) as f:
        return f["scale"]


def patch_at(point) -> tuple[int, int]:
    """(row, col) of the patch under a full-resolution pixel (x, y)."""
    return min(int(point[1]) // PATCH, 216), min(int(point[0]) // PATCH, 288)


def feature_colours(image_id: str) -> Image.Image:
    """The three strongest components as red, green, blue. Same colour = similar content."""
    top = np.load(feature_path(image_id), mmap_mode="r")[..., :3].astype(np.float32)
    return Image.fromarray(np.clip(top * 1.6 + 128, 0, 255).astype(np.uint8))


def similarity(image_id: str, point) -> np.ndarray:
    """Cosine similarity (-1 to 1) of every patch in a photo to the one at `point`."""
    z = np.load(feature_path(image_id)) * _scale()
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return z @ z[patch_at(point)]


def similarity_overlay(image_id: str, point) -> Image.Image:
    """Yellow where similar, see-through where not."""
    s = similarity(image_id, point)
    rgba = np.zeros((*s.shape, 4), np.uint8)
    rgba[..., :3] = (255, 221, 0)
    rgba[..., 3] = np.clip((s - 0.3) / 0.6, 0, 1) * 255
    return Image.fromarray(rgba)


def overlay(image_id: str, point=None) -> Image.Image:
    return similarity_overlay(image_id, point) if point else feature_colours(image_id)


def search_all(image_id: str, point, among: list[str], progress=None) -> pl.DataFrame:
    """The best-matching patch in each photo of `among`, most similar first."""
    import torch

    scale = torch.as_tensor(_scale(), device="cuda")
    query = torch.as_tensor(np.load(feature_path(image_id))[patch_at(point)], device="cuda") * scale
    query = query / query.norm()
    hits = []
    with ThreadPoolExecutor(6) as pool:
        for other, q in prefetch(pool, lambda i: np.load(feature_path(i)), among, ahead=24):
            z = torch.from_numpy(q).cuda() * scale
            s = (z @ query) / z.norm(dim=-1)
            hits.append(torch.stack([s.max(), s.argmax().float()]))
            if progress:
                progress.update()
    score, where = torch.stack(hits).cpu().numpy().T
    row, col = np.divmod(where.astype(int), 289)
    return pl.DataFrame(
        {"id": among, "similarity": score, "x": col * PATCH, "y": row * PATCH}
    ).sort("similarity", descending=True)
