"""Step 6: the final test. Can the finished system find the real plane?

Run:  uv run python -m drone_finder.blind_test

Searches all 4,130 scan and blind-test photos together with the classifier, close-up size
and description fixed beforehand, and reports where the real plane lands. Nothing here
feeds back into training: changing settings after seeing the answer would make the
result meaningless.
"""

import hashlib
import json

import numpy as np
import polars as pl
import torch

from .anomaly import load_scale, unit
from .classify import SPOTS, score_grid, sweep
from .config import BLIND_SUMMARY, BLIND_TEST, CLASSIFIER, INDEX
from .embed import PATCH, feature_path
from .rerank import CROP, PROMPT, SHORTLIST, embed_places, embed_text, ranks

# The answer: photo S1009194 (named in the original write-up), plane outlined by eye.
PLANE_PHOTO = "blind_test/S1009194"
PLANE_BOX = [2912, 864, 76, 76]


def on_plane(t: pl.DataFrame) -> pl.Series:
    """True for detections whose patch touches the plane."""
    x, y, w, h = PLANE_BOX
    return t.select(
        (pl.col("id") == PLANE_PHOTO)
        & pl.col("x").is_between(x - PATCH, x + w) & pl.col("y").is_between(y - PATCH, y + h)
    ).to_series()


def main() -> None:
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("split") != "synthetic")
    ids, scale = rgb["id"].to_list(), load_scale()
    with np.load(CLASSIFIER) as f:
        theta = torch.tensor(f["thetas"][-1:], device="cuda")

    values, places, _ = sweep(ids, theta, scale, "classifier")
    v, p = values[:, 0].flatten().cpu().numpy(), places[:, 0].flatten().cpu().numpy()
    everything = pl.DataFrame({
        "id": np.repeat(ids, SPOTS), "score": v, "x": p % 289 * PATCH, "y": p // 289 * PATCH,
    }).filter(pl.col("score").is_finite()).sort("score", descending=True)
    photo_order = everything.unique("id", keep="first", maintain_order=True)["id"].to_list()

    top = everything.head(SHORTLIST)
    vectors = embed_places(top.select("id", "x", "y"), dict(zip(rgb["id"], rgb["path"])))[:, 0]
    match = vectors.astype(np.float32) @ embed_text([PROMPT])[0]
    classifier, words = np.arange(1, len(top) + 1), ranks(match)
    top = top.with_columns(
        match=pl.Series(match), classifier=pl.Series(classifier), words=pl.Series(words),
        both=pl.Series(ranks(-(classifier * words).astype(float))),
    ).with_columns(is_plane=on_plane(top))
    top.write_parquet(BLIND_TEST)

    x, y, w, h = PLANE_BOX
    grid = score_grid(unit(np.load(feature_path(PLANE_PHOTO)), scale), theta)[0]
    best = grid[y // PATCH : (y + h - 1) // PATCH + 1, x // PATCH : (x + w - 1) // PATCH + 1].max().item()
    hits = top.filter("is_plane")
    summary = {
        "photos": len(ids), "shortlist": len(top), "description": PROMPT, "close_up_px": CROP,
        "classifier_sha256": hashlib.sha256(CLASSIFIER.read_bytes()).hexdigest(),
        "plane_photo": PLANE_PHOTO, "plane_box": PLANE_BOX, "plane_score": best,
        "detections_ahead_of_plane": int((everything["score"] > best).sum()),
        "photo_rank_by_classifier": photo_order.index(PLANE_PHOTO) + 1,
        "in_shortlist": len(hits) > 0,
        "rank": {k: hits[k].min() for k in ("classifier", "words", "both")},
    }
    BLIND_SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
