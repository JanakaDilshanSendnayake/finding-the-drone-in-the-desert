"""Step 5: re-rank the classifier's detections by how well they match a description.

Run:  uv run python -m drone_finder.rerank

CLIP puts pictures and sentences in the same space, so a close-up can be compared with
"a black remote controlled jet plane crashed in the desert". This script embeds a
close-up of each detection once; the notebook can then try any prompt instantly.

Testing: each fake plane competes in a shortlist made by a classifier that never saw its
design, over scans that classifier never trained on. CLIP itself is not trained at all.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache

import numpy as np
import polars as pl
import torch
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from tqdm import tqdm

from .anomaly import load_scale, unit
from .classify import DESIGNS, SPOTS, design_of, score_grid, sweep, training_half
from .config import CLASSIFIER, CLIP_CROPS, DETECTIONS, INDEX
from .embed import PATCH, feature_path, prefetch

PROMPT = "a black remote controlled jet plane crashed in the desert"
SHORTLIST = 6000  # detections kept from all 3,274 scans, as in the original search
CROP = 160  # px, side of the close-ups; 96 and 224 were no better on the fake planes


@cache
def load_clip(device: str = "cuda"):
    import open_clip
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    file = ("timm/vit_base_patch32_clip_224.openai", "open_clip_model.safetensors")
    try:  # looking online first can take over a minute, even when the file is here
        weights = hf_hub_download(*file, local_files_only=True)
    except LocalEntryNotFoundError:
        weights = hf_hub_download(*file)
    # OpenAI trained with "quickgelu"; the plain variant gives subtly wrong scores.
    model = open_clip.create_model("ViT-B-32-quickgelu", pretrained=weights)
    return model.eval().to(device), open_clip.get_tokenizer("ViT-B-32-quickgelu")


@torch.inference_mode()
def embed_text(prompts: list[str], device: str = "cuda") -> np.ndarray:
    model, tokenizer = load_clip(device)
    x = model.encode_text(tokenizer(prompts).to(device)).float()
    return torch.nn.functional.normalize(x, dim=-1).cpu().numpy()


@torch.inference_mode()
def embed_crops(crops: torch.Tensor) -> torch.Tensor:
    """Square uint8 RGB close-ups on the GPU, shape (n, 3, size, size)."""
    model, _ = load_clip()
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device="cuda")[:, None, None]
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device="cuda")[:, None, None]
    out = []
    for x in crops.split(256):
        x = x.float() / 255
        if x.shape[-1] != 224:
            x = torch.nn.functional.interpolate(x, size=224, mode="bicubic", antialias=True).clamp(0, 1)
        out.append(torch.nn.functional.normalize(model.encode_image((x - mean) / std).float(), dim=-1))
    return torch.cat(out)


def close_up(photo: torch.Tensor, x: int, y: int, size: int) -> torch.Tensor:
    """Centred on the patch at (x, y). Near an edge the window shifts inwards, so CLIP
    never sees black borders."""
    rows, cols = photo.shape[1:]
    top = min(max(y + 8 - size // 2, 0), rows - size)
    left = min(max(x + 8 - size // 2, 0), cols - size)
    return photo[:, top : top + size, left : left + size].clone()


def embed_places(places: pl.DataFrame, paths: dict, sizes=(CROP,)) -> np.ndarray:
    """places: id, x, y. Returns (len(places), len(sizes), 512)."""
    out = np.zeros((len(places), len(sizes), 512), np.float16)
    groups = places.with_row_index("n").group_by("id", maintain_order=True).agg("n", "x", "y").to_dicts()
    batches = [groups[i : i + 8] for i in range(0, len(groups), 8)]
    rows, crops = [], [[] for _ in sizes]

    def flush():
        for s, group in enumerate(crops):
            out[rows, s] = embed_crops(torch.stack(group)).cpu().numpy()
            group.clear()
        rows.clear()

    with ThreadPoolExecutor(6) as pool:
        read = lambda batch: [read_file(paths[g["id"]]) for g in batch]
        for batch, files in tqdm(prefetch(pool, read, batches, ahead=6), total=len(batches), desc="close-ups"):
            for g, photo in zip(batch, decode_jpeg(files, mode=ImageReadMode.RGB, device="cuda")):
                rows += g["n"]
                for s, size in enumerate(sizes):
                    crops[s] += [close_up(photo, x, y, size) for x, y in zip(g["x"], g["y"])]
            if len(rows) >= 512:
                flush()
        if rows:
            flush()
    return out


def main() -> None:
    started = time.perf_counter()
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("split") != "blind_test")
    planes = rgb.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    scans = rgb.filter(pl.col("split") == "scans")["id"].to_list()
    paths = dict(zip(rgb["id"], rgb["path"]))
    detections = pl.read_parquet(DETECTIONS).head(SHORTLIST).select("id", "x", "y")

    # One shortlist per hidden design, from the judging half only.
    judging = [i for i, t in zip(scans, training_half(scans, planes)) if not t]
    quota = round(SHORTLIST * len(judging) / len(scans))
    scale = load_scale()
    with np.load(CLASSIFIER) as f:
        thetas = torch.tensor(f["thetas"][len(planes) : len(planes) + len(DESIGNS)], device="cuda")
    values, spots, _ = sweep(judging, thetas, scale, "shortlists")
    shortlists = {}
    for d, name in enumerate(DESIGNS):
        p = spots[:, d].flatten().cpu().numpy()
        shortlists[name] = pl.DataFrame({
            "id": np.repeat(judging, SPOTS), "score": values[:, d].flatten().cpu().numpy(),
            "x": p % 289 * PATCH, "y": p // 289 * PATCH,
        }).sort("score", descending=True).head(quota)

    # Where, and how strongly, the classifier that never saw it responds to each fake plane.
    found = []
    for plane in planes:
        x, y, w, h = plane["box"]
        grid = score_grid(unit(np.load(feature_path(plane["id"])), scale), thetas)
        s = grid[list(DESIGNS).index(design_of(plane["id"]))].cpu().numpy()
        top, left = y // PATCH, x // PATCH
        area = s[top : (y + h - 1) // PATCH + 1, left : (x + w - 1) // PATCH + 1]
        r, c = np.unravel_index(area.argmax(), area.shape)
        found.append({"id": plane["id"], "x": int(left + c) * PATCH, "y": int(top + r) * PATCH, "score": float(area.max())})
    found = pl.DataFrame(found)

    keys = ["id", "x", "y"]
    places = pl.concat(
        [t.select("id", pl.col("x", "y").cast(pl.Int64)) for t in (detections, *shortlists.values(), found)]
    ).unique(maintain_order=True)
    vectors = embed_places(places, paths)
    where = {k: n for n, k in enumerate(places.iter_rows())}
    rows = lambda t: [where[k] for k in t.select(keys).iter_rows()]

    tmp = CLIP_CROPS.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        vectors=vectors[:, 0],
        detections=rows(detections),  # row numbers in vectors, best classifier score first
        shortlists=[rows(shortlists[design_of(i)]) for i in found["id"]],
        planes=rows(found),
        plane_ids=found["id"].to_list(),
        classifier_ranks=[
            int((shortlists[design_of(r["id"])]["score"] > r["score"]).sum()) + 1 for r in found.to_dicts()
        ],
        ids=places["id"].to_list(), x=places["x"].to_numpy(), y=places["y"].to_numpy(),
    )
    tmp.replace(CLIP_CROPS)
    print(f"{len(places)} close-ups, shortlist of {quota} per test")
    for r in test_prompt(embed_text([PROMPT])[0]).iter_rows():
        print(r)
    print(f"done in {time.perf_counter() - started:.0f} s")


# ---- used by the notebook ----


@cache
def _saved() -> dict:
    with np.load(CLIP_CROPS) as f:
        return dict(f)


def ranks(values: np.ndarray) -> np.ndarray:
    """1 = highest."""
    out = np.empty(len(values), int)
    out[np.argsort(-values, kind="stable")] = np.arange(1, len(values) + 1)
    return out


def rank_detections(text: np.ndarray) -> pl.DataFrame:
    """The shortlist with its classifier rank, CLIP rank, and both combined (the product
    of the two ranks, so a detection must do well on both)."""
    f = _saved()
    at = f["detections"]
    match = f["vectors"][at].astype(np.float32) @ text
    clip, classifier = ranks(match), np.arange(1, len(at) + 1)
    return pl.DataFrame({
        "id": f["ids"][at].tolist(), "x": f["x"][at], "y": f["y"][at], "match": match,
        "classifier": classifier, "words": clip, "both": ranks(-(clip * classifier).astype(float)),
    })


def test_prompt(text: np.ndarray) -> pl.DataFrame:
    """Where each fake plane lands in its own fair shortlist, by each way of ranking."""
    f, rows = _saved(), []
    for n, image_id in enumerate(f["plane_ids"].tolist()):
        rivals, before = f["shortlists"][n], int(f["classifier_ranks"][n]) - 1
        row = {"id": image_id, "design": design_of(image_id), "of": len(rivals) + 1}
        if before < len(rivals):  # otherwise the classifier already dropped it
            at = np.insert(rivals, before, f["planes"][n])
            clip = ranks(f["vectors"][at].astype(np.float32) @ text)
            both = ranks(-(clip * np.arange(1, len(at) + 1)).astype(float))
            row |= {"classifier": before + 1, "words": int(clip[before]), "both": int(both[before])}
        else:
            row |= {"classifier": None, "words": None, "both": None}
        rows.append(row)
    return pl.DataFrame(rows, schema_overrides={k: pl.Int64 for k in ("classifier", "words", "both")})


if __name__ == "__main__":
    main()
