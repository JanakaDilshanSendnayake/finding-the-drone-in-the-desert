"""Step 4: train a plane detector on pasted-in planes.

Run:  uv run python -m drone_finder.classify

1. Cut out the ten fake planes and paste them, 30-140 px long, at random angles and
   brightness onto random scan backgrounds. DINOv3 sees each background with and
   without the plane, so the classifier learns the plane and not the place.
2. Fit logistic regression on single patches: plane or not.
3. Run it over the scans. They contain no plane, so its best "finds" are mistakes: add
   them as negatives and refit, ROUNDS times.

Testing: a plane is scored by a classifier that never saw it, against scans that
classifier never trained on. Several fake planes are one design at different angles, so
"new design" also leaves out every plane of the same design, which is the harder and more
realistic test. The blind-test photos are not touched.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image, ImageEnhance
from tqdm import tqdm

from .anomaly import load_scale, unit
from .config import CLASSIFIER, CLASSIFIER_TEST, DETECTIONS, EXAMPLES, INDEX, MINED
from .embed import PATCH, TILE, Compressor, dino_tiles, feature_path, load_model, load_photo, prefetch, spread
from .index import mask_path

SIZES = (30, 140)  # px, longest side
MAX_ENLARGE = 2.5  # the small cut-outs turn to mush beyond this
PASTES = 100  # per plane
OFF_PLANE = 60  # ordinary patches sampled from each pasted tile
ROUNDS = 3
HARDEST = 5  # false alarms taken per photo in each round
SPOTS = 10  # detections kept per photo
APART = 4  # patches; closer detections count as one
SIDE = TILE * PATCH

# Judged by eye from the ten cut-outs.
DESIGNS = {
    "small dart": ["9D94F5E0", "9E1B6036", "C5459E9A", "S1008025", "S1008437"],
    "panelled jet": ["8006982E", "9DA8BDBC", "S1006196", "S1008057"],
    "detailed jet": ["S1005983"],
}


def design_of(image_id: str) -> str:
    short = image_id.split("/")[1][:8]
    return next(name for name, members in DESIGNS.items() if short in members)


# ---- making training examples ----


def cut_out(path: str, box: list[int]) -> Image.Image:
    x, y, w, h = box
    area = (x, y, x + w, y + h)
    plane = Image.open(path).convert("RGB").crop(area)
    plane.putalpha(Image.open(mask_path(Path(path))).getchannel("A").crop(area))
    return plane


def paste(ground: np.ndarray, plane: Image.Image, rng) -> tuple[np.ndarray, np.ndarray]:
    """Returns the new tile and the fraction of each patch the plane covers."""
    largest = min(SIZES[1], max(plane.size) * MAX_ENLARGE)
    size = np.exp(rng.uniform(np.log(SIZES[0]), np.log(largest)))
    if rng.random() < 0.5:
        plane = plane.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    plane = plane.rotate(rng.uniform(0, 360), Image.Resampling.BICUBIC, expand=True)
    plane = plane.crop(plane.getchannel("A").getbbox())
    k = size / max(plane.size)
    plane = plane.resize([max(4, round(v * k)) for v in plane.size], Image.Resampling.LANCZOS)
    alpha = plane.getchannel("A")
    plane = ImageEnhance.Brightness(plane.convert("RGB")).enhance(rng.uniform(0.7, 1.4))
    at = tuple(int(rng.integers(0, SIDE - v)) for v in plane.size)

    tile, cover = Image.fromarray(ground), Image.new("L", (SIDE, SIDE))
    tile.paste(plane, at, alpha)
    cover.paste(alpha, at)
    cover = np.asarray(cover, np.float32).reshape(TILE, PATCH, TILE, PATCH).mean((1, 3)) / 255
    return np.array(tile), cover


def plane_patches(cover: torch.Tensor) -> torch.Tensor:
    """Positives: patches at least half covered, or the best one if the plane is tiny."""
    return cover >= min(0.5, cover.max().item())


def tile_features(tile: np.ndarray, model, compressor: Compressor, scale) -> torch.Tensor:
    """The same path as the stored features, including the loss from int8 compression."""
    _, _, tokens = next(iter(dino_tiles(model, torch.from_numpy(tile))))
    x = torch.nn.functional.normalize(tokens - compressor.bias, dim=-1)
    return unit(compressor.encode(x).cpu().numpy(), scale).flatten(0, 1)


def make_examples(planes: list[dict], grounds: list[str], paths: dict, seed: int) -> dict:
    """Patch features x, labels y, weights w, and `who`: the plane each came from."""
    model, compressor, scale = load_model(), Compressor.load(), load_scale()
    rng = np.random.default_rng(seed)
    cutouts = [cut_out(p["path"], p["box"]) for p in planes]
    jobs = np.repeat(np.arange(len(planes)), PASTES)
    rng.shuffle(jobs)

    x, y, w, who = [], [], [], []
    for plane, ground in zip(jobs, random_tiles(grounds, paths, len(jobs), rng)):
        tile, cover = paste(ground, cutouts[plane], rng)
        cover = torch.from_numpy(cover).flatten().cuda()
        with_plane = tile_features(tile, model, compressor, scale)
        without = tile_features(ground, model, compressor, scale)
        on = plane_patches(cover)
        off = (cover == 0).nonzero()[:, 0]
        off = off[torch.randperm(len(off), device="cuda")[:OFF_PLANE]]
        # Negatives: the same ground before pasting, and the rest of the pasted tile.
        for part, label in ((with_plane[on], 1), (without[on], 0), (with_plane[off], 0)):
            x.append(part)
            y += [label] * len(part)
            w += [(1 if label else 0.5) / len(part)] * len(part)  # each paste counts equally
            who += [int(plane)] * len(part)
    return {
        "x": torch.cat(x), "y": torch.tensor(y, device="cuda").float(),
        "w": torch.tensor(w, device="cuda").float(), "who": torch.tensor(who, device="cuda"),
    }


def random_tiles(grounds: list[str], paths: dict, count: int, rng, per_photo: int = 5):
    grounds = spread(grounds, count // per_photo)
    with ThreadPoolExecutor(6) as pool:
        photos = prefetch(pool, lambda i: load_photo(paths[i]).numpy(), grounds)
        for _, photo in tqdm(photos, total=len(grounds), desc="pasting"):
            for _ in range(per_photo):
                top, left = (int(rng.integers(0, v - SIDE)) for v in photo.shape[:2])
                yield photo[top : top + SIDE, left : left + SIDE].copy()


def ordinary_patches(scans: list[str], scale, each: int = 60) -> torch.Tensor:
    """Random patches from every scan, shape (photos, each, 128)."""

    def sample(n):
        q = np.load(feature_path(scans[n]), mmap_mode="r").reshape(-1, 128)
        return q[np.random.default_rng(n).choice(len(q), each, replace=False)]

    with ThreadPoolExecutor(6) as pool:
        return unit(np.stack(list(pool.map(sample, range(len(scans))))), scale)


# ---- keeping training and testing apart ----


def held_out_folds(planes: list[dict]) -> list[set[int]]:
    """The planes each model must NOT see: one plane, then one design, then none.
    The last model is the one actually used for searching."""
    designs = [design_of(p["id"]) for p in planes]
    one_plane = [{n} for n in range(len(planes))]
    one_design = [{n for n, d in enumerate(designs) if d == name} for name in DESIGNS]
    return one_plane + one_design + [set()]


def training_half(scans: list[str], planes: list[dict]) -> np.ndarray:
    """Half the scans are for training the test classifiers, half for judging them. The
    photos the fakes were made from are always in the judging half."""
    sources = {"scans/" + p["id"].split("/")[1] for p in planes}
    chosen = np.random.default_rng(0).random(len(scans)) < 0.5
    return chosen & np.array([i not in sources for i in scans])


# ---- fitting and scoring ----


def training_set(examples: dict, hidden: set[int], background, mistakes: list) -> tuple:
    """Pasted examples minus the hidden planes, plus ordinary patches and past mistakes.
    Each of those negative groups weighs as much as all the positives together."""
    keep = ~torch.isin(examples["who"], torch.tensor(sorted(hidden), device="cuda"))
    x, y, w = (examples[k][keep] for k in "xyw")
    groups = [background.flatten(0, 1)] + ([torch.cat(mistakes)] if mistakes else [])
    positives = w[y == 1].sum()
    for g in groups:
        x = torch.cat([x, g.float()])
        y = torch.cat([y, torch.zeros(len(g), device="cuda")])
        w = torch.cat([w, torch.full((len(g),), positives / len(g), device="cuda")])
    return x, y, w


def fit(x, y, w) -> torch.Tensor:
    """Weighted logistic regression. Returns 128 weights and a bias term."""
    w = torch.where(y == 1, w / w[y == 1].sum(), w / w[y == 0].sum())
    theta = torch.zeros(x.shape[1] + 1, device="cuda", requires_grad=True)
    opt = torch.optim.LBFGS([theta], max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        errors = torch.nn.functional.binary_cross_entropy_with_logits(
            x @ theta[:-1] + theta[-1], y, weight=w, reduction="sum"
        )
        total = errors + 1e-4 * theta[:-1].square().sum()
        total.backward()
        return total

    opt.step(loss)
    return theta.detach()


def top_spots(score: torch.Tensor, n: int):
    """score: (models, rows, cols). Values and flat positions of the n best peaks each."""
    highest = torch.nn.functional.max_pool2d(score[None], 2 * APART + 1, 1, APART)[0]
    return torch.where(score == highest, score, -torch.inf).flatten(1).topk(n)


def score_grid(z: torch.Tensor, thetas: torch.Tensor) -> torch.Tensor:
    return (z @ thetas[:, :-1].T + thetas[:, -1]).permute(2, 0, 1)


def sweep(ids: list[str], thetas: torch.Tensor, scale, desc: str):
    """Best spots of every model in every photo: scores, positions and their features."""
    values, places, features = [], [], []
    with ThreadPoolExecutor(6) as pool:
        read = lambda i: np.load(feature_path(i))
        for _, q in tqdm(prefetch(pool, read, ids, ahead=24), total=len(ids), desc=desc):
            z = unit(q, scale)
            v, p = top_spots(score_grid(z, thetas), SPOTS)
            values.append(v), places.append(p), features.append(z.flatten(0, 1)[p].half())
    return torch.stack(values), torch.stack(places), torch.stack(features)


def mine_and_refit(examples: dict, folds: list[set[int]], background, scans, train_half, scale):
    """Fit every fold, search the scans, add its top false alarms as negatives, repeat.
    Test folds only mine the training half; the last model mines every scan.
    Yields (round, thetas, scores, places) after each search."""
    everything = torch.ones_like(train_half)
    allowed = [train_half] * (len(folds) - 1) + [everything]
    mistakes = [[] for _ in folds]
    for step in range(ROUNDS + 1):
        thetas = torch.stack([
            fit(*training_set(examples, hidden, background[seen], wrong))
            for hidden, seen, wrong in zip(folds, allowed, mistakes)
        ])
        scores, places, features = sweep(scans, thetas, scale, f"round {step}")
        yield step, thetas, scores, places
        for m, seen in enumerate(allowed):
            mistakes[m].append(features[seen, m, :HARDEST].flatten(0, 1))


def evaluate(planes: list[dict], thetas: torch.Tensor, scores: torch.Tensor, train_half, scale) -> list[dict]:
    """How many unseen scans contain something that outscores each held-out plane?"""
    best_per_scan = scores[~train_half, :, 0]  # (judged scans, models)
    results = []
    for n, plane in enumerate(planes):
        x, y, w, h = plane["box"]
        grid = score_grid(unit(np.load(feature_path(plane["id"])), scale), thetas)
        area = grid[:, y // PATCH : (y + h - 1) // PATCH + 1, x // PATCH : (x + w - 1) // PATCH + 1]
        design = design_of(plane["id"])
        for test, m in (("new angle", n), ("new design", len(planes) + list(DESIGNS).index(design))):
            score = area[m].max()
            results.append({
                "id": plane["id"], "design": design, "test": test, "score": score.item(),
                "ahead": int((best_per_scan[:, m] > score).sum()), "judged": len(best_per_scan),
            })
    return results


def as_detections(scans: list[str], scores: torch.Tensor, places: torch.Tensor) -> pl.DataFrame:
    """scores, places: (photos, spots) from one model. Best first."""
    v, p = scores.flatten().cpu().numpy(), places.flatten().cpu().numpy()
    spots = scores.shape[1]
    return pl.DataFrame({
        "id": np.repeat(scans, spots), "spot": np.tile(np.arange(spots), len(scans)),
        "score": v, "x": p % 289 * PATCH, "y": p // 289 * PATCH,
    }).filter(pl.col("score").is_finite()).sort("score", descending=True)


def main() -> None:
    started = time.perf_counter()
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("split") != "blind_test")
    planes = rgb.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    scans = rgb.filter(pl.col("split") == "scans")["id"].to_list()
    paths, scale = dict(zip(rgb["id"], rgb["path"])), load_scale()

    in_training = training_half(scans, planes)
    train_half = torch.tensor(in_training, device="cuda")
    torch.manual_seed(0)
    examples = make_examples(planes, [i for i, t in zip(scans, in_training) if t], paths, seed=1)
    background = ordinary_patches(scans, scale)
    folds = held_out_folds(planes)

    results, mined = [], []
    for step, thetas, scores, places in mine_and_refit(examples, folds, background, scans, train_half, scale):
        found = evaluate(planes, thetas, scores, train_half, scale)
        results += [{**r, "round": step} for r in found]
        detections = as_detections(scans, scores[:, -1], places[:, -1])
        mined.append(detections.head(100).with_columns(round=pl.lit(step)))
        for test in ("new angle", "new design"):
            ahead = [r["ahead"] for r in found if r["test"] == test]
            print(f"round {step}, {test}: scans ranked above each plane {ahead}, median {np.median(ahead):.0f} of {found[0]['judged']}")

    tmp = CLASSIFIER.with_suffix(".tmp.npz")
    np.savez(tmp, thetas=thetas.cpu().numpy(), ids=[p["id"] for p in planes])
    tmp.replace(CLASSIFIER)
    np.savez(
        EXAMPLES, x=examples["x"].half().cpu().numpy(), **{k: examples[k].cpu().numpy() for k in ("y", "w", "who")},
        background=background.half().cpu().numpy(), train_half=in_training,
    )
    pl.DataFrame(results).write_parquet(CLASSIFIER_TEST)
    pl.concat(mined).write_parquet(MINED)
    detections.write_parquet(DETECTIONS)
    print(f"done in {time.perf_counter() - started:.0f} s")


def plane_score(image_id: str) -> np.ndarray:
    """Score of every patch. A fake plane's photo uses the classifier that never saw it."""
    with np.load(CLASSIFIER) as f:
        ids, thetas = f["ids"].tolist(), f["thetas"]
    theta = thetas[ids.index(image_id) if image_id in ids else -1]
    from .search import _scale

    z = np.load(feature_path(image_id)) * _scale()
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    return z @ theta[:-1] + theta[-1]


def plane_heatmap(image_id: str, _point=None) -> Image.Image:
    """Orange where the classifier leans towards "plane" (score above 0)."""
    s = plane_score(image_id)
    rgba = np.zeros((*s.shape, 4), np.uint8)
    rgba[..., :3] = (255, 96, 0)
    rgba[..., 3] = np.clip(s / 8, 0, 1) * 255
    return Image.fromarray(rgba)


if __name__ == "__main__":
    main()
