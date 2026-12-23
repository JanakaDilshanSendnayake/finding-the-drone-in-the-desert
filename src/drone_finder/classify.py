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
from .config import CLASSIFIER, CLASSIFIER_TEST, DETECTIONS, INDEX
from .embed import PATCH, TILE, Compressor, dino_tiles, feature_path, load_model, load_photo, prefetch, spread

SIZES = (30, 140)  # px, longest side
MAX_ENLARGE = 2.5  # the small cut-outs turn to mush beyond this
PASTES = 100  # per plane
ROUNDS = 3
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
    mask = Path(path).with_name(Path(path).stem + "_mask.png")
    plane.putalpha(Image.open(mask).getchannel("A").crop(area))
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


def make_examples(planes: list[dict], grounds: list[str], paths: dict, seed: int) -> dict:
    """Patch features with weight, plane index and label; each paste counts equally."""
    model, compressor = load_model(), Compressor.load()
    scale, rng = load_scale(), np.random.default_rng(seed)
    cutouts = [cut_out(p["path"], p["box"]) for p in planes]
    jobs = np.array([n for n in range(len(planes)) for _ in range(PASTES)])
    rng.shuffle(jobs)
    grounds = spread(grounds, len(jobs) // 5)

    def features(tile: np.ndarray) -> torch.Tensor:
        _, _, tokens = next(iter(dino_tiles(model, torch.from_numpy(tile))))
        x = torch.nn.functional.normalize(tokens - compressor.bias, dim=-1)
        return unit(compressor.encode(x).cpu().numpy(), scale).flatten(0, 1)

    x, y, w, who = [], [], [], []
    with ThreadPoolExecutor(6) as pool:
        photos = prefetch(pool, lambda i: load_photo(paths[i]).numpy(), grounds)
        for n, (_, photo) in enumerate(tqdm(photos, total=len(grounds), desc="pasting")):
            for plane in jobs[n * 5 : n * 5 + 5]:
                top, left = (int(rng.integers(0, v - SIDE)) for v in photo.shape[:2])
                ground = photo[top : top + SIDE, left : left + SIDE].copy()
                tile, cover = paste(ground, cutouts[plane], rng)
                cover = torch.from_numpy(cover).flatten().cuda()
                with_plane, without = features(tile), features(ground)
                on = cover >= min(0.5, cover.max().item())
                off = (cover == 0).nonzero()[:, 0]
                off = off[torch.randperm(len(off), device="cuda")[:60]]
                for part, label in ((with_plane[on], 1), (without[on], 0), (with_plane[off], 0)):
                    x.append(part)
                    y += [label] * len(part)
                    w += [(1 if label else 0.5) / len(part)] * len(part)
                    who += [int(plane)] * len(part)
    return {
        "x": torch.cat(x), "y": torch.tensor(y, device="cuda").float(),
        "w": torch.tensor(w, device="cuda").float(), "who": torch.tensor(who, device="cuda"),
    }


def training_half(scans: list[str], planes: list[dict]) -> np.ndarray:
    """Half the scans are for training the test classifiers, half for judging them. The
    photos the fakes were made from are always in the judging half."""
    sources = {"scans/" + p["id"].split("/")[1] for p in planes}
    chosen = np.random.default_rng(0).random(len(scans)) < 0.5
    return chosen & np.array([i not in sources for i in scans])


# ---- fitting and scoring ----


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


def main() -> None:
    started = time.perf_counter()
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("split") != "blind_test")
    planes = rgb.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    scans = rgb.filter(pl.col("split") == "scans")["id"].to_list()
    paths, scale = dict(zip(rgb["id"], rgb["path"])), load_scale()

    in_training = training_half(scans, planes)
    train_half = torch.tensor(in_training, device="cuda")
    half_ids = [i for i, t in zip(scans, in_training) if t]

    torch.manual_seed(0)
    examples = make_examples(planes, half_ids, paths, seed=1)

    # Which planes each model must NOT see. The last model is the real one and sees all.
    designs = [design_of(p["id"]) for p in planes]
    hidden = [{n} for n in range(len(planes))]
    hidden += [{n for n, d in enumerate(designs) if d == name} for name in DESIGNS]
    hidden += [set()]
    final = len(hidden) - 1

    def ordinary(image_id):
        r = np.random.default_rng(scans.index(image_id))
        q = np.load(feature_path(image_id), mmap_mode="r").reshape(-1, 128)
        return q[r.choice(len(q), 60, replace=False)]

    with ThreadPoolExecutor(6) as pool:
        background = unit(np.stack(list(pool.map(ordinary, scans))), scale)

    mistakes = [[] for _ in hidden]
    fake = {p["id"]: unit(np.load(feature_path(p["id"])), scale) for p in planes}
    results = []
    for step in range(ROUNDS + 1):
        thetas = []
        for m, hide in enumerate(hidden):
            keep = ~torch.isin(examples["who"], torch.tensor(sorted(hide), device="cuda"))
            usual = (background if m == final else background[train_half]).flatten(0, 1)
            n_pos = examples["w"][keep & (examples["y"] == 1)].sum()
            parts = [(examples["x"][keep], examples["y"][keep], examples["w"][keep])]
            for extra in [usual, *([torch.cat(mistakes[m])] if mistakes[m] else [])]:
                n = len(extra)
                parts.append((extra.float(), torch.zeros(n, device="cuda"), torch.full((n,), n_pos / n, device="cuda")))
            thetas.append(fit(*(torch.cat(c) for c in zip(*parts))))
        thetas = torch.stack(thetas)
        values, places, features = sweep(scans, thetas, scale, f"round {step}")

        for n, plane in enumerate(planes):
            x, y, w, h = plane["box"]
            grid = score_grid(fake[plane["id"]], thetas)
            area = grid[:, y // PATCH : (y + h - 1) // PATCH + 1, x // PATCH : (x + w - 1) // PATCH + 1]
            for test, m in (("new angle", n), ("new design", len(planes) + list(DESIGNS).index(designs[n]))):
                score = area[m].max()
                judged = values[~train_half, m, 0]
                results.append({
                    "id": plane["id"], "design": designs[n], "test": test, "round": step,
                    "score": score.item(), "ahead": int((judged > score).sum()), "judged": len(judged),
                })
        table = pl.DataFrame(results).filter(pl.col("round") == step)
        for test in ("new angle", "new design"):
            ahead = table.filter(pl.col("test") == test)["ahead"]
            print(f"round {step}, {test}: scans ranked above each plane {ahead.to_list()}, median {ahead.median():.0f} of {len(judged)}")
        if step < ROUNDS:
            for m in range(len(hidden)):
                f = features[:, m] if m == final else features[train_half, m]
                mistakes[m].append(f[:, :5].flatten(0, 1))

    tmp = CLASSIFIER.with_suffix(".tmp.npz")
    np.savez(tmp, thetas=thetas.cpu().numpy(), ids=[p["id"] for p in planes])
    tmp.replace(CLASSIFIER)
    pl.DataFrame(results).write_parquet(CLASSIFIER_TEST)
    v, p = values[:, final].cpu().numpy(), places[:, final].cpu().numpy()
    pl.DataFrame({
        "id": np.repeat(scans, SPOTS), "spot": np.tile(np.arange(SPOTS), len(scans)),
        "score": v.ravel(), "x": p.ravel() % 289 * PATCH, "y": p.ravel() // 289 * PATCH,
    }).filter(pl.col("score").is_finite()).sort("score", descending=True).write_parquet(DETECTIONS)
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
