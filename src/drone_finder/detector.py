"""An alternative to steps 2-5: one object detector that sees the whole plane.

Run:  uv run python -m drone_finder.detector

Faster R-CNN, pretrained on everyday objects (COCO), learns one new class from fake planes
pasted onto desert tiles. It then reads whole photos at full resolution, with no tiles.

Three guards against fooling ourselves:
- Pasting leaves edges a detector could learn instead of the plane. So scraps of desert are
  pasted the same way and labelled as nothing, and whole tiles are re-compressed as JPEG.
- Each fake plane is judged in its original photo, by a detector that never saw its design,
  against the same 1,614 scans as the classifier. Those scans are never trained on.
- The blind-test photos are not touched here.
"""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import torch
from PIL import Image, ImageDraw, ImageFilter
from torchvision.io import ImageReadMode, decode_jpeg, read_file
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from .classify import DESIGNS, SIDE, cut_out, design_of, paste, training_half
from .config import DETECTOR, INDEX
from .embed import load_photo, prefetch, spread

GROUNDS = 3000  # desert tiles kept in memory to paste onto
STEPS = 1800  # training steps before mining
MORE_STEPS = 900  # and after
BATCH = 8
RATE = 0.005
WITH_PLANE = 0.7  # share of tiles that get a plane
MINED_PHOTOS = 500  # scans searched for false alarms
MINED_SHARE = 0.4  # share of tiles showing one of them in the second round
KEEP = 10  # detections per photo, the same as the classifier
ANCHORS = (16, 32, 64, 128, 256)  # px; half the usual sizes, since planes are 30-140 px


def new_detector() -> torch.nn.Module:
    torch.hub.set_dir(DETECTOR)
    model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1, box_score_thresh=0.0005, box_detections_per_img=KEEP)
    model.rpn.anchor_generator = AnchorGenerator(tuple((a,) for a in ANCHORS), ((0.5, 1.0, 2.0),) * len(ANCHORS))
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model.cuda().to(memory_format=torch.channels_last)


def native_size(model, height: int, width: int) -> None:
    """Stop torchvision from resizing the pictures."""
    model.transform.min_size, model.transform.max_size = (min(height, width),), max(height, width)


# ---- training pictures ----


def paste_scrap(tile: np.ndarray, source: np.ndarray, rng) -> np.ndarray:
    """A random shape cut from another piece of desert: a pasted thing that is no plane."""
    size = int(np.exp(rng.uniform(np.log(30), np.log(140))))
    top, left, y, x = (int(rng.integers(0, SIDE - size)) for _ in range(4))
    piece = Image.fromarray(source[top : top + size, left : left + size])
    piece = Image.eval(piece, lambda v, k=rng.uniform(0.4, 1.4): min(255, int(v * k)))
    angles = np.sort(rng.uniform(0, 2 * np.pi, int(rng.integers(3, 8))))
    radius = rng.uniform(0.25, 0.5, len(angles)) * size
    mask = Image.new("L", (size, size))
    ImageDraw.Draw(mask).polygon([(size / 2 + r * np.cos(a), size / 2 + r * np.sin(a)) for a, r in zip(angles, radius)], fill=255)
    out = Image.fromarray(tile)
    out.paste(piece, (x, y), mask.filter(ImageFilter.GaussianBlur(0.6)))
    return np.array(out)


def training_picture(ground: np.ndarray, other: np.ndarray, cutouts: list, rng, with_plane: bool):
    tile = ground
    for _ in range(int(rng.integers(0, 3))):
        tile = paste_scrap(tile, other, rng)
    boxes = np.zeros((0, 4), np.float32)
    if with_plane:
        before = tile
        tile, _ = paste(before, cutouts[int(rng.integers(len(cutouts)))], rng)
        rows, cols = np.nonzero((tile != before).any(-1))
        boxes = np.array([[cols.min(), rows.min(), cols.max() + 1, rows.max() + 1]], np.float32)
    im = Image.fromarray(tile)
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    file = io.BytesIO()
    im.save(file, "JPEG", quality=int(rng.integers(60, 96)))
    tile = np.array(Image.open(file))
    if rng.random() < 0.5:
        tile = tile[:, ::-1]
        boxes = np.stack([SIDE - boxes[:, 2], boxes[:, 1], SIDE - boxes[:, 0], boxes[:, 3]], 1)
    if rng.random() < 0.5:
        tile = tile[::-1]
        boxes = np.stack([boxes[:, 0], SIDE - boxes[:, 3], boxes[:, 2], SIDE - boxes[:, 1]], 1)
    return torch.from_numpy(tile.copy()), torch.from_numpy(boxes.copy())


def load_grounds(ids: list[str], paths: dict, count: int) -> np.ndarray:
    each = 4
    rng = np.random.default_rng(0)
    tiles = []
    with ThreadPoolExecutor(6) as pool:
        for _, photo in prefetch(pool, lambda i: load_photo(paths[i]).numpy(), spread(ids, count // each)):
            for _ in range(each):
                top, left = (int(rng.integers(0, v - SIDE)) for v in photo.shape[:2])
                tiles.append(photo[top : top + SIDE, left : left + SIDE].copy())
    return np.stack(tiles)


def train(model, grounds: np.ndarray, cutouts: list, steps: int, seed: int, mistakes: np.ndarray | None = None) -> float:
    """Mistakes are tiles around false alarms. They never get a plane, so the whole tile
    says "nothing here"."""
    native_size(model, SIDE, SIDE)
    model.train()
    weights = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(weights, lr=RATE, momentum=0.9, weight_decay=1e-4)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=RATE * 2, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler()

    def batch(step: int):
        rng = np.random.default_rng((seed, step))
        pictures = []
        for _ in range(BATCH):
            other = grounds[int(rng.integers(len(grounds)))]
            if mistakes is not None and rng.random() < MINED_SHARE:
                pictures.append(training_picture(mistakes[int(rng.integers(len(mistakes)))], other, cutouts, rng, False))
            else:
                pictures.append(training_picture(grounds[int(rng.integers(len(grounds)))], other, cutouts, rng, rng.random() < WITH_PLANE))
        return pictures

    recent = []
    with ThreadPoolExecutor(6) as pool:
        for _, pictures in prefetch(pool, batch, range(steps), ahead=16):
            x = [t.cuda(non_blocking=True).permute(2, 0, 1).float() / 255 for t, _ in pictures]
            y = [{"boxes": b.cuda(), "labels": torch.ones(len(b), dtype=torch.int64, device="cuda")} for _, b in pictures]
            with torch.autocast("cuda"):
                loss = sum(model(x, y).values())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(weights, 5.0)
            scaler.step(opt)
            scaler.update()
            plan.step()
            recent.append(loss.detach())
    return torch.stack(recent[-100:]).mean().item()


# ---- searching ----


@torch.inference_mode()
def search(model, ids: list[str], paths: dict, desc: str) -> pl.DataFrame:
    """Every photo whole and at full resolution. Boxes in pixels, best score first."""
    model.eval()
    rows = []
    batches = [ids[i : i + 4] for i in range(0, len(ids), 4)]
    with ThreadPoolExecutor(4) as pool:
        read = lambda batch: [read_file(paths[i]) for i in batch]
        for batch, files in tqdm(prefetch(pool, read, batches, ahead=6), total=len(batches), desc=desc, mininterval=30):
            for i, photo in zip(batch, decode_jpeg(files, mode=ImageReadMode.RGB, device="cuda")):
                native_size(model, *photo.shape[1:])
                with torch.autocast("cuda"):
                    found = model([photo.float() / 255])[0]
                for box, score in zip(found["boxes"].tolist(), found["scores"].tolist()):
                    rows.append((i, score, *box))
    return pl.DataFrame(rows, schema=["id", "score", "x0", "y0", "x1", "y1"], orient="row").sort("score", descending=True)


def false_alarms(found: pl.DataFrame, paths: dict, count: int) -> np.ndarray:
    """Tiles around the strongest finds in photos that contain no plane."""
    rng = np.random.default_rng(0)
    groups = found.head(count).group_by("id", maintain_order=True).agg("x0", "y0", "x1", "y1").to_dicts()
    tiles = []
    with ThreadPoolExecutor(6) as pool:
        for g, photo in prefetch(pool, lambda g: load_photo(paths[g["id"]]).numpy(), groups):
            for x0, y0, x1, y1 in zip(g["x0"], g["y0"], g["x1"], g["y1"]):
                corner = []
                for middle, limit in (((y0 + y1) / 2, photo.shape[0]), ((x0 + x1) / 2, photo.shape[1])):
                    corner.append(int(np.clip(middle - rng.uniform(0.2, 0.8) * SIDE, 0, limit - SIDE)))
                tiles.append(photo[corner[0] : corner[0] + SIDE, corner[1] : corner[1] + SIDE].copy())
    return np.stack(tiles)


def on_box(found: pl.DataFrame, image_id: str, box: list[int]) -> pl.DataFrame:
    """Finds whose centre lies on the plane."""
    x, y, w, h = box
    return found.filter(
        pl.col("id") == image_id,
        ((pl.col("x0") + pl.col("x1")) / 2).is_between(x, x + w),
        ((pl.col("y0") + pl.col("y1")) / 2).is_between(y, y + h),
    )


def build(cutouts: list, grounds: np.ndarray, minable: list[str], paths: dict, seed: int, name: str) -> torch.nn.Module:
    """Train, search plane-free scans, train again on the mistakes."""
    torch.manual_seed(seed)
    model = new_detector()
    first = train(model, grounds, cutouts, STEPS, seed)
    mined = search(model, spread(minable, MINED_PHOTOS), paths, f"{name}: mistakes")
    second = train(model, grounds, cutouts, MORE_STEPS, seed + 100, false_alarms(mined, paths, 1500))
    print(f"{name}: loss {first:.3f}, then {second:.3f} with mistakes", flush=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--speed", action="store_true", help="only measure how fast it runs")
    args = parser.parse_args()
    DETECTOR.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rgb = pl.read_parquet(INDEX).filter(pl.col("kind") == "rgb", pl.col("split") != "blind_test")
    planes = rgb.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    scans = rgb.filter(pl.col("split") == "scans")["id"].to_list()
    paths = dict(zip(rgb["id"], rgb["path"]))
    cutouts = [cut_out(p["path"], p["box"]) for p in planes]
    half = training_half(scans, planes)
    learning, judging = ([i for i, t in zip(scans, half) if t == side] for side in (True, False))

    if args.speed:
        model, grounds = new_detector(), load_grounds(learning, paths, 200)
        t = time.perf_counter(); train(model, grounds, cutouts, 60, 0); print(f"training {60 / (time.perf_counter() - t):.1f} steps/s")
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter(); search(model, judging[:60], paths, "speed"); print(f"search {60 / (time.perf_counter() - t):.1f} photos/s, {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
        return

    grounds = load_grounds(learning, paths, GROUNDS)
    results = []
    for n, design in enumerate(DESIGNS):
        seen = [c for c, p in zip(cutouts, planes) if design_of(p["id"]) != design]
        model = build(seen, grounds, learning, paths, n, f"without {design}")
        tested = [p for p in planes if design_of(p["id"]) == design]
        rivals = search(model, judging, paths, f"without {design}: judging")
        found = search(model, [p["id"] for p in tested], paths, "fake planes")
        rivals.write_parquet(DETECTOR / f"rivals_{n}.parquet")
        found.write_parquet(DETECTOR / f"found_{n}.parquet")
        torch.save(model.state_dict(), DETECTOR / f"without_{n}.pt")
        for p in tested:
            hit = on_box(found, p["id"], p["box"])
            best = hit["score"].max() if len(hit) else None
            rank = None if best is None else int((rivals["score"] > best).sum()) + 1
            results.append({"id": p["id"], "design": design, "px": max(p["box"][2:]), "score": best, "rank": rank})
            print(results[-1], flush=True)
    (DETECTOR / "fake_planes.json").write_text(json.dumps(results, indent=2))
    ranks = [r["rank"] for r in results]
    print(f"in the first 100: {sum(r is not None and r <= 100 for r in ranks)} of {len(ranks)} | done in {(time.perf_counter() - started) / 60:.0f} min")


if __name__ == "__main__":
    main()
