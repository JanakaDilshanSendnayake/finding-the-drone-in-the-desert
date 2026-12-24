"""Website, part 2: everything the pages show besides the photos.

Run:  uv run python -m drone_finder.site_results

Exports the saved results; it trains nothing and changes no setting. One thing is new:
the anomaly search had never been run on the later flight, so it is run here with its
original settings to give it a rank for the real plane.
"""

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl
import torch
from PIL import Image
from tqdm import tqdm

from .anomaly import BANK, HEAT, Bank, load_scale, score_in_box, score_path, spots, unit
from .classify import design_of, score_grid, training_half
from .config import ANOMALY_HITS, ASSETS, BLIND_SUMMARY, BLIND_TEST, CLASSIFIER, CLASSIFIER_TEST, INDEX
from .embed import PATCH, feature_path, prefetch, save
from .rerank import CROP, PROMPT, embed_places, embed_text, ranks, test_prompt

LISTED = 1000  # anomaly detections shown on the site
CROP_VIEW = 240  # px around each detection
SPOTS = 10  # per photo, the same as the classifier's list


def write(name: str, data) -> None:
    (ASSETS / name).write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


def tint(strength: np.ndarray, path) -> None:
    """A see-through orange picture, one pixel per patch."""
    rgba = np.zeros((*strength.shape, 4), np.uint8)
    rgba[..., :3] = (255, 96, 0)
    rgba[..., 3] = np.clip(strength, 0, 1) * 255
    Image.fromarray(rgba).save(path, "WEBP", quality=60, method=4)


def score_later_flight(ids: list[str], scans: list[str], scale) -> None:
    todo = [i for i in ids if not score_path(i).exists()]
    if not todo:
        return
    bank = Bank(scans, BANK, scale)
    with ThreadPoolExecutor(6) as pool:
        for i, q in tqdm(prefetch(pool, lambda i: np.load(feature_path(i)), todo), total=len(todo), desc="anomaly", mininterval=20):
            save(score_path(i), bank.score(unit(q, scale), i).half().cpu().numpy())


def heatmaps(rgb: pl.DataFrame, scale) -> dict[str, float]:
    """Both overlays for every photo. Returns each photo's highest classifier score.
    Fake planes are scored by the classifier that never saw them."""
    with np.load(CLASSIFIER) as f:
        own, thetas = f["ids"].tolist(), torch.tensor(f["thetas"], device="cuda")
    for method in ("anomaly", "classifier"):
        for split in rgb["split"].unique():
            (ASSETS / "heat" / method / split).mkdir(parents=True, exist_ok=True)
    best, writes = {}, []
    with ThreadPoolExecutor(10) as pool:
        for i, q in tqdm(prefetch(pool, lambda i: np.load(feature_path(i)), rgb["id"].to_list()), total=len(rgb), desc="heatmaps", mininterval=20):
            theta = thetas[own.index(i) if i in own else -1][None]
            s = score_grid(unit(q, scale), theta)[0]
            best[i] = round(s.max().item(), 2)
            a = np.load(score_path(i)).astype(np.float32)
            writes.append(pool.submit(tint, (s / 8).cpu().numpy(), ASSETS / f"heat/classifier/{i}.webp"))
            writes.append(pool.submit(tint, (a - HEAT[0]) / (HEAT[1] - HEAT[0]), ASSETS / f"heat/anomaly/{i}.webp"))
        for w in writes:
            w.result()
    return best


def close_ups(name: str, places: pl.DataFrame, paths: dict) -> None:
    """One small picture per detection, numbered as listed. Shifted inwards at edges."""
    folder = ASSETS / "crops" / name
    folder.mkdir(parents=True, exist_ok=True)

    def cut(group: dict) -> None:
        with Image.open(paths[group["id"]]) as im:
            photo = im.convert("RGB")
        for n, x, y in zip(group["n"], group["x"], group["y"]):
            left = min(max(x + 8 - CROP_VIEW // 2, 0), photo.width - CROP_VIEW)
            top = min(max(y + 8 - CROP_VIEW // 2, 0), photo.height - CROP_VIEW)
            photo.crop((left, top, left + CROP_VIEW, top + CROP_VIEW)).save(folder / f"{n}.webp", "WEBP", quality=72, method=3)

    groups = places.with_row_index("n").group_by("id", maintain_order=True).agg("n", "x", "y").to_dicts()
    with ThreadPoolExecutor(6) as pool:
        list(tqdm(pool.map(cut, groups), total=len(groups), desc=f"close-ups: {name}", mininterval=20))


def word_vectors(final: pl.DataFrame, paths: dict) -> None:
    """CLIP vectors of the listed close-ups, for the word search. One byte per number, with
    a scale for each of the 512 (stored first): a few are far larger than the rest."""
    vectors = embed_places(final.select("id", "x", "y"), paths, (CROP,))[:, 0].astype(np.float32)
    scale = (np.abs(vectors).max(0) / 127).astype(np.float32)
    small = np.round(vectors / scale).astype(np.int8)
    (ASSETS / "clip_vectors.bin").write_bytes(scale.tobytes() + small.tobytes())
    match = (small * scale) @ embed_text([PROMPT], device="cpu")[0]
    order, exact = ranks(match), final["words"].to_numpy()
    print("word ranks after compression: plane", order[final["is_plane"].to_numpy()].tolist(),
          "| largest shift in top 100:", int(np.abs(order - exact)[exact <= 100].max()))


def main() -> None:
    started = time.perf_counter()
    ASSETS.mkdir(parents=True, exist_ok=True)
    index = pl.read_parquet(INDEX).filter(pl.col("error").is_null()).sort("split", "kind", "name")
    rgb = index.filter(pl.col("kind") == "rgb")
    paths, scale = dict(zip(rgb["id"], rgb["path"])), load_scale()
    planes = rgb.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    scans = pl.read_parquet(INDEX).filter(pl.col("split") == "scans", pl.col("kind") == "rgb")["id"].to_list()
    later = rgb.filter(pl.col("split") == "blind_test")["id"].to_list()
    truth = json.loads(BLIND_SUMMARY.read_text())
    plane_photo, plane_box = truth["plane_photo"], truth["plane_box"]

    score_later_flight(later, scans, scale)
    best = heatmaps(rgb, scale)

    # ---- the anomaly search as a ranked list, counted the same way as the classifier's ----
    rows = [(i, *s) for i in scans + later for s in spots(torch.tensor(np.load(score_path(i)).astype(np.float32), device="cuda"), SPOTS)]
    unusual = pl.DataFrame(rows, schema=["id", "score", "x", "y"], orient="row").sort("score", descending=True)
    on_plane = score_in_box(plane_photo, plane_box)
    anomaly_rank = unusual.filter(pl.col("score") > on_plane).height + 1
    anomaly_later = unusual.filter(pl.col("score") > on_plane, pl.col("id").str.starts_with("blind_test/")).height + 1

    # ---- fake planes: how many reach the first 100 close-ups of a fair list? ----
    judging = {i for i, t in zip(scans, training_half(scans, planes)) if not t}
    fair = unusual.filter(pl.col("id").is_in(list(judging)))["score"].to_numpy()
    fake_anomaly = [int((fair > score_in_box(p["id"], p["box"])).sum()) + 1 for p in planes]
    test = test_prompt(embed_text([PROMPT], device="cpu")[0])
    fakes = {"anomaly": fake_anomaly, **{k: test[k].to_list() for k in ("classifier", "words", "both")}}

    final = pl.read_parquet(BLIND_TEST)  # best classifier score first
    alone = final.filter(pl.col("id").str.starts_with("blind_test/")).with_columns(
        pl.col("classifier", "words").rank("ordinal").cast(pl.Int64)
    ).with_columns(both=(pl.col("classifier") * pl.col("words")).rank("ordinal").cast(pl.Int64)).filter("is_plane")
    rank = {**truth["rank"], "anomaly": anomaly_rank}
    rank_later = {**{k: alone[k].min() for k in ("classifier", "words", "both")}, "anomaly": anomaly_later}

    ahead = pl.read_parquet(CLASSIFIER_TEST).filter(pl.col("round") == 3, pl.col("test") == "new design")
    write("benchmark.json", {
        "photos": truth["photos"], "listed": len(final), "prompt": PROMPT,
        "plane": {"photo": plane_photo, "box": plane_box},
        "methods": {k: {"rank": rank[k], "later": rank_later[k], "fakes": fakes[k], "fakes_in_100": sum(r is not None and r <= 100 for r in fakes[k])} for k in rank},
        "tim": {"classifier": 1474, "words": 2},
        "fakes": [{"id": p["id"], "design": design_of(p["id"]), "px": max(p["box"][2:]),
                   "ahead": ahead.filter(pl.col("id") == p["id"])["ahead"][0]} for p in planes],
        "judged": len(judging),
    })

    # ---- the ranked lists ----
    number = {i: n for n, i in enumerate(index["id"])}
    top = unusual.head(LISTED)
    write("lists.json", {
        "search": {"photo": [number[i] for i in final["id"]], "x": final["x"].to_list(), "y": final["y"].to_list(),
                   "score": [round(v, 2) for v in final["score"].to_list()], "words": final["words"].to_list(),
                   "both": final["both"].to_list(), "plane": final["is_plane"].arg_true().to_list()},
        "anomaly": {"photo": [number[i] for i in top["id"]], "x": top["x"].to_list(), "y": top["y"].to_list(),
                    "score": [round(v, 3) for v in top["score"].to_list()]},
    })
    close_ups("search", final.select("id", "x", "y"), paths)
    close_ups("anomaly", top.select("id", "x", "y"), paths)

    word_vectors(final, paths)

    # ---- the catalogue. The later flight's places are in metres; no coordinates leave here ----
    lat0, lon0 = index["lat"].min(), index["lon"].min()
    east = (index["lon"] - lon0) * 111_320 * np.cos(np.radians(index["lat"].mean()))
    north = (index["lat"] - lat0) * 111_320
    odd = pl.read_parquet(ANOMALY_HITS).filter(pl.col("spot") == 0)
    odd = dict(zip(odd["id"], odd["score"])) | dict(unusual.group_by("id").agg(pl.col("score").max()).iter_rows())
    boxes = {p["id"]: p["box"] for p in planes} | {plane_photo: plane_box}
    captures = index["capture"].unique().sort().to_list()
    write("photos.json", {
        "captures": captures, "splits": ["scans", "blind_test", "synthetic"],
        "id": index["id"].str.split("/").list.last().to_list(),
        "split": [["scans", "blind_test", "synthetic"].index(s) for s in index["split"]],
        "thermal": [int(k == "thermal") for k in index["kind"]],
        "capture": [captures.index(c) for c in index["capture"]],
        "size": [index["width"].to_list(), index["height"].to_list()],
        "brightness": index["brightness"].round(0).cast(pl.Int32).to_list(),
        "detail": index["detail"].round(1).to_list(),
        "twin": [number.get(t) for t in index["thermal_id"]],
        "east": east.round(0).to_list(), "north": north.round(0).to_list(),
        "plane_score": [best.get(i) for i in index["id"]],
        "anomaly": [round(odd[i], 3) if i in odd else None for i in index["id"]],
        "boxes": {number[i]: b for i, b in boxes.items()},
    })
    print("real plane:", rank, "| later flight only:", rank_later)
    print("fake planes:", fakes)
    print(f"done in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
