import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Finding a drone in the desert",
)


@app.cell(hide_code=True)
def _():
    import altair as alt
    import marimo as mo
    import numpy as np
    import polars as pl
    import torch

    from drone_finder import anomaly, blind_test, classify, embed, rerank
    from drone_finder import search as patch_search
    from drone_finder.anomaly import heatmap, score_in_box
    from drone_finder.classify import plane_heatmap
    from drone_finder.config import (
        ANOMALY_HITS,
        BLIND_SUMMARY,
        BLIND_TEST,
        CLASSIFIER_TEST,
        CLIP_CROPS,
        DETECTIONS,
        EXAMPLES,
        INDEX,
        MINED,
        PCA,
        PROJECT,
    )
    from drone_finder.embed import feature_path, load_photo
    from drone_finder.gallery import Gallery, crop
    from drone_finder.rerank import PROMPT, embed_text, rank_detections, test_prompt
    from drone_finder.search import overlay, search_all
    from drone_finder.show import code_link, outline_patches

    return (
        ANOMALY_HITS,
        BLIND_SUMMARY,
        BLIND_TEST,
        CLASSIFIER_TEST,
        CLIP_CROPS,
        DETECTIONS,
        EXAMPLES,
        Gallery,
        INDEX,
        MINED,
        PCA,
        PROJECT,
        PROMPT,
        alt,
        anomaly,
        blind_test,
        classify,
        code_link,
        crop,
        embed,
        embed_text,
        feature_path,
        heatmap,
        load_photo,
        mo,
        np,
        outline_patches,
        overlay,
        patch_search,
        pl,
        plane_heatmap,
        rank_detections,
        rerank,
        score_in_box,
        search_all,
        test_prompt,
        torch,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Finding a <s>needle</s> drone in the <s>haystack</s> desert

    A radio-controlled jet went down somewhere in the desert. A drone flew over the area and took
    thousands of photos, looking straight down. The plane is about 75 pixels long in a photo of
    4,624 × 3,472 pixels, which is roughly **one part in 3,000 of the picture**. Looking through every
    photo by eye would take days, and it's easy to miss.

    This notebook lets a computer do the looking. It follows the approach of
    [Tim Fan's search](https://tim-fan.github.io/blog/plane_search/2026/06/21/plane-search.html), with
    some changes along the way. The plan is to describe every small piece of every photo with numbers,
    then use those numbers to push the plane towards the top of a list that a person can check.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    flowchart LR
        A["Photos"] --> B["DINOv3<br/>describe every patch"]
        B --> C["Anomaly search<br/>what is unusual?"]
        B --> D["Classifier<br/>what looks like a plane?"]
        D --> E["CLIP<br/>what matches the words?"]
        E --> F["A short list<br/>for a person to check"]
        C -.-> X["Didn't work"]
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    You don't need to read any code to follow along. Where a step has code behind it, there's a small
    blue link that opens it. Most pictures and charts respond to clicks and sliders.

    ## 1. The photos

    There are three sets, and keeping them apart is what makes the final result believable:

    - **scans**: 3,274 photos of the original search area. The owner later found the plane somewhere
      else, so **these contain no plane**. That turns out to be very useful in step 4.
    - **blind_test**: 856 photos from a later flight that did capture the plane. They're kept out of all
      training and tuning, and used once, at the very end.
    - **synthetic**: ten scan photos with a fake plane edited in. These are our only examples to learn from.

    Most photos also have a thermal version from a second camera. The search uses only the colour ones.
    """)


@app.cell(hide_code=True)
def _(INDEX, mo, pl):
    mo.stop(
        not INDEX.exists(),
        mo.md("**No index yet.** Run `uv run python -m drone_finder.index` first."),
    )
    images = pl.read_parquet(INDEX).filter(pl.col("error").is_null())
    images.group_by("split", "kind").agg(
        pl.len().alias("images"),
        pl.col("lat").count().alias("with GPS"),
        pl.col("brightness").mean().round(1),
        pl.col("detail").mean().round(1),
    ).sort("split", "kind")
    return (images,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Where the later flight went

    Each dot is one blind-test photo. **Drag a box on the map** to show only those photos in the gallery
    below (choose *blind_test* there first), and double-click to clear it. The scans carry no GPS data,
    so they can't be mapped.
    """)


@app.cell(hide_code=True)
def _(alt, images, mo, pl):
    # Local metres rather than degrees, so distances on the map are true to scale.
    _m = 111_320
    located = images.filter(pl.col("lat").is_not_null(), pl.col("kind") == "rgb").with_columns(
        east=(pl.col("lon") - pl.col("lon").min()) * _m * pl.col("lat").mean().radians().cos(),
        north=(pl.col("lat") - pl.col("lat").min()) * _m,
    )
    _w, _h = located["east"].max(), located["north"].max()
    _px = 620 / max(_w, _h)
    flight_map = mo.ui.altair_chart(
        alt.Chart(located.select("id", "name", "capture", "taken", "lat", "lon", "east", "north"))
        .mark_circle(size=50, color="#257de0", opacity=0.75)
        .encode(
            x=alt.X("east:Q", title="metres east", scale=alt.Scale(domain=[0, _w], nice=False)),
            y=alt.Y("north:Q", title="metres north", scale=alt.Scale(domain=[0, _h], nice=False)),
            tooltip=["name", "capture", "taken", "lat", "lon"],
        )
        .properties(width=round(_w * _px), height=round(_h * _px)),
        chart_selection="interval",
        legend_selection=False,
    )
    flight_map
    return flight_map, located


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Browse the photos

    Spend a minute here before going on. It shows what the computer is up against: bushes, sharp shadows,
    tyre tracks and scraps of rubbish, many of them about as big and as dark as the plane.

    Click a photo to open it at full resolution. Scroll to zoom, drag to pan, and use ← → to step through.
    Yellow circles mark the fake planes. *Detail* measures how busy a photo is: low is bare sand, high is
    scrub or debris.
    """)


@app.cell(hide_code=True)
def _(images, mo):
    split = mo.ui.dropdown(["scans", "blind_test", "synthetic"], value="synthetic", label="Set")
    kind = mo.ui.dropdown(["rgb", "thermal"], value="rgb", label="Camera")
    sort = mo.ui.dropdown(["name", "brightness", "detail"], value="name", label="Sort by")
    descending = mo.ui.checkbox(label="Highest first")
    search = mo.ui.text(label="Name contains", placeholder="e.g. S1008", debounce=300)
    brightness = mo.ui.range_slider(
        0, 255, step=1, value=[0, 255], label="Brightness", show_value=True, debounce=True
    )
    _top = float(images["detail"].max()) + 0.5
    detail = mo.ui.range_slider(
        0, _top, step=0.5, label="Detail", show_value=True, debounce=True
    )
    mo.vstack([
        mo.hstack([split, kind, sort, descending], justify="start", wrap=True),
        mo.hstack([search, brightness, detail], justify="start", wrap=True),
    ])
    return brightness, descending, detail, kind, search, sort, split


@app.cell(hide_code=True)
def _(
    brightness,
    descending,
    detail,
    flight_map,
    images,
    kind,
    pl,
    search,
    sort,
    split,
):
    shown = images.filter(
        pl.col("split") == split.value,
        pl.col("kind") == kind.value,
        pl.col("brightness").is_between(*brightness.value),
        pl.col("detail").is_between(*detail.value),
        pl.col("name").str.contains(search.value, literal=True),
    ).sort(sort.value, "name", descending=[descending.value, False])

    _picked = flight_map.value
    if split.value == "blind_test" and 0 < len(_picked):
        _ids = _picked["id"].to_list()
        if kind.value == "thermal":  # the map shows RGB photos; use their thermal twins
            _ids = images.filter(pl.col("id").is_in(_ids))["thermal_id"].drop_nulls().to_list()
        shown = shown.filter(pl.col("id").is_in(_ids))
    return (shown,)


@app.cell(hide_code=True)
def _(Gallery, mo, shown):
    gallery = mo.ui.anywidget(Gallery(shown))
    gallery
    return (gallery,)


@app.cell(hide_code=True)
def _(gallery, images, mo, pl):
    # Details for the open photo, next to its thermal twin when there is one.
    _open = images.filter(pl.col("id") == gallery.value.get("selected", ""))
    mo.stop(_open.is_empty(), mo.md("*Open a photo to see its details here.*"))
    _row = _open.row(0, named=True)
    _twin = images.filter(pl.col("id") == (_row["thermal_id"] or ""))
    _facts = {
        "File": f"`{_row['name']}`",
        "Size": f"{_row['width']} × {_row['height']}",
        "Taken": _row["taken"] or "not recorded",
        "Location": f"{_row['lat']:.6f}, {_row['lon']:.6f}" if _row["lat"] else "not recorded",
        "Brightness / detail": f"{_row['brightness']:.0f} / {_row['detail']:.1f}",
    }
    mo.hstack(
        [
            mo.md("\n".join(f"- **{k}:** {v}" for k, v in _facts.items())),
            mo.image(_twin["path"][0], width=320, caption="Thermal camera")
            if len(_twin)
            else mo.md("*No matched thermal photo.*"),
        ],
        widths=[1, 1],
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 2. Describe every patch with numbers

    Raw pixels are a poor way to compare things. Turn a plane by 90 degrees, or let a cloud pass over, and
    nearly every pixel changes even though it's the same object. We need a description that stays about
    the same when the object does.

    **DINOv3** gives us that. It's a vision model that learned from a huge number of images without anyone
    labelling them. We use its smallest version (ViT-S/16) exactly as it comes, with no extra training. It divides
    a picture into patches of 16 × 16 pixels and describes each one with 384 numbers. **Patches that look
    alike get similar numbers.** A patch's description also takes in its surroundings, so a dark patch on
    a wing and a dark patch in a bush can come out differently.

    ### Cutting the photo into tiles

    DINOv3 isn't given a whole photo at once. Shrinking the photo to fit would shrink the plane to almost
    nothing, so we keep full resolution and cut the photo into 48 tiles of 640 × 640 pixels.

    Patches at the edge of a tile can't see what lies beyond it, so their descriptions are less reliable.
    That's why the tiles **overlap**: where two meet, we drop the outer two rows of patches from each and use
    the ones further in. Together they cover the photo exactly once, with 289 × 217 = **62,713 patches**.
    """)


@app.cell(hide_code=True)
def _(code_link, embed):
    code_link(embed, "tile_starts", "dino_tiles", "dino_features")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Where the 40 comes from.** DINOv3 always works in patches of 16 × 16 pixels. A tile is 640 pixels wide, and 640 ÷ 16 = 40. So every tile is a grid of 40 × 40 = 1,600 patches. The 16 is fixed by the model. The 640 is our choice: a bigger tile shows each patch more of its surroundings but needs more GPU memory.
    """)


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/patch_tile_photo.png", alt="A photo, one of its tiles with its 40 by 40 patches, and one patch of 16 by 16 pixels")


@app.cell(hide_code=True)
def _(embed, images, mo, pl):
    from PIL import Image as _Image
    from PIL import ImageDraw as _ImageDraw

    _row = images.filter(pl.col("id") == "synthetic/S1008057").row(0, named=True)
    with _Image.open(_row["thumb"]) as _im:
        _view = _im.convert("RGB").resize((867, 651))  # 3 pixels per patch
    _draw = _ImageDraw.Draw(_view)
    _corners = [(c * 3, r * 3) for r in embed.tile_starts(217) for c in embed.tile_starts(289)]
    for _x, _y in _corners:
        _draw.rectangle((_x, _y, _x + 119, _y + 119), outline="#ffffff")
    for _n, _colour in ((18, "#ffdd00"), (19, "#ff7a1a")):
        _x, _y = _corners[_n]
        _draw.rectangle((_x, _y, _x + 119, _y + 119), outline=_colour, width=3)
    mo.image(_view, width=620, caption=f"One photo and its {len(_corners)} tiles. The yellow and orange tiles are neighbours: see how they overlap.")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Removing a hidden grid

    Think of a camera with a dirty lens. Every photo it takes has the same smudge in the same place. The smudge isn't part of the scene; the camera adds it.

    DINOv3 does something similar to every tile. A patch's numbers should depend only on **what's in it**, but they also change with **where it sits in the tile**. Here's a made-up example, with one number per patch instead of 384:

    | Patch | What it shows | Effect of its position | What DINOv3 gives us |
    |---|---|---|---|
    | Sand, middle of a tile | 5 | +0 | **5** |
    | Sand, corner of a tile | 5 | +3 | **8** |

    It's the same sand, yet the computer sees two different things. Every tile carries the same pattern, and the tiles sit side by side, so it repeats across the whole photo as a grid.

    **Finding the smudge.** Average thousands of photos from the dirty camera, and the scenes blur into grey while the smudge stays, because it's always in the same place. We do the same with 1,920 tiles, taken from 40 photos with 48 tiles each. (That 40 has nothing to do with the 40 patches; it's just how many photos we used.) For each of the 1,600 positions, we average what DINOv3 said there across all the tiles, and see how far that is from the overall average.
    """)


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/averaging_tiles.png", alt="One tile, then the average of 10, 100 and 1,920 tiles: the content fades and the position pattern stays")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    These are real tiles. Each square is one tile of 40 × 40 patches, and the colour shows one measurement taken from the 384 numbers: the one that position affects most. A single tile is speckled by whatever was on the ground. As more tiles are averaged, the speckles fade and only the effect of position is left: here, orange at the top and blue at the bottom.

    That was one measurement. The next picture combines all 384 numbers to show how strongly each position is affected overall. Darker means a bigger effect, and it's strongest at the edges and corners.
    """)


@app.cell(hide_code=True)
def _(PCA, alt, mo, np, pl):
    mo.stop(not PCA.exists(), mo.md("**No features yet.** Run `uv run python -m drone_finder.embed` first."))
    with np.load(PCA) as _f:
        _strength = np.linalg.norm(_f["bias"], axis=-1)
    _r, _c = np.indices(_strength.shape)
    _cells = pl.DataFrame({"column": _c.ravel(), "row": _r.ravel(), "strength": _strength.ravel()})
    mo.vstack([
        alt.Chart(_cells).mark_rect().encode(
            x=alt.X("column:O", title="patch column in the tile", axis=alt.Axis(values=[0, 10, 20, 30, 39], labelAngle=0)),
            y=alt.Y("row:O", title="patch row in the tile", axis=alt.Axis(values=[0, 10, 20, 30, 39])),
            color=alt.Color("strength:Q", title="size of effect", scale=alt.Scale(range=["#e8f1fc", "#257de0", "#0b2e57"])),
            tooltip=["row", "column", alt.Tooltip("strength:Q", format=".2f")],
        ).properties(width=300, height=300),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    **Removing it.** We subtract each position's effect from every tile. In the made-up example, the middle becomes 5 − 0 = 5 and the corner 8 − 3 = 5, so the same sand gets the same number again. Here it is on a real photo that wasn't used to measure the pattern:
    """)


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/grid_before_after.png", alt="A photo, its numbers before the fix with a strong grid, and after it with bushes visible")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Before, the position in the tile drowns out nearly everything else in this measurement. Afterwards, **the bushes and tracks appear**, which is what we wanted to measure all along. This is the worst-affected measurement, so most are less dramatic.

    Over all the numbers, the same piece of ground seen at two different tile positions went from a similarity of **0.85 to 0.95**, where 1.0 is identical. It isn't perfect, and you can still make out faint tile edges on the right. But without this step, a patch could look unusual, or a bit like a plane, just because of where we happened to cut the photo.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Making it fit on disk

    All 4,140 colour photos give about 260 million patches. At 384 numbers each, that's around 200 GB. Two
    steps bring it down to 33 GB:

    1. **Keep the 128 most informative directions.** Many of the 384 numbers rise and fall together, so
       they can be combined into fewer with little loss. This is principal component analysis (PCA).
    2. **Store each number in one byte** instead of two, by rounding it to one of 255 levels.

    The compressed descriptions still match the originals with a similarity of about 0.98. Both the PCA and the
    grid pattern were measured **on the scans only**, so the blind-test photos had no influence even here.
    """)


@app.cell(hide_code=True)
def _(code_link, embed):
    code_link(embed, "Compressor")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Try it yourself

    Open a photo below. The colours come from the three strongest of the 128 numbers, so **patches with the
    same colour look alike to the model**. Then **click any patch**, such as a bush, a shadow or a fake plane,
    and everything similar in that photo lights up in yellow.

    *Similar* here means cosine similarity: it compares the direction of two lists of numbers and ignores
    their overall size. The next steps build on the same idea.
    """)


@app.cell(hide_code=True)
def _(code_link, patch_search):
    code_link(patch_search, "feature_colours", "similarity")


@app.cell(hide_code=True)
def _(mo):
    feature_split = mo.ui.dropdown(["synthetic", "scans"], value="synthetic", label="Set")
    feature_split
    return (feature_split,)


@app.cell(hide_code=True)
def _(Gallery, feature_path, feature_split, images, mo, overlay, pl):
    _photos = images.filter(
        pl.col("split") == feature_split.value, pl.col("kind") == "rgb"
    ).sort("name")
    _photos = _photos.filter(pl.Series([feature_path(i).exists() for i in _photos["id"]], dtype=pl.Boolean))
    mo.stop(
        _photos.is_empty(),
        mo.md("**No features yet.** Run `uv run python -m drone_finder.embed` first."),
    )
    explorer = mo.ui.anywidget(Gallery(_photos, page_size=20, overlay=overlay, clickable=True))
    explorer
    return (explorer,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Find the same thing in every scan

    Click a patch above, then search. Each result is the best match in one photo, most similar first.
    Every photo has a "best" match, even when nothing in it is really alike, so look at the
    similarity and not only at the order.
    """)


@app.cell(hide_code=True)
def _(code_link, patch_search):
    code_link(patch_search, "search_all")


@app.cell(hide_code=True)
def _(mo):
    search_button = mo.ui.run_button(label="Search all scans for the clicked patch")
    search_button
    return (search_button,)


@app.cell(hide_code=True)
def _(Gallery, explorer, images, mo, pl, search_all, search_button):
    mo.stop(not search_button.value)
    _id, _point = explorer.value.get("selected"), explorer.value.get("point")
    mo.stop(not _id or not _point, mo.md("*Open a photo above and click a patch first.*"))
    _scans = images.filter(pl.col("split") == "scans", pl.col("kind") == "rgb")
    with mo.status.progress_bar(total=len(_scans), title="Searching", remove_on_exit=True) as _bar:
        hits = search_all(_id, _point, _scans["id"].to_list(), _bar).head(200)
    mo.ui.anywidget(
        Gallery(
            hits.join(_scans, on="id", maintain_order="left"),
            page_size=20,
            boxes={r["id"]: [[r["x"], r["y"], 16, 16]] for r in hits.to_dicts()},
            captions={r["id"]: f"{r['similarity']:.2f} · {r['id'][6:]}" for r in hits.to_dicts()},
        )
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 3. First idea: look for anything unusual

    A plane doesn't belong in a desert. So perhaps we don't need to say what a plane looks like, and can
    simply ask for whatever is **least like everything else**.

    To score a patch, we find the 100 patches most like it in the other scans, average them, and measure how
    far our patch is from that average. Sand has near-twins everywhere, so it scores low. A
    rare object is far even from its closest matches, so it scores high.

    Three choices matter here:

    - **We compare with a sample.** Comparing 205 million scan patches with each other isn't practical, so we
      draw 30 random patches from every scan, about 98,000 in all. A sample three times larger was
      no better at finding the fake planes in a small test.
    - **A photo is never compared with itself.** Otherwise an object that covers several patches would match
      its own neighbours and look ordinary.
    - **We use 100 neighbours and not just one.** A single lucky match, such as a second photo of the
      same scrap, would otherwise make a rare thing look common.

    ### Does it find the fake planes?

    For each fake plane, we count how many scans contain something *more* unusual. Those are the photos you'd
    have to look through before reaching the plane.
    """)


@app.cell(hide_code=True)
def _(anomaly, code_link):
    code_link(anomaly, "Bank", "spots")


@app.cell(hide_code=True)
def _(ANOMALY_HITS, images, mo, pl, score_in_box):
    mo.stop(
        not ANOMALY_HITS.exists(),
        mo.md("**No scores yet.** Run `uv run python -m drone_finder.anomaly` first."),
    )
    unusual = pl.read_parquet(ANOMALY_HITS)
    # One score per photo: its single most unusual spot.
    photo_scores = unusual.filter(pl.col("spot") == 0, pl.col("id").str.starts_with("scans/"))
    planes = pl.DataFrame(
        [
            {
                "photo": r["name"],
                "plane width (px)": max(r["box"][2:]),
                "plane score": round(_s := score_in_box(r["id"], r["box"]), 3),
                "scans to check first": photo_scores.filter(pl.col("score") > _s).height,
            }
            for r in images.filter(pl.col("split") == "synthetic").to_dicts()
        ]
    ).sort("scans to check first")
    return photo_scores, planes, unusual


@app.cell(hide_code=True)
def _(alt, mo, photo_scores, planes):
    _x = alt.Scale(zero=False)
    _bars = (
        alt.Chart(photo_scores.select("score"))
        .mark_bar(color="#257de0", binSpacing=2)
        .encode(
            x=alt.X("score:Q", bin=alt.Bin(maxbins=50), scale=_x, title="anomaly score"),
            y=alt.Y("count()", title="scan photos"),
            tooltip=[alt.Tooltip("score:Q", bin=alt.Bin(maxbins=50), title="score"), alt.Tooltip("count()", title="photos")],
        )
    )
    _lines = (
        alt.Chart(planes)
        .mark_rule(color="#898781", strokeWidth=2, strokeDash=[4, 3])
        .encode(x=alt.X("plane score:Q", scale=_x), tooltip=planes.columns)
    )
    _median = planes["scans to check first"].median()
    mo.vstack([
        mo.md(
            f"**Typical result: {_median:,.0f} of {len(photo_scores):,} scans contain something "
            "more unusual than the plane.** Bars show the most unusual spot in each scan; "
            "each dashed line is one fake plane. A useful method would put the lines to the "
            "right of the bars."
        ),
        (_bars + _lines).properties(width=620, height=240),
        planes,
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Far too many. Most of the planes sit to the left of the bars, or among them.

    ### What it finds instead

    These are the most unusual spots in all the scans, cropped at full resolution. Use the slider to move
    down the list. A black area means the spot is near the edge of its photo.
    """)


@app.cell(hide_code=True)
def _(mo, unusual):
    first_spot = mo.ui.slider(
        1, len(unusual) - 23, step=24, value=1, label="Start at rank", show_value=True,
        debounce=True, full_width=True,
    )
    first_spot
    return (first_spot,)


@app.cell(hide_code=True)
def _(crop, images, mo):
    from concurrent.futures import ThreadPoolExecutor

    def show_crops(spots, start, count=24):
        """Full-resolution close-ups of ranked spots, starting at rank `start`."""
        rows = (
            spots.with_row_index("rank", offset=1)
            .slice(start - 1, count)
            .join(images.select("id", "path"), on="id", maintain_order="left")
            .to_dicts()
        )
        with ThreadPoolExecutor(6) as pool:
            crops = list(pool.map(lambda r: crop(r["path"], r["x"], r["y"]), rows))
        return mo.hstack(
            [
                mo.image(c, width=155, caption=f"#{r['rank']} · {r['score']:.2f} · {r['id'].split('/')[1][:8]}")
                for r, c in zip(rows, crops)
            ],
            justify="start",
            wrap=True,
        )

    return (show_crops,)


@app.cell(hide_code=True)
def _(first_spot, pl, show_crops, unusual):
    show_crops(unusual.filter(pl.col("id").str.starts_with("scans/")), first_spot.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### See it on a photo

    Open a photo to see the score of every patch: the stronger the orange, the more unusual. The most
    unusual photos come first. In scans, circles mark the five most unusual spots. In synthetic photos,
    they mark the plane.
    """)


@app.cell(hide_code=True)
def _(anomaly, code_link):
    code_link(anomaly, "heatmap")


@app.cell(hide_code=True)
def _(mo):
    heat_split = mo.ui.dropdown(["scans", "synthetic"], value="synthetic", label="Set")
    heat_split
    return (heat_split,)


@app.cell(hide_code=True)
def _(Gallery, heat_split, heatmap, images, mo, pl, unusual):
    _top = unusual.filter(pl.col("spot") == 0).select("id", "score")
    _photos = (
        images.filter(pl.col("split") == heat_split.value)
        .join(_top, on="id")
        .sort("score", descending=True)
    )
    _boxes = {}
    if heat_split.value == "scans":
        for _r in unusual.to_dicts():
            _boxes.setdefault(_r["id"], []).append([_r["x"], _r["y"], 16, 16])
    mo.ui.anywidget(
        Gallery(
            _photos,
            page_size=20,
            boxes=_boxes,
            captions={r["id"]: f"{r['score']:.2f} · {r['name']}" for r in _photos.to_dicts()},
            overlay=heatmap,
        )
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### What we learned

    **Unusual isn't the same as plane.** The top of the list is tyre tracks, cracked mud and small plants seen
    from close up. They're rare in these photos, but they aren't what we want. The method has no way to
    know that, because we never told it what we're looking for.

    Some of the blame is ours. A few heatmaps show square blocks: a tile's surroundings still nudge its
    descriptions a little, even after removing the grid. That adds false alarms of its own.

    So the next step is to show the computer what a plane looks like.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Teach a classifier what a plane looks like

    Now the question is small and direct: **is this 16 × 16 pixel patch part of a plane?** Ask it of all 62,713
    patches in a photo, and the highest scores show where to look.

    To learn the answer, a classifier needs examples of planes. We have none we may use: the only real ones
    are in the blind test, and touching those would spoil it. So we make our own.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    flowchart LR
        A["1 · Paste fake planes<br/>onto desert photos"] --> B["2 · Turn each patch<br/>into 128 numbers"]
        B --> C["3 · Train:<br/>plane or not?"]
        C --> D["4 · Search scans that<br/>have no plane"]
        D -- "every find is a mistake:<br/>add it as 'not plane', 3 times" --> C
        D --> E["5 · Test on a design<br/>it has never seen"]
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.1 Make examples by pasting

    We cut out the ten fake planes and paste each one onto random pieces of desert 100 times. Every paste
    changes the things the classifier **shouldn't** rely on:

    | What changes | Why |
    |---|---|
    | Size, from 30 to 140 pixels | We don't know how big the plane will look from the drone |
    | Angle and mirroring | It could have landed facing any way |
    | Brightness, from 0.7× to 1.4× | Sun and exposure vary between photos |
    | Background | The plane has to matter, not the place |

    Sizes are drawn so that doubling is equally likely anywhere in the range. A plain random draw would
    make mostly large planes, when the small ones are harder. Small cut-outs are enlarged at most 2.5
    times, because beyond that they turn to mush.

    Since we did the pasting, we know which patches hold a plane, and the labels come for free. A patch counts
    as "plane" when the plane covers at least half of it. If the plane is too small to half-cover any patch, we
    take the one it covers most.
    """)


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "cut_out", "paste", "plane_patches")


@app.cell(hide_code=True)
def _(mo):
    draw = mo.ui.slider(0, 50, value=0, label="Random seed", show_value=True, debounce=True)
    mo.vstack([mo.md("**Try it:** move the slider to paste all ten planes again. Yellow squares are the patches labelled \"plane\"."), draw])
    return (draw,)


@app.cell(hide_code=True)
def _(classify, draw, images, load_photo, np, outline_patches, pl, torch):
    fakes = images.filter(pl.col("split") == "synthetic").sort("id").to_dicts()
    _scans = images.filter(pl.col("split") == "scans", pl.col("kind") == "rgb")["path"]
    rng = np.random.default_rng(draw.value)
    photo = load_photo(_scans[int(rng.integers(len(_scans)))]).numpy()

    composites = []
    for fake in fakes:
        top, left = (int(rng.integers(0, v - classify.SIDE)) for v in photo.shape[:2])
        ground = photo[top : top + classify.SIDE, left : left + classify.SIDE].copy()
        tile, cover = classify.paste(ground, classify.cut_out(fake["path"], fake["box"]), rng)
        on = classify.plane_patches(torch.from_numpy(cover)).numpy()
        if fake["id"].endswith("S1008057"):  # shown in 4.2 with and without the plane
            before_after = outline_patches(ground, on), outline_patches(tile, on)
        composites.append((classify.design_of(fake["id"]), tile, on))
    designs = [design for design, _, _ in composites]
    return before_after, composites, designs


@app.cell(hide_code=True)
def _(composites, mo, outline_patches):
    mo.hstack(
        [mo.image(outline_patches(t, on), width=185, caption=f"{d} · {on.sum()} patches") for d, t, on in composites],
        justify="start", wrap=True,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.2 Stop it from learning the background

    There's a trap here. If a plane happens to be pasted next to a bush, the classifier might learn "bush"
    instead. So every piece of desert goes through DINOv3 twice, **once without the plane and once with it**:
    """)


@app.cell(hide_code=True)
def _(before_after, mo):
    mo.hstack([
        mo.image(before_after[0], width=300, caption="Without the plane: these patches are 'not plane'"),
        mo.image(before_after[1], width=300, caption="With the plane: the same patches are 'plane'"),
    ], justify="start", gap=2)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    The ground is identical in both. Only the plane can explain why the label changed, so that's what gets
    learned.

    This gives 71,232 example patches, of which 5,616 are plane. The rest are the same spots without the plane
    and ordinary ground elsewhere in the tile. We also add 60 random patches from each of the 1,660 training scans (4.5 explains the split), to show the
    classifier plenty of normal desert.

    One more detail matters: the examples go through the same grid removal and compression as the stored
    photos. If they didn't, the classifier would train on slightly different numbers from the ones it
    later has to judge.
    """)


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "tile_features", "make_examples")


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.3 Train it

    The classifier is logistic regression, about the simplest there is. It learns **one weight for each of the 128
    numbers**, plus one constant. To score a patch, multiply each number by its weight and add everything
    up. Above 0 leans towards "plane", below 0 towards "not plane".

    Something this simple is enough because DINOv3 has already done the hard part. It's also a
    safeguard: with only ten planes to learn from, a large model could just memorise them, which is much harder to do
    with 129 values.

    Desert patches outnumber plane patches by far, so a careless classifier could do well by always answering "not
    plane". We prevent that by giving the two sides **equal total weight**. The price is that a
    score isn't the true chance of a plane being there. It's only good for ranking.

    **Try it:** choose a plane design to hide. The classifier trains right now without it, then has to
    recognise it anyway.
    """)


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "training_set", "fit")


@app.cell(hide_code=True)
def _(classify, mo):
    held_out = mo.ui.dropdown(list(classify.DESIGNS), value="panelled jet", label="Design to hide")
    held_out
    return (held_out,)


@app.cell(hide_code=True)
def _(EXAMPLES, classify, designs, held_out, mo, np, torch):
    mo.stop(not EXAMPLES.exists(), mo.md("Run `uv run python -m drone_finder.classify` first."))
    with np.load(EXAMPLES) as _f:
        examples = {k: torch.tensor(_f[k], device="cuda") for k in ("x", "y", "w", "who")}
        background = torch.tensor(_f["background"], device="cuda").float()
        train_half = torch.tensor(_f["train_half"], device="cuda")
    examples["x"] = examples["x"].float()

    hidden = {n for n, d in enumerate(designs) if d == held_out.value}
    theta = classify.fit(*classify.training_set(examples, hidden, background[train_half], []))

    unseen_plane = torch.isin(examples["who"], torch.tensor(sorted(hidden), device="cuda")) & (examples["y"] == 1)
    plane_logits = (examples["x"][unseen_plane] @ theta[:-1] + theta[-1]).cpu().numpy()
    desert_logits = (background[~train_half].flatten(0, 1) @ theta[:-1] + theta[-1]).cpu().numpy()

    # The middle-scoring patch of each kind, for the worked example.
    _middle = lambda logits: int(np.argsort(logits)[len(logits) // 2])
    one_plane = examples["x"][unseen_plane][_middle(plane_logits)].cpu().numpy()
    one_desert = background[~train_half].flatten(0, 1)[_middle(desert_logits)].cpu().numpy()
    return desert_logits, one_desert, one_plane, plane_logits, theta


@app.cell(hide_code=True)
def _(mo, one_desert, one_plane, pl, theta):
    _w = theta[:-1].cpu().numpy()
    _rows = []
    for _name, _x in (("hidden plane", one_plane), ("desert", one_desert)):
        _parts = _x * _w
        _rows.append({
            "typical patch": _name,
            **{f"number {i + 1} × weight": f"{_x[i]:.2f} × {_w[i]:.1f} = {_parts[i]:+.2f}" for i in range(2)},
            "other 126, added up": f"{_parts[2:].sum():+.2f}",
            "constant": f"{theta[-1].item():+.2f}",
            "score": f"{_parts.sum() + theta[-1].item():+.2f}",
        })
    mo.vstack([
        mo.md("**How two real patches get their scores.** Neither was used in training. Add up each row to get the score:"),
        mo.ui.table(pl.DataFrame(_rows), selection=None, pagination=False, show_column_summaries=False, show_download=False),
        mo.md("**The same thing for every held-back patch.** The further apart the two shapes are, the better the model tells them apart:"),
    ])


@app.cell(hide_code=True)
def _(alt, desert_logits, held_out, mo, np, pl, plane_logits):
    _kinds = ["desert", "hidden plane"]
    _edges = np.linspace(min(desert_logits.min(), plane_logits.min()), max(desert_logits.max(), plane_logits.max()), 61)
    _bars = pl.concat([
        pl.DataFrame({"logit": (_edges[:-1] + _edges[1:]) / 2, "share": np.histogram(v, _edges)[0] / len(v) * 100, "patches": k})
        for k, v in zip(_kinds, (desert_logits, plane_logits))
    ])
    _cut = np.quantile(desert_logits, 0.999)
    mo.vstack([
        mo.hstack([
            mo.stat(f"{(plane_logits > 0).mean():.0%}", label="hidden plane patches above 0"),
            mo.stat(f"{(desert_logits > 0).mean():.2%}", label="desert patches above 0"),
            mo.stat(f"{(plane_logits > _cut).mean():.0%}", label="plane patches found", caption="at 1 false alarm per 1,000 patches"),
        ], justify="start", gap=2),
        alt.Chart(_bars).mark_line(interpolate="step", strokeWidth=2).encode(
            x=alt.X("logit:Q", title=f"score ({held_out.value} hidden in training)"),
            y=alt.Y("share:Q", title="% of patches"),
            color=alt.Color("patches:N", scale=alt.Scale(domain=_kinds, range=["#257de0", "#f47230"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["patches", alt.Tooltip("logit:Q", format=".1f", title="score"), alt.Tooltip("share:Q", format=".2f", title="% of patches")],
        ).properties(width=620, height=220),
        mo.md("One photo has 62,713 patches, so even 1 false alarm per 1,000 is about 63 per photo. The model separates the two well, but not yet well enough. That's what 4.4 fixes."),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.4 Learn from mistakes

    The random desert patches are mostly plain sand, which is easy. What fools the classifier is the rare
    stuff: scraps, sharp shadows, angular debris. We need examples of exactly those, and this is where the empty
    scans pay off. **They contain no plane, so anything the classifier finds there is a mistake.**

    1. Search every scan with the current classifier.
    2. Take the 5 highest-scoring spots in each photo.
    3. Add them to the examples as "not plane".
    4. Train again, and repeat three times.

    This is called *hard-negative mining*. Spots must be at least five patches (80 pixels) apart, so that one
    large object can't take all five places. The mistakes are also given a fixed total weight, equal to
    that of all the planes. However many pile up, they can't drown out the planes.
    """)


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "top_spots", "sweep", "mine_and_refit")


@app.cell(hide_code=True)
def _(classify, mo):
    mining_round = mo.ui.slider(0, classify.ROUNDS, value=0, label="After round", show_value=True)
    mo.vstack([mo.md("**Try it:** these are the model's 12 worst mistakes. Round 0 is before it learned from any. Move the slider to see how they change."), mining_round])
    return (mining_round,)


@app.cell(hide_code=True)
def _(MINED, mining_round, mo, pl, show_crops):
    mo.stop(not MINED.exists())
    show_crops(pl.read_parquet(MINED).filter(pl.col("round") == mining_round.value).drop("round"), 1, 12)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.5 Test it fairly

    Can the classifier find a plane it has **never seen**? Think of this as setting a fair exam. If a student has already seen the exact questions, a good mark proves nothing. So before testing on a plane, we hide it during training.

    There's a catch. The ten fake planes are really only three designs, seen from different angles:
    """)
    return


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/three_designs.jpg", alt="The ten fake planes grouped into three designs")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    So there are two exams:

    | Exam | Hidden during training | What it asks |
    |---|---|---|
    | New angle | Only the plane being tested | Can it recognise a design it knows, from a new angle? |
    | **New design** | Every plane of that design | Can it recognise a design it has never seen? |

    Take a panelled jet. In the first exam, the classifier still trains on the other three panelled jets. In the second, all four are hidden. **"New design" is the result to trust**, because the real lost plane is new to the classifier too.

    **The empty scans are split as well.** In 4.4, the classifier practised on its mistakes in the scans, so it has learned to score those photos low. Using the same photos in the exam would make the plane look better than it deserves. So the 3,274 scans are divided at random:
    """)
    return


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/scan_split.png", alt="3,274 scans split into 1,660 for training and 1,614 for the test")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    The split isn't exactly even because each scan was assigned by a coin flip. The ten scans that the fake planes were made from always go in the test part. This split is only for the exam: the final classifier, used in the real search, learns from all 3,274.

    **The mark.** You'd check the highest scores first, so the mark is **how many empty scans you'd look at before reaching the plane**. Zero is perfect, and 1,614 is the worst possible. Here is a real case, a panelled jet in the "new design" exam:
    """)
    return


@app.cell(hide_code=True)
def _(PROJECT, mo):
    mo.image(PROJECT / "docs/images/counting_mark.jpg", alt="A real ranking: two empty scans score higher than the hidden plane, which comes third")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    Two empty scans score higher than the plane, so its mark is 2 out of 1,614. The chart below turns each mark into a percentage of scans.
    """)
    return


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "held_out_folds", "training_half", "evaluate")


@app.cell(hide_code=True)
def _(CLASSIFIER_TEST, images, mo, photo_scores, pl, planes):
    mo.stop(
        not CLASSIFIER_TEST.exists(),
        mo.md("**No classifier yet.** Run `uv run python -m drone_finder.classify` first."),
    )
    tests = pl.read_parquet(CLASSIFIER_TEST).with_columns(
        (100 * pl.col("ahead") / pl.col("judged")).alias("% of scans ahead")
    )
    _final = tests.filter(pl.col("round") == pl.col("round").max())
    _size = pl.DataFrame(
        [{"id": r["id"], "photo": r["name"][:8], "px": max(r["box"][2:])}
         for r in images.filter(pl.col("split") == "synthetic").to_dicts()]
    )
    _anomaly = planes.select(
        pl.col("photo").str.head(8),
        (100 * pl.col("scans to check first") / len(photo_scores)).alias("anomaly (step 3)"),
    )
    comparison = (
        _size.join(_final.pivot("test", index=["id", "design"], values="% of scans ahead"), on="id")
        .join(_anomaly, on="photo")
        .rename({"new angle": "classifier, new angle", "new design": "classifier, new design"})
        .with_columns(plane=pl.format("{} · {} px", "photo", "px"))
        .sort("px", descending=True)
    )
    return comparison, tests


@app.cell(hide_code=True)
def _(alt, comparison, mo, pl, tests):
    _methods = ["anomaly (step 3)", "classifier, new design"]
    _long = comparison.unpivot(_methods, index=["plane", "design", "px"], variable_name="method", value_name="ahead")
    _y = alt.Y("plane:N", sort=comparison["plane"].to_list(), title=None)
    _links = (
        alt.Chart(_long).mark_rule(color="#c3c2b7", strokeWidth=2)
        .encode(y=_y, x=alt.X("min(ahead):Q"), x2="max(ahead):Q")
    )
    _dots = (
        alt.Chart(_long).mark_circle(size=130, opacity=1, stroke="white", strokeWidth=2)
        .encode(
            y=_y,
            x=alt.X("ahead:Q", title="% of scans ranked ahead of the plane (lower is better)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("method:N", scale=alt.Scale(domain=_methods, range=["#257de0", "#f47230"]), legend=alt.Legend(orient="top", title=None)),
            tooltip=["plane", "design", "method", alt.Tooltip("ahead:Q", format=".1f", title="% of scans ahead")],
        )
    )
    _by_round = (
        tests.group_by("round", "test").agg(pl.col("ahead").median().alias("typical scans ahead"))
        .pivot("test", index="round", values="typical scans ahead", sort_columns=True).sort("round")
        .rename({"round": "times retrained on mistakes"})
    )
    mo.vstack([
        mo.md("**Further left is better.** Each row is one fake plane. The line shows how far it moved from step 3 to step 4:"),
        (_links + _dots).properties(width=560, height=300),
        mo.md("**The numbers**, as % of scans ranked ahead of each plane:"),
        comparison.select("plane", "design", pl.col("anomaly (step 3)", "classifier, new angle", "classifier, new design").round(1)),
        mo.md("**Did learning from mistakes help?** Scans ranked ahead of the typical (median) plane, out of 1,614:"),
        _by_round,
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    The larger planes jump to the left, while most of the small ones hardly move. In the last table,
    the first retraining made "new design" *worse* before the next two made it much better, so stopping after
    one round would have been misleading.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### 4.6 Choose how picky to be

    The threshold is the lowest score you're willing to look at. Set it high and you check only a few photos,
    but might miss the plane. Set it low and you miss less, but have more to look through.

    **There is no plane in these scans, so everything below is a false alarm.** That's the pile step 5
    has to sort out.
    """)


@app.cell(hide_code=True)
def _(classify, code_link):
    code_link(classify, "plane_score", "plane_heatmap")


@app.cell(hide_code=True)
def _(DETECTIONS, mo, pl):
    mo.stop(not DETECTIONS.exists())
    detections = pl.read_parquet(DETECTIONS)
    _low, _high = detections["score"].quantile(0.5), detections["score"].max()
    threshold = mo.ui.slider(
        round(_low, 1), round(_high, 1), step=0.1, value=round(detections["score"][199], 1),
        label="Threshold", show_value=True, debounce=False, full_width=True,
    )
    threshold
    return detections, threshold


@app.cell(hide_code=True)
def _(detections, mo, pl, threshold):
    kept = detections.filter(pl.col("score") >= threshold.value)
    mo.hstack([
        mo.stat(f"{len(kept):,}", label="detections kept"),
        mo.stat(f"{kept['id'].n_unique():,}", label="scans to look at", caption="of 3,274"),
    ], justify="start", gap=2)
    return (kept,)


@app.cell(hide_code=True)
def _(kept, mo):
    plane_view = mo.ui.dropdown(["close-ups", "whole photos", "fake planes"], value="close-ups", label="Show")
    crop_page = mo.ui.number(1, max(1, -(-len(kept) // 24)), value=1, label="Close-up page")
    mo.hstack([plane_view, crop_page], justify="start")
    return crop_page, plane_view


@app.cell(hide_code=True, expand_output=True)
def _(
    Gallery,
    crop_page,
    images,
    kept,
    mo,
    pl,
    plane_heatmap,
    plane_view,
    show_crops,
):
    if plane_view.value == "close-ups":
        _view = show_crops(kept, 24 * (crop_page.value - 1) + 1) if len(kept) else mo.md("Nothing above this threshold.")
    elif plane_view.value == "whole photos":
        _boxes = {}
        for _r in kept.to_dicts():
            _boxes.setdefault(_r["id"], []).append([_r["x"], _r["y"], 16, 16])
        _best = kept.group_by("id").agg(pl.col("score").max())
        _photos = images.join(_best, on="id").sort("score", descending=True)
        _view = mo.ui.anywidget(Gallery(
            _photos, page_size=20, boxes=_boxes, overlay=plane_heatmap,
            captions={r["id"]: f"{r['score']:.1f} · {r['name']}" for r in _photos.to_dicts()},
        ))
    else:  # each scored by the classifier that never saw that plane
        _view = mo.ui.anywidget(Gallery(
            images.filter(pl.col("split") == "synthetic").sort("name"), overlay=plane_heatmap,
        ))
    _view


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### What we learned

    - **It can recognise a design it has never seen.** Three of the five larger planes (99 pixels and up)
      have at most 2 of 1,614 scans ahead of them.
    - **It misses most small planes.** Four of the five planes around 37 pixels stay near the bottom. A plane
      that small covers only a few patches, so there's little to recognise.
    - **Its mistakes make sense.** Folded scraps and sharp shadows do look like part of a small dark plane.
      A single patch can't settle that. You need to look at the whole object.

    **How far to trust this:** it's ten planes, in three designs grouped by eye, with one random seed.
    Read the numbers as a guide. The view in 4.6 also uses the final classifier, which has practised on every
    scan, so expect more false alarms on new photos.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Ask for it in words

    The classifier looks at one patch at a time, so it can tell that something has a dark, sharp edge but not
    what the whole thing is. For that we use **CLIP**, a model that learned from pictures and their captions. It
    turns a picture into a list of 512 numbers and a sentence into another, and **the two lists are similar when
    the sentence fits the picture**.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.mermaid("""
    flowchart LR
        A["Close-up of<br/>a detection"] --> B["CLIP<br/>picture side"] --> E["How similar<br/>are they?"]
        C["'a black remote controlled<br/>jet plane crashed in the desert'"] --> D["CLIP<br/>text side"] --> E
        E --> F["Sort by<br/>similarity"]
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    We don't train CLIP at all. We take the classifier's 6,000 best detections, cut a 160 × 160 pixel close-up around each
    one, and sort them by how well they match the description. In Tim's search, this step moved the real
    plane up to #2.

    - **Why not use CLIP on everything?** It's much slower per place than the classifier, and with hundreds of millions of
      places to check, even a tiny error rate would bury the plane. The classifier narrows it down and CLIP
      takes a closer look.
    - **Why 160 pixels?** It leaves some ground visible around even the largest plane we trained on. Sizes of 96 and 224
      were no better on the fake planes.

    **Combining the two.** The classifier's scores and CLIP's similarities are on different scales, so adding
    them would make little sense. We multiply their **ranks** instead. A detection that is 10th on one list
    and 20th on the other gets 200, and the lowest number wins. To come out on top, it has to do well on both.

    **Type your own description** and press Enter. Everything below updates.
    """)


@app.cell(hide_code=True)
def _(code_link, mo, rerank):
    mo.vstack([
        code_link(rerank, "close_up", "embed_crops", "embed_text"),
        code_link(rerank, "ranks", "rank_detections"),
    ], gap=0)


@app.cell(hide_code=True)
def _(CLIP_CROPS, PROMPT, mo):
    mo.stop(
        not CLIP_CROPS.exists(),
        mo.md("**No close-ups yet.** Run `uv run python -m drone_finder.rerank` first."),
    )
    prompt = mo.ui.text(value=PROMPT, label="Description", full_width=True)
    order = mo.ui.radio(
        {"words (CLIP)": "words", "classifier": "classifier", "both combined": "both"},
        value="words (CLIP)", label="Sort by", inline=True,
    )
    mo.vstack([prompt, order])
    return order, prompt


@app.cell(hide_code=True)
def _(PROMPT, embed_text, prompt, rank_detections, test_prompt):
    _text = embed_text([prompt.value.strip() or PROMPT], device="cpu")[0]
    ranked = rank_detections(_text)
    prompt_test = test_prompt(_text)
    return prompt_test, ranked


@app.cell(hide_code=True)
def _(mo):
    word_page = mo.ui.number(1, 250, value=1, label="Page (24 close-ups each)")
    word_page
    return (word_page,)


@app.cell(hide_code=True)
def _(order, pl, ranked, show_crops, word_page):
    show_crops(ranked.sort(order.value).with_columns(score=pl.col("match")), 24 * (word_page.value - 1) + 1)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Do words help find the fake planes?

    Each fake plane joins a list of 2,958 detections from scans, made by a classifier that never saw the plane's
    design. The table shows where the plane lands with each way of sorting, and **1 is best**. An empty row
    means the classifier had already dropped the plane. Re-sorting can't bring back something that isn't on the list.
    """)


@app.cell(hide_code=True)
def _(code_link, rerank):
    code_link(rerank, "test_prompt")


@app.cell(hide_code=True)
def _(mo, pl, prompt_test):
    _kept = prompt_test.drop_nulls()
    _methods = {"classifier": "classifier only", "words": "words only (CLIP)", "both": "both combined"}
    mo.vstack([
        mo.hstack([
            mo.stat(f"{_kept[k].median():,.0f}", label=name, caption="typical rank") for k, name in _methods.items()
        ], justify="start", gap=2),
        prompt_test.with_columns(pl.col("id").str.slice(10, 8).alias("plane"))
        .select("plane", "design", *_methods).rename(_methods).sort("classifier only", nulls_last=True),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### What we learned

    With the original description, **words alone do worse than the classifier** on the fake planes. **Combining
    the two is the safer choice**: every plane that made the list lands in the top 65, while each method
    alone lets some fall beyond 100. The two make different mistakes, so few false alarms fool both.

    It's tempting to try descriptions until the table looks perfect. With so few fake planes, though, one can look
    great by luck. So the final test keeps the original description, taken from Tim's search.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. The final test: can it find the real plane?

    Everything is now fixed: the classifier, the close-up size, the description and the way of combining ranks.
    We search the original scans and the later flight together, **once**, and accept whatever comes out. If we changed
    a setting after seeing the answer, the result would only show that we can tune towards an answer we
    already know.

    | Stage | What's left |
    |---|---|
    | All photos | 4,130 photos, about 259 million patches |
    | Classifier, up to 10 spots per photo | about 41,000 detections |
    | Keep the best | 6,000 detections |
    | Sort by classifier and CLIP together | a ranked list to check from the top |

    *Spoilers below.*
    """)


@app.cell(hide_code=True)
def _(blind_test, code_link):
    code_link(blind_test, "main")


@app.cell(hide_code=True)
def _(BLIND_SUMMARY, BLIND_TEST, mo, pl):
    import json

    mo.stop(
        not BLIND_TEST.exists(),
        mo.md("**Not run yet.** Run `uv run python -m drone_finder.blind_test` first."),
    )
    result = json.loads(BLIND_SUMMARY.read_text())
    final = pl.read_parquet(BLIND_TEST)
    # The same contest without the scans, whose lookalikes the classifier had practised on.
    _alone = (
        final.filter(pl.col("id").str.starts_with("blind_test/"))
        .with_columns(pl.col("classifier", "words").rank("ordinal").cast(pl.Int64))
        .with_columns(both=(pl.col("classifier") * pl.col("words")).rank("ordinal"))
    )
    _all, _own = final.filter("is_plane").row(0, named=True), _alone.filter("is_plane").row(0, named=True)
    _names = {"classifier": "Classifier only", "words": "Words only (CLIP)", "both": "Both combined"}
    mo.vstack([
        mo.md(f"### Found it: #{_all['both']} of {len(final):,} detections"),
        mo.hstack([
            mo.stat(f"#{_all[k]}", label=name, caption=f"#{_own[k]} among later-flight photos only")
            for k, name in _names.items()
        ], justify="start", gap=2),
    ])
    return final, result


@app.cell(hide_code=True)
def _(mo):
    final_order = mo.ui.radio(
        {"both combined": "both", "words (CLIP)": "words", "classifier": "classifier"},
        value="both combined", label="Sort by", inline=True,
    )
    mo.vstack([mo.md("### What you'd have looked through"), final_order])
    return (final_order,)


@app.cell(hide_code=True)
def _(final, final_order, mo, pl, show_crops):
    _at = final.filter("is_plane")[final_order.value][0]
    mo.vstack([
        mo.md(f"The plane is **#{_at}**" + (" in the close-ups below." if _at <= 24 else f", on page {(_at - 1) // 24 + 1} of close-ups like these.")),
        show_crops(final.sort(final_order.value).with_columns(score=pl.col("match")), 1),
    ])


@app.cell(hide_code=True)
def _(Gallery, images, mo, pl, plane_heatmap, result):
    mo.vstack([
        mo.md("""
        ### The plane

        Open the photo and press *Zoom to box*. The orange is the classifier's reaction. You
        can fade it with the slider.
        """),
        mo.ui.anywidget(Gallery(
            images.filter(pl.col("id") == result["plane_photo"]),
            boxes={result["plane_photo"]: [result["plane_box"]]}, overlay=plane_heatmap,
        )),
    ])


@app.cell(hide_code=True)
def _(alt, located, mo, pl, result):
    _base = alt.Chart(located.select("id", "name", "taken", "lat", "lon", "east", "north"))
    _x = alt.X("east:Q", title="metres east", scale=alt.Scale(domain=[0, located["east"].max()], nice=False))
    _y = alt.Y("north:Q", title="metres north", scale=alt.Scale(domain=[0, located["north"].max()], nice=False))
    _px = 620 / max(located["east"].max(), located["north"].max())
    _here = alt.datum.id == result["plane_photo"]
    _spot = located.filter(pl.col("id") == result["plane_photo"]).row(0, named=True)
    mo.vstack([
        mo.md(
            f"### Where it was\n\nThe photo was taken from **{_spot['lat']:.6f}, {_spot['lon']:.6f}**. "
            "That's the drone's position, so the plane itself lies a little way off."
        ),
        (
            _base.mark_circle(size=35, color="#c3c2b7").encode(x=_x, y=_y, tooltip=["name", "taken"])
            + _base.transform_filter(_here)
            .mark_circle(size=220, color="#f47230", opacity=1, stroke="white", strokeWidth=2)
            .encode(x=_x, y=_y, tooltip=["name", "taken", "lat", "lon"])
            + _base.transform_filter(_here).mark_text(dx=14, align="left", fontWeight="bold", fontSize=13)
            .encode(x=_x, y=_y, text=alt.value("plane found here"))
        ).properties(width=round(located["east"].max() * _px), height=round(located["north"].max() * _px)),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### What we learned

    1. **"Unusual" isn't "plane".** Looking for oddities buried the fake planes under tyre tracks and
       cracked mud. Saying what we wanted made the difference.
    2. **Fake examples were enough.** The classifier had only ever seen pasted planes, yet it put
       the real one at #82 of 6,000 detections.
    3. **Two opinions beat one.** The classifier responds to the look of a patch and CLIP to the object as a whole. The
       real plane ranked higher with both than with either alone.
    4. **The computer narrows it down, and a person decides.** Instead of 4,130 photos, you'd look at one page
       of close-ups.

    ### How far to trust it

    - **It's one plane in one search.** This shows the method *can* work, not how often it will.
    - **The test wasn't perfectly blind.** The real plane had been seen while the data was being checked, before
      any of this was built. It wasn't used to choose settings.
    - **The later flight may have had a small advantage.** The classifier had practised on false alarms from the scans, which
      may push those photos down the list. That's why the result also shows the rank among the later
      flight's photos only.
    - **A smaller plane might be missed.** The real one was about 75 pixels long. Most of the fake ones around 37 pixels
      never made the list.
    """)


if __name__ == "__main__":
    app.run()
