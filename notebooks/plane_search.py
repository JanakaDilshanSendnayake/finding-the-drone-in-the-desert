import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Finding a lost plane in the desert",
)


@app.cell
def _():
    import altair as alt
    import marimo as mo
    import polars as pl

    from drone_finder.anomaly import heatmap, score_in_box
    from drone_finder.classify import plane_heatmap
    from drone_finder.config import (
        ANOMALY_HITS,
        BLIND_SUMMARY,
        BLIND_TEST,
        CLASSIFIER_TEST,
        CLIP_CROPS,
        DETECTIONS,
        INDEX,
    )
    from drone_finder.embed import feature_path
    from drone_finder.gallery import Gallery, crop
    from drone_finder.rerank import PROMPT, embed_text, rank_detections, test_prompt
    from drone_finder.search import overlay, search_all

    return (
        ANOMALY_HITS,
        BLIND_SUMMARY,
        BLIND_TEST,
        CLASSIFIER_TEST,
        CLIP_CROPS,
        DETECTIONS,
        Gallery,
        INDEX,
        PROMPT,
        alt,
        crop,
        embed_text,
        feature_path,
        heatmap,
        mo,
        overlay,
        pl,
        plane_heatmap,
        rank_detections,
        score_in_box,
        search_all,
        test_prompt,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # Finding a lost plane in the desert

    An RC jet went down in the desert, and a drone photographed the area looking for it.
    This notebook recreates [Tim Fan's search](https://tim-fan.github.io/blog/plane_search/2026/06/21/plane-search.html)
    through those photos, one step at a time.

    ## 1. Explore the photos

    There are three sets:

    - **scans**: the original search area. The plane is *not* here.
    - **blind_test**: a later flight, with GPS, that did capture the plane. We keep this
      out of all training and tuning so the final test is fair.
    - **synthetic**: ten scan photos with a fake plane pasted in, used for training.
    """)


@app.cell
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
    ### Where the blind-test photos were taken

    Each dot is one photo. **Drag a box on the map** to show only those photos in the
    gallery (with *blind_test* selected); double-click the map to clear it. The scans have
    no GPS data, so they can't be mapped.
    """)


@app.cell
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
    ### Gallery

    Click a photo to open it at full resolution. Scroll to zoom, drag to pan, and use
    ← → to step through. Yellow circles mark the pasted-in planes in the synthetic set.

    *Detail* measures how busy a photo is: low is bare sand, high is scrub or debris.
    """)


@app.cell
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


@app.cell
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


@app.cell
def _(Gallery, mo, shown):
    gallery = mo.ui.anywidget(Gallery(shown))
    gallery
    return (gallery,)


@app.cell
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
    ## 2. See what DINOv3 sees

    DINOv3 is a vision model trained without any labels. It turns each 16 × 16 pixel patch
    into a list of numbers describing what's there, so similar-looking things get similar
    numbers, whatever they are.

    Open a photo below. The colours show those numbers: **patches with the same colour look
    alike to the model**. Then **click any patch**, such as a bush, a shadow or a pasted-in
    plane, and everything similar in that photo lights up in yellow.
    """)


@app.cell
def _(mo):
    feature_split = mo.ui.dropdown(["synthetic", "scans"], value="synthetic", label="Set")
    feature_split
    return (feature_split,)


@app.cell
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

    Click a patch above, then search. Each result is the best match in one photo, most
    similar first. The blind-test photos are left out on purpose, to keep that test fair.
    """)


@app.cell
def _(mo):
    search_button = mo.ui.run_button(label="Search all scans for the clicked patch")
    search_button
    return (search_button,)


@app.cell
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

    A plane doesn't belong in a desert, so perhaps we can skip describing it and just look
    for whatever is **least like everything else**. Each patch is compared with its 100
    closest matches from the other scans. Sand and bushes have near-twins everywhere and
    score low. Something rare has no close match and scores high.

    ### Does it find the fake planes?

    For each synthetic photo, we ask how many of the real scans contain something *more*
    unusual than the plane. Those are the photos you'd have to look through first.
    """)


@app.cell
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
                "plane score": (_s := score_in_box(r["id"], r["box"])),
                "scans to check first": photo_scores.filter(pl.col("score") > _s).height,
            }
            for r in images.filter(pl.col("split") == "synthetic").to_dicts()
        ]
    ).sort("scans to check first")
    return photo_scores, planes, unusual


@app.cell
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
    ### What it finds instead

    These are the most unusual spots across all the scans, cropped at full resolution. Use
    the slider to move down the list.
    """)


@app.cell
def _(mo, unusual):
    first_spot = mo.ui.slider(
        1, len(unusual) - 23, step=24, value=1, label="Start at rank", show_value=True,
        debounce=True, full_width=True,
    )
    first_spot
    return (first_spot,)


@app.cell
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


@app.cell
def _(first_spot, pl, show_crops, unusual):
    show_crops(unusual.filter(pl.col("id").str.starts_with("scans/")), first_spot.value)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Heatmaps

    Open a photo to see its scores: the stronger the orange, the more unusual. Photos are
    sorted with the most unusual first. For scans, circles mark each photo's five most
    unusual spots; for synthetic photos, they mark the plane.
    """)


@app.cell
def _(mo):
    heat_split = mo.ui.dropdown(["scans", "synthetic"], value="synthetic", label="Set")
    heat_split
    return (heat_split,)


@app.cell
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

    **Unusual is not the same as plane.** The top of the list is tyre tracks, cracked mud and
    small plants seen from close up: rare in this set of photos, but not what we want. Most
    of the fake planes score *below* the most unusual spot in a typical scan.

    One caveat: some heatmaps show square blocks. DINOv3 reads each photo in tiles, and a
    tile's surroundings slightly change its scores, which adds false alarms of its own.

    So the next step is to tell the computer what a plane looks like.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 4. Teach it what a plane looks like

    We have no real plane photos to learn from without spoiling the final test. So we cut
    out the ten fake planes and paste them onto random scans, 30 to 140 pixels long, at
    random angles and brightness. A simple classifier then learns *plane or not* for each
    patch.

    The scans contain no plane, so whatever it "finds" there is a mistake. We show it those
    mistakes and train again, three times over.

    ### Does it find planes it has never seen?

    Each plane is scored by a classifier that never saw it, against 1,614 scans that
    weren't used to train that classifier. Several fake planes are the same design turned
    around, so we test two ways:

    - **new angle**: this plane was hidden, but others of its design were seen
    - **new design**: every plane of its design was hidden, which is harder and more realistic
    """)


@app.cell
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


@app.cell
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
        (_links + _dots).properties(width=560, height=300),
        mo.md("**The numbers**, as % of scans ranked ahead of each plane:"),
        comparison.select("plane", "design", pl.col("anomaly (step 3)", "classifier, new angle", "classifier, new design").round(1)),
        mo.md("**Learning from mistakes**: scans ranked ahead of the middle plane, out of 1,614:"),
        _by_round,
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Try the threshold yourself

    Every detection has a score. Drag the slider: a high threshold keeps only the most
    plane-like spots, a low one catches more but gives you more to look through. **There is
    no plane in the scans, so everything here is a false alarm.** That's the pile the next
    step has to sort out.
    """)


@app.cell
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


@app.cell
def _(detections, mo, pl, threshold):
    kept = detections.filter(pl.col("score") >= threshold.value)
    mo.hstack([
        mo.stat(f"{len(kept):,}", label="detections kept"),
        mo.stat(f"{kept['id'].n_unique():,}", label="scans to look at", caption="of 3,274"),
    ], justify="start", gap=2)
    return (kept,)


@app.cell
def _(kept, mo):
    plane_view = mo.ui.dropdown(["close-ups", "whole photos", "fake planes"], value="close-ups", label="Show")
    crop_page = mo.ui.number(1, max(1, -(-len(kept) // 24)), value=1, label="Close-up page")
    mo.hstack([plane_view, crop_page], justify="start")
    return crop_page, plane_view


@app.cell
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

    **Describing the plane works far better than looking for oddities.** Most planes about
    100 px or longer now rank near the very top, even when their design was never seen in training.

    **Tiny planes are still mostly missed.** Four of the five 35 px planes stay near the
    bottom: each covers only a few patches, and some are hard to spot even by eye.

    The false alarms now make sense, too: folded scraps, dark angular debris and sharp shadows.
    They're plane-*like*, but a person can rule most of them out at a glance. The next step
    gives that job to a model that understands words.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 5. Ask for it in words

    CLIP is a model that learned to match pictures with sentences. We take the classifier's
    6,000 best detections, cut out a close-up of each, and sort them by how well they match a
    description. In Tim's search, this step moved the real plane up to #2.

    **Type your own description** and press Enter. Everything below updates.
    """)


@app.cell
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


@app.cell
def _(PROMPT, embed_text, prompt, rank_detections, test_prompt):
    _text = embed_text([prompt.value.strip() or PROMPT], device="cpu")[0]
    ranked = rank_detections(_text)
    prompt_test = test_prompt(_text)
    return prompt_test, ranked


@app.cell
def _(mo):
    word_page = mo.ui.number(1, 250, value=1, label="Page (24 close-ups each)")
    word_page
    return (word_page,)


@app.cell
def _(order, pl, ranked, show_crops, word_page):
    show_crops(ranked.sort(order.value).with_columns(score=pl.col("match")), 24 * (word_page.value - 1) + 1)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### Do words help find the fake planes?

    Each fake plane joins a shortlist of 2,958 detections from scans. That shortlist comes
    from a classifier that never saw the plane's design. The table shows where the plane
    lands with each way of sorting: **1 is best**. An empty row means the classifier had
    already dropped the plane, and re-sorting can't bring it back.
    """)


@app.cell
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

    With the original description, **words alone do worse than the classifier** on the fake
    planes. **Combining the two is the safer choice**: every plane that made the shortlist
    lands in the top 65, while each method alone lets some fall beyond 100.

    Be careful about hunting for a "perfect" description here. With so few fake planes, one
    can look great by luck. The original description stays the one we use for the final test.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## 6. The final test: can it find the real plane?

    Everything is now fixed: the classifier, the close-up size and the description. We search
    all 4,130 photos together, the original scans plus the 856 from the later flight. One of
    them shows the real plane, which was never used for training or tuning.

    *Spoilers below.*
    """)


@app.cell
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


@app.cell
def _(mo):
    final_order = mo.ui.radio(
        {"both combined": "both", "words (CLIP)": "words", "classifier": "classifier"},
        value="both combined", label="Sort by", inline=True,
    )
    mo.vstack([mo.md("### What you'd have looked through"), final_order])
    return (final_order,)


@app.cell
def _(final, final_order, mo, pl, show_crops):
    _at = final.filter("is_plane")[final_order.value][0]
    mo.vstack([
        mo.md(f"The plane is **#{_at}**" + (" in the close-ups below." if _at <= 24 else f", on page {(_at - 1) // 24 + 1} of close-ups like these.")),
        show_crops(final.sort(final_order.value).with_columns(score=pl.col("match")), 1),
    ])


@app.cell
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


@app.cell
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

    1. **"Unusual" isn't "plane".** Looking for oddities buried the fake planes under tyre
       tracks and cracked mud.
    2. **Fake examples were enough.** The classifier had only ever seen pasted-in planes, yet
       it put the real one in its top 2% of detections.
    3. **Two opinions beat one.** The classifier knows the shape, CLIP knows the meaning. The
       real plane ranked higher with both than with either alone.
    4. **The computer narrows it down; a person decides.** Instead of 4,130 photos, you'd
       look at one page of close-ups.

    This is one plane in one search, so it shows the method *can* work, not how often it will.
    """)


if __name__ == "__main__":
    app.run()
