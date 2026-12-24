# Setup and commands

How to run every step of [the search](../README.md) yourself.

```sh
uv sync
uv run python -m drone_finder.index                # once: catalogue images, make thumbnails
uv run python -m drone_finder.embed --limit 50     # try DINOv3 on 50 photos (drop --limit for all)
uv run python -m drone_finder.anomaly              # score how unusual each patch is
uv run python -m drone_finder.classify             # train the plane classifier
uv run python -m drone_finder.rerank               # prepare close-ups for CLIP
uv run python -m drone_finder.blind_test           # the final test on the real plane
uv run python -m drone_finder.site_photos          # website: public photo copies, no embedded data
uv run python -m drone_finder.site_results         # website: heatmaps, close-ups and rankings
uv run python -m drone_finder.site                 # website: build it and open it on this computer
uv run marimo run notebooks/plane_search.py        # read the notebook (marimo edit to change it)
```

The dataset is expected in `~/Downloads/data_sets/plane_finder`. To use another folder, set
`DRONE_FINDER_DATASET`. It is only read; generated files go in `data/`. The layout:

```
plane_finder/
  scans/rgb, scans/thermal            the original search area, no plane
  blind_test/flight_*/rgb, thermal    the later flight, with the real plane
  synthetic/images, synthetic/masks   scan photos with a fake plane, and where it is
  extras/                             files the search does not use
  archives/                           the original zip files
```

- `src/drone_finder/index.py`: step 1, image index and thumbnails
- `src/drone_finder/embed.py`: step 2, DINOv3 patch features (about 33 GB for every photo)
- `src/drone_finder/anomaly.py`: step 3, anomaly scores and heatmaps
- `src/drone_finder/classify.py`: step 4, plane classifier and its held-out tests
- `src/drone_finder/rerank.py`: step 5, re-ranking by description with CLIP
- `src/drone_finder/blind_test.py`: step 6, the final test with every setting fixed
- `src/drone_finder/search.py`: feature overlays and similar-patch search
- `src/drone_finder/gallery.*`: reusable gallery and zoom viewer
- `site/`: the website's pages, built into `data/site/web`, with photos and results in `data/site/assets`
- `notebooks/plane_search.py`: the write-up

The DINOv3 weights go in `data/models/dinov3_vits16/model.safetensors`, from
[timm on Hugging Face](https://huggingface.co/timm/vit_small_patch16_dinov3.lvd1689m), under
Meta's DINOv3 licence.
