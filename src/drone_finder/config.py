"""Paths. The dataset is only ever read; everything we generate goes in data/."""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATASET = Path(
    os.environ.get("DRONE_FINDER_DATASET", Path.home() / "Downloads/data_sets/plane_finder")
)
OUT = PROJECT / "data"
THUMBS = OUT / "thumbs"
INDEX = OUT / "index.parquet"
DINO = OUT / "models/dinov3_vits16/model.safetensors"
FEATURES = OUT / "features"
PCA = OUT / "pca.npz"
ANOMALY = OUT / "anomaly"
ANOMALY_HITS = OUT / "anomaly.parquet"
CLASSIFIER = OUT / "classifier.npz"
CLASSIFIER_TEST = OUT / "classifier_test.parquet"
DETECTIONS = OUT / "detections.parquet"
CLIP_CROPS = OUT / "clip_crops.npz"
BLIND_TEST = OUT / "blind_test.parquet"
BLIND_SUMMARY = OUT / "blind_test.json"
EXAMPLES = OUT / "training_examples.npz"
MINED = OUT / "mined.parquet"
DETECTOR = OUT / "detector"  # the object detector: weights and test results
SITE = OUT / "site"
ASSETS = SITE / "assets"  # photos and results, to host as a dataset
WEB = SITE / "web"  # the pages, to host as a static site
