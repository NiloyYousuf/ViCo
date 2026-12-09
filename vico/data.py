"""Benchmark definitions and preparation of the evaluation split.

A *manifest* is a JSON file with the class names in class order and the image lists:

    {"dataset": "cub200", "class_names": [...], "num_base": 100, "increment": 10,
     "train": [{"path": "...", "label": 0}, ...], "test": [{"path": "...", "label": 0}, ...]}

Class order, training and test lists follow the files released with PFR (Pan et al., 2024); see the README.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .views import ViewConfig

# Number of base classes, new classes per session, and the whitening ridge of the article.
BENCHMARKS = {
    "cub200": dict(num_base=100, increment=10, whitening_ridge=0.1),
    "cars": dict(num_base=106, increment=10, whitening_ridge=1.0),
    "dogs": dict(num_base=80, increment=5, whitening_ridge=1.0),
    "aircraft": dict(num_base=60, increment=5, whitening_ridge=1.0),
}
SUPPORT_SEEDS = tuple(2026101401 + i for i in range(10))  # ten support draws
MIN_SUPPORT_POOL = 25  # unique training images wanted for every new class


def view_config(dataset: str) -> ViewConfig:
    return ViewConfig(whitening_ridge=BENCHMARKS[dataset]["whitening_ridge"])


def file_hash(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_evaluation_split(manifest: dict, root: str = ".", support_seeds=SUPPORT_SEEDS):
    """Remove exact duplicate images and draw the support sets.

    The same class order and session sizes as the manifest are kept.
    1. Files whose content (SHA-256 of the bytes) occurs with two different labels are removed.
    2. Of several files with identical content and the same label, the first one is kept (training files first).
    3. Where the training list holds fewer than 25 images of a new class (Cars, Dogs, Aircraft hold five), test
       images of that class are drawn with a fixed seed and moved into the training pool.
    Ten support draws follow: for every new class, ten training images (the first five form the 5-shot support).
    Returns a manifest with ``train``, ``test``, ``supports`` (draws x new classes x 10 indices into ``train``) and
    ``removed`` (the removed files with the reason).
    """
    dataset = manifest["dataset"]
    num_base, n_classes = manifest["num_base"], len(manifest["class_names"])
    rows = [dict(row, split=split) for split in ("train", "test") for row in manifest[split]]
    for row in rows:
        row["sha256"] = file_hash(Path(root) / row["path"])
    labels_of = {}
    for row in rows:
        labels_of.setdefault(row["sha256"], set()).add(row["label"])
    conflicting = {h for h, labels in labels_of.items() if len(labels) > 1}

    seen, kept, removed = set(), {"train": [], "test": []}, []
    for row in rows:
        if row["sha256"] in conflicting:
            removed.append(dict(row, reason="identical content with different labels"))
        elif row["sha256"] in seen:
            removed.append(dict(row, reason="duplicate content"))
        else:
            seen.add(row["sha256"])
            kept[row["split"]].append(row)

    train_counts = np.bincount([r["label"] for r in kept["train"]], minlength=n_classes)
    moved = set()
    for c in range(num_base, n_classes):
        wanted = 0 if (dataset == "cub200" and train_counts[c] >= 10) else max(0, MIN_SUPPORT_POOL - int(train_counts[c]))
        if wanted:
            pool = [i for i, r in enumerate(kept["test"]) if r["label"] == c]
            if len(pool) <= wanted:
                raise ValueError(f"class {c}: not enough test images to complete the support pool")
            moved.update(np.random.RandomState(20261014 + 1009 * c).choice(pool, wanted, replace=False).tolist())
    train = kept["train"] + [kept["test"][i] for i in sorted(moved)]
    test = [r for i, r in enumerate(kept["test"]) if i not in moved]
    labels = np.asarray([r["label"] for r in train])
    supports = [[np.random.RandomState(seed + 1009 * c).choice(np.flatnonzero(labels == c), 10, replace=False).tolist()
                 for c in range(num_base, n_classes)] for seed in support_seeds]
    keep_keys = ("path", "label", "sha256")
    return dict(manifest, train=[{k: r[k] for k in keep_keys} for r in train],
                test=[{k: r[k] for k in keep_keys} for r in test], supports=supports,
                removed=[{k: r[k] for k in keep_keys + ("split", "reason")} for r in removed],
                support_seeds=list(support_seeds))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
