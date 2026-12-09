"""Checks of the evaluation-split builder on tiny fake image files. Run: pytest -q"""
import numpy as np

from vico.data import build_evaluation_split


def make_manifest(tmp_path, n_classes=4, num_base=2, per_train=6, per_test=40):
    rows = {"train": [], "test": []}
    counter = 0
    for split, per in (("train", per_train), ("test", per_test)):
        for label in range(n_classes):
            count = per if (split == "test" or label < num_base) else 2  # new classes: few training images
            for _ in range(count):
                (tmp_path / f"{counter}.bin").write_bytes(f"image {counter}".encode())
                rows[split].append(dict(path=f"{counter}.bin", label=label))
                counter += 1
    return dict(dataset="dogs", class_names=[str(i) for i in range(n_classes)], num_base=num_base, increment=1, **rows)


def test_duplicates_and_conflicts_are_removed(tmp_path):
    manifest = make_manifest(tmp_path)
    # the first test image of class 0 is a byte copy of the first training image of class 0 (same label)
    (tmp_path / manifest["test"][0]["path"]).write_bytes((tmp_path / manifest["train"][0]["path"]).read_bytes())
    # the second test image of class 0 has the content of a training image of class 1 (different label)
    (tmp_path / manifest["test"][1]["path"]).write_bytes((tmp_path / manifest["train"][6]["path"]).read_bytes())
    (tmp_path / manifest["train"][6]["path"]).write_bytes((tmp_path / manifest["train"][6]["path"]).read_bytes())
    split = build_evaluation_split(manifest, str(tmp_path))
    reasons = sorted(r["reason"] for r in split["removed"])
    assert reasons == ["duplicate content", "identical content with different labels", "identical content with different labels"]
    train_hashes = {r["sha256"] for r in split["train"]}
    assert not train_hashes & {r["sha256"] for r in split["test"]}


def test_support_pool_and_support_sets(tmp_path):
    manifest = make_manifest(tmp_path)
    split = build_evaluation_split(manifest, str(tmp_path))
    labels = np.asarray([r["label"] for r in split["train"]])
    assert all((labels == c).sum() >= 25 for c in (2, 3))  # moved test images complete the pool of new classes
    supports = np.asarray(split["supports"])
    assert supports.shape == (10, 2, 10)
    assert all(len(set(row)) == 10 for draw in supports for row in draw)
    assert (labels[supports[:, 0]] == 2).all() and (labels[supports[:, 1]] == 3).all()
    # fixed seeds: the split is reproducible
    assert build_evaluation_split(manifest, str(tmp_path))["supports"] == split["supports"]
