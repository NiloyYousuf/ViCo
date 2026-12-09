"""Few-shot class-incremental protocol: session schedule, support sets, metrics, and pseudo-incremental tasks."""
from __future__ import annotations

import numpy as np
import torch


def session_sizes(n_base: int, n_classes: int, increment: int):
    """Number of classes seen after the base session and after each incremental session."""
    sizes = [n_base] + list(range(n_base + increment, n_classes + 1, increment))
    if sizes[-1] != n_classes:
        sizes.append(n_classes)
    return sizes


def scores_to_predictions(scores: np.ndarray, labels: np.ndarray, sizes):
    """Prediction of every query image in every session (-1 for images of classes not yet seen)."""
    predictions = np.full((len(sizes), len(labels)), -1, dtype=np.int64)
    for j, n in enumerate(sizes):
        seen = labels < n
        predictions[j, seen] = scores[seen, :n].argmax(1)
    return predictions


def session_metrics(predictions: np.ndarray, labels: np.ndarray, n_base: int, sizes):
    """Accuracy after every session, and base and new accuracy after the last one (all in percent)."""
    accuracy = []
    for j, n in enumerate(sizes):
        seen = labels < n
        accuracy.append(100.0 * float((predictions[j, seen] == labels[seen]).mean()))
    last = predictions[-1]
    base = labels < n_base
    new = ~base
    return {
        "sessions": accuracy,
        "last": accuracy[-1],
        "average": float(np.mean(accuracy)),
        "base": 100.0 * float((last[base] == labels[base]).mean()),
        "new": 100.0 * float((last[new] == labels[new]).mean()) if new.any() else None,
    }


def class_accuracy(predictions: np.ndarray, labels: np.ndarray, n_classes: int):
    """Accuracy of every class (percent) for a stack of predictions with shape (draws, queries)."""
    return np.stack([100.0 * (predictions[:, labels == c] == c).mean(1) for c in range(n_classes)], axis=1)


def pseudo_incremental_tasks(labels, n_base_classes: int, n_classes_final: int, n_final_base: int,
                             selection_seed: int, n_repeats: int = 3, max_query: int = 15):
    """Pseudo-incremental tasks made from base classes only (used to choose the view weights).

    The base classes are split at random into two halves; the first half (the selection half) is reshuffled in each
    repetition, and the first floor(pi * n) classes of the shuffle are pseudo-base classes, where pi is the share of
    base classes in the final session of the benchmark. A quarter of the images of every class (at most
    ``max_query``) are held out as queries. Returns a list of dicts with the keys ``order`` (class order),
    ``n_base`` (pseudo-base classes), ``train`` and ``query`` (image indices into the base-class arrays) and their
    labels in the task (``train_labels``, ``query_labels``).
    """
    labels = np.asarray(labels)
    halves = np.array_split(np.random.RandomState(selection_seed).permutation(n_base_classes), 2)
    pi = n_final_base / n_classes_final
    pools = [np.flatnonzero(labels == c) for c in range(n_base_classes)]
    tasks = []
    for repeat in range(n_repeats):
        order = np.random.RandomState(100001 + repeat).permutation(halves[0])
        n_pseudo_base = min(len(order) - 2, max(2, int(np.floor(pi * len(order)))))
        train, query, train_labels, query_labels = [], [], [], []
        for j, c in enumerate(order):
            pool = np.random.RandomState(102001 + 1009 * int(c) + repeat).permutation(pools[int(c)])
            n_query = min(max_query, len(pool) // 4)
            if len(pool) - n_query < 5 or n_query < 1:
                raise ValueError(f"class {int(c)} has too few images for a pseudo-incremental task")
            query.extend(pool[:n_query])
            train.extend(pool[n_query:])
            query_labels.extend([j] * n_query)
            train_labels.extend([j] * (len(pool) - n_query))
        tasks.append(dict(order=order, n_base=n_pseudo_base, pi=pi, train=np.asarray(train), query=np.asarray(query),
                          train_labels=torch.tensor(train_labels), query_labels=np.asarray(query_labels)))
    return tasks


def pseudo_support(train_labels: torch.Tensor, n_base: int, draw: int, shots: int):
    """K support images (indices into the task's training images) for every pseudo-new class and a draw index."""
    labels = train_labels.numpy()
    rows = []
    for c in range(n_base, int(labels.max()) + 1):
        pool = np.flatnonzero(labels == c)
        rows.append(np.random.RandomState(31000 + draw * 1009 + c).permutation(pool)[:shots])
    return np.stack(rows)
