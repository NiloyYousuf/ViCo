"""ViCo: fit on the base classes, then score the test images in any session."""
from __future__ import annotations

import numpy as np
import torch

from .protocol import scores_to_predictions, session_metrics, session_sizes
from .selection import choose_weights
from .views import FittedViews, ViewConfig, view_scores


class ViCo:
    """Training-free classifier that combines the attention, Fisher and text views of a frozen CLIP model.

    ``fit`` uses only the base-class training images and the base-class names. ``scores`` then compares test images
    with one reference per class in each view; references of new classes come from their K support images.
    """

    def __init__(self, n_base: int, n_classes: int, config: ViewConfig = ViewConfig(), shots: int = 5,
                 selection_seed: int = 92423):
        self.n_base, self.n_classes = n_base, n_classes
        self.config, self.shots, self.selection_seed = config, shots, selection_seed
        self.weights = None
        self.views = None

    def fit(self, train, labels, text, fixed_weights=None):
        """train: dict with 'final' and 'attention' features of the training images; labels: their labels;
        text: encoded names of all classes. Only base-class rows are used.
        fixed_weights: optional (w_A, w_F, w_T) that replaces the selection (equal weights, single views)."""
        base = labels < self.n_base
        final, attention, y = train["final"][base], train["attention"][base], labels[base]
        if fixed_weights is None:
            self.weights, _, _ = choose_weights(final, attention, y, text[: self.n_base], self.n_classes,
                                                self.n_base, self.shots, self.selection_seed, self.config)
        else:
            self.weights = np.asarray(fixed_weights, dtype=np.float32)
        self.views = FittedViews(final, attention, y, self.n_base, self.config)
        return self

    def view_scores(self, train, labels, query, text, support):
        """Scores of every view, shape (queries, 3, classes) in the order attention, Fisher, text."""
        return view_scores(self.views, train, query, text, labels, self.n_base, support)

    def scores(self, train, labels, query, text, support):
        """Weighted sum of the three cosine scores, shape (queries, classes)."""
        return np.einsum("qec,e->qc", self.view_scores(train, labels, query, text, support), self.weights)


def evaluate_benchmark(bank, n_base, increment, supports, selection_seeds=(92423, 92424, 92425),
                       projection_seeds=(8181, 8182, 8183), config: ViewConfig = ViewConfig(), shots=5,
                       fixed_weights=None):
    """Evaluate ViCo on one benchmark for every support draw.

    bank: {'text', 'train': {'final','attention','labels'}, 'test': {...}} (see README);
    supports: array (draws, new classes, >= shots) of training-image indices.
    For each draw, the metrics are averaged over the selection-seed x projection-seed combinations.
    fixed_weights=(w_A, w_F, w_T) skips the weight selection: (1/3, 1/3, 1/3) gives equal weights and (0, 0, 1) is
    zero-shot CLIP.
    """
    text = bank["text"].float()
    n_classes = text.shape[0]
    train, test = bank["train"], bank["test"]
    labels, query_labels = train["labels"].long(), test["labels"].numpy()
    sizes = session_sizes(n_base, n_classes, increment)
    per_draw = [[] for _ in supports]
    for selection_seed in selection_seeds:
        for projection_seed in projection_seeds:
            cell = ViewConfig(**{**config.__dict__, "projection_seed": projection_seed})
            model = ViCo(n_base, n_classes, cell, shots, selection_seed).fit(train, labels, text, fixed_weights)
            for draw, support in enumerate(supports):
                scores = model.scores(train, labels, test, text, np.asarray(support)[:, :shots])
                predictions = scores_to_predictions(scores, query_labels, sizes)
                per_draw[draw].append(session_metrics(predictions, query_labels, n_base, sizes))
    draws = []
    for cells in per_draw:
        draws.append({key: (np.mean([c[key] for c in cells], axis=0).tolist() if key == "sessions"
                            else float(np.mean([c[key] for c in cells]))) for key in cells[0]})
    summary = {key: float(np.mean([d[key] for d in draws])) for key in ("last", "average", "base", "new")}
    return {"sizes": sizes, "summary": summary, "per_draw": draws,
            "selection_seeds": list(selection_seeds), "projection_seeds": list(projection_seeds)}
