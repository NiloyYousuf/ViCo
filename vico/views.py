"""The three views of ViCo and the cosine scores they give.

Attention view (A): output of the last attention layer, mapped by a fixed random orthonormal matrix and whitened.
Fisher view (F): final embedding projected onto Fisher directions fitted on the base classes.
Text view (T): final embedding compared with the encoded class names.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .core import FisherProjection, Whitener, class_means, orthonormal_map, unit

VIEW_ORDER = ("A", "F", "T")


@dataclass(frozen=True)
class ViewConfig:
    """Settings of the views. The defaults are those of the article (CUB200 uses whitening_ridge=0.1)."""

    whitening_power: float = 0.75
    whitening_ridge: float = 1.0
    fisher_rank: int = 32
    fisher_ridge: float = 1.0
    projection_seed: int = 8181


class FittedViews:
    """Everything that is fitted on the base classes: the attention whitening and the Fisher projection."""

    def __init__(self, final_base, attention_base, labels_base, n_base, config: ViewConfig):
        self.config = config
        width_in, width_out = attention_base.shape[1], final_base.shape[1]
        self.projection = None if width_in == width_out else orthonormal_map(width_in, width_out, config.projection_seed)
        self.whitener = Whitener(self._attention_input(attention_base), config.whitening_power, config.whitening_ridge)
        self.fisher = FisherProjection(unit(final_base), labels_base, n_base, config.fisher_rank, config.fisher_ridge)

    def _attention_input(self, attention):
        return unit(attention if self.projection is None else attention @ self.projection)

    def attention_features(self, attention):
        return self.whitener(self._attention_input(attention))

    def fisher_features(self, final):
        return self.fisher(unit(final))


def view_scores(views: FittedViews, train, query, text, labels_train, n_base, support):
    """Cosine scores of the query images for every class in the three views.

    train/query: dicts with 'final' and 'attention' features; text: encoded class names (n_classes x d);
    labels_train: labels of the training images; support: array (n_new_classes x K) of training-image indices that
    represent the new classes. Base classes are represented by the mean of all their training images.
    Returns an array of shape (n_query, 3, n_classes) with the views in the order A, F, T.
    """
    n_classes = text.shape[0]
    scores = []
    for features_train, features_query in (
        (views.attention_features(train["attention"]), views.attention_features(query["attention"])),
        (views.fisher_features(train["final"]), views.fisher_features(query["final"])),
    ):
        references = class_means(features_train, labels_train, n_classes)
        references[n_base:] = features_train[torch.as_tensor(support)].mean(1)
        scores.append((unit(features_query) @ unit(references).T).numpy())
    scores.append((unit(query["final"]) @ unit(text).T).numpy())
    return np.stack(scores, axis=1)
