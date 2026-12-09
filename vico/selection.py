"""Choosing the view weights on the base classes only."""
from __future__ import annotations

import itertools

import numpy as np
import torch

from .protocol import class_accuracy, pseudo_incremental_tasks, pseudo_support
from .views import FittedViews, ViewConfig, view_scores

N_STEPS = 4  # weights are multiples of 1/4


def candidate_weights():
    """The 16 candidate weight vectors (w_A, w_F, w_T): all multiples of 0.25 that sum to 1, then equal thirds.

    The grid contains every single view and every pair, so the selection can drop a view.
    """
    grid = []
    for t, a, f in itertools.product(range(N_STEPS + 1), repeat=3):  # fixed enumeration order (T, A, F)
        if t + a + f == N_STEPS:
            grid.append((a / N_STEPS, f / N_STEPS, t / N_STEPS))
    grid.append((1 / 3, 1 / 3, 1 / 3))
    return np.asarray(grid, dtype=np.float32)


def objective(scores, labels, n_base, pi, weights):
    """Value of every candidate weight vector on one pseudo-incremental task.

    scores: (draws, queries, 3, classes). The objective is pi * (mean accuracy over pseudo-base classes)
    + (1 - pi) * (mean accuracy over pseudo-new classes), averaged over the draws.
    """
    n_classes = scores.shape[-1]
    values = []
    for w in weights:
        predictions = np.einsum("sqec,e->sqc", scores, w).argmax(2)
        per_class = class_accuracy(predictions, labels, n_classes)
        values.append(float((pi * per_class[:, :n_base].mean(1) + (1 - pi) * per_class[:, n_base:].mean(1)).mean()))
    return np.asarray(values)


def choose_weights(final_base, attention_base, labels_base, text_base, n_classes, n_final_base, shots=5,
                   selection_seed=92423, config: ViewConfig = ViewConfig(), n_draws=3):
    """Choose (w_A, w_F, w_T) using only the base-class training images and the base-class names.

    Pseudo-incremental tasks are built from the first half of a random split of the base classes. In every task the
    views are fitted on the pseudo-base classes, and K images represent each pseudo-new class (``n_draws`` draws).
    The weights with the highest mean objective are chosen; ties go to the candidate closest to equal weights, then
    to the earliest candidate. Returns (weights, candidate weights, objective of every candidate).
    """
    n_base = text_base.shape[0]
    tasks = pseudo_incremental_tasks(labels_base.numpy(), n_base, n_classes, n_final_base, selection_seed)
    grid = candidate_weights()
    surfaces = []
    for task in tasks:
        train_final, query_final = final_base[task["train"]], final_base[task["query"]]
        train_att, query_att = attention_base[task["train"]], attention_base[task["query"]]
        views = FittedViews(train_final[task["train_labels"] < task["n_base"]],
                            train_att[task["train_labels"] < task["n_base"]],
                            task["train_labels"][task["train_labels"] < task["n_base"]], task["n_base"], config)
        text = text_base[torch.as_tensor(task["order"])]
        stack = []
        for draw in range(n_draws):
            support = pseudo_support(task["train_labels"], task["n_base"], draw, shots)
            stack.append(view_scores(views, dict(final=train_final, attention=train_att),
                                     dict(final=query_final, attention=query_att), text, task["train_labels"],
                                     task["n_base"], support))
        surfaces.append(objective(np.stack(stack), task["query_labels"], task["n_base"], task["pi"], grid))
    values = np.mean(surfaces, axis=0)
    equal = np.full(3, 1 / 3)
    best = max(range(len(grid)), key=lambda i: (float(values[i]), -float(np.abs(grid[i] - equal).sum()), -i))
    return grid[best], grid, values
