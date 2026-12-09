"""SimpleCIL: nearest class mean in the final embedding (zero-shot CLIP and equal weights are in ``classifier``)."""
from __future__ import annotations

import numpy as np
import torch

from .core import class_means, unit
from .protocol import scores_to_predictions, session_metrics, session_sizes


def evaluate_simplecil(bank, n_base, increment, supports, shots=5):
    """Cosine to the mean of the unit-length final embeddings; new classes use their support images."""
    n_classes = bank["text"].shape[0]
    train, test = bank["train"], bank["test"]
    labels, query_labels = train["labels"].long(), test["labels"].numpy()
    features, queries = unit(train["final"]), unit(test["final"])
    sizes = session_sizes(n_base, n_classes, increment)
    draws = []
    for support in supports:
        references = class_means(features, labels, n_classes)
        references[n_base:] = features[torch.as_tensor(np.asarray(support)[:, :shots])].mean(1)
        scores = (queries @ unit(references).T).numpy()
        draws.append(session_metrics(scores_to_predictions(scores, query_labels, sizes), query_labels, n_base, sizes))
    summary = {key: float(np.mean([d[key] for d in draws])) for key in ("last", "average", "base", "new")}
    return {"sizes": sizes, "summary": summary, "per_draw": draws}
