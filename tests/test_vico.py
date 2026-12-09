"""Self-contained checks on synthetic features (no data or GPU needed). Run: pytest -q"""
import numpy as np
import torch

import vico
from vico.core import FisherProjection, Whitener, orthonormal_map, unit
from vico.protocol import session_sizes, scores_to_predictions, session_metrics


def synthetic(n_classes=18, n_base=12, per_train=25, per_test=6, d=32, d_att=48, seed=0):
    rng = np.random.RandomState(seed)
    centers, att_centers = rng.normal(size=(n_classes, d)) * 0.8, rng.normal(size=(n_classes, d_att)) * 0.8

    def draw(per):
        y = np.repeat(np.arange(n_classes), per)
        return dict(final=torch.tensor(centers[y] + rng.normal(size=(len(y), d))).float(),
                    attention=torch.tensor(att_centers[y] + rng.normal(size=(len(y), d_att))).float(),
                    labels=torch.tensor(y))

    train, test = draw(per_train), draw(per_test)
    text = torch.tensor(centers + 0.4 * rng.normal(size=centers.shape)).float()
    labels = train["labels"].numpy()
    supports = np.stack([[rng.choice(np.flatnonzero(labels == c), 10, replace=False) for c in range(n_base, n_classes)]
                         for _ in range(2)])
    return dict(text=text, train=train, test=test), supports


def test_whitener_and_fisher_outputs_are_unit_length():
    x = torch.randn(200, 16)
    y = torch.arange(200) % 5
    assert torch.allclose(Whitener(x)(x).norm(dim=1), torch.ones(200), atol=1e-5)
    projection = FisherProjection(x, y, 5, rank=32)
    assert projection.matrix.shape == (16, 4)  # at most n_base - 1 directions
    assert torch.allclose(projection(x).norm(dim=1), torch.ones(200), atol=1e-5)


def test_orthonormal_map_is_orthonormal_and_seeded():
    p = orthonormal_map(48, 32, 8181)
    assert torch.allclose(p.T @ p, torch.eye(32), atol=1e-5)
    assert torch.equal(p, orthonormal_map(48, 32, 8181)) and not torch.equal(p, orthonormal_map(48, 32, 8182))


def test_candidate_weights():
    grid = vico.candidate_weights()
    assert grid.shape == (16, 3) and np.allclose(grid.sum(1), 1)
    assert any(np.allclose(w, [1, 0, 0]) for w in grid) and np.allclose(grid[-1], 1 / 3)


def test_selection_uses_base_classes_only():
    bank, supports = synthetic()
    n_base, n_classes = 12, 18
    base = bank["train"]["labels"] < n_base
    args = (bank["train"]["final"][base], bank["train"]["attention"][base], bank["train"]["labels"][base],
            bank["text"][:n_base], n_classes, n_base)
    w1, _, _ = vico.choose_weights(*args)
    perturbed = bank["train"]["final"].clone()
    perturbed[~base] += 100.0  # new-class images must not matter
    base_perturbed = perturbed[base]
    w2, _, _ = vico.choose_weights(base_perturbed, *args[1:])
    assert np.allclose(w1, w2) and np.isclose(w1.sum(), 1)


def test_evaluation_runs_and_is_deterministic():
    bank, supports = synthetic()
    kwargs = dict(selection_seeds=(1,), projection_seeds=(2,), config=vico.ViewConfig())
    a = vico.evaluate_benchmark(bank, 12, 3, supports, **kwargs)
    b = vico.evaluate_benchmark(bank, 12, 3, supports, **kwargs)
    assert a == b
    assert a["sizes"] == session_sizes(12, 18, 3) == [12, 15, 18]
    assert 0 <= a["summary"]["last"] <= 100 and len(a["per_draw"]) == 2
    zero_shot = vico.evaluate_benchmark(bank, 12, 3, supports, fixed_weights=(0, 0, 1), **kwargs)
    assert zero_shot["summary"]["last"] > 50  # the synthetic names carry class information


def test_simplecil_runs():
    from vico.baselines import evaluate_simplecil

    bank, supports = synthetic()
    result = evaluate_simplecil(bank, 12, 3, supports)
    assert result["sizes"] == [12, 15, 18] and 0 < result["summary"]["last"] <= 100


def test_sessions_hide_unseen_classes():
    scores = np.random.RandomState(0).rand(10, 6)
    labels = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3])
    predictions = scores_to_predictions(scores, labels, [4, 6])
    assert (predictions[0][labels >= 4] == -1).all() and predictions[0][labels < 4].max() < 4
    metrics = session_metrics(predictions, labels, 4, [4, 6])
    assert len(metrics["sessions"]) == 2 and metrics["last"] == metrics["sessions"][-1]
