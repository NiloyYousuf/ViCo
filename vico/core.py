"""Linear-algebra building blocks of ViCo: whitening, Fisher directions, and the fixed random projection."""
from __future__ import annotations

import numpy as np
import scipy.linalg
import torch
import torch.nn.functional as F


def unit(x: torch.Tensor) -> torch.Tensor:
    """Scale every row to unit length (in float32)."""
    return F.normalize(x.float(), dim=-1)


def class_means(x: torch.Tensor, y: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Mean of the rows of x for each class 0..n_classes-1."""
    sums = x.new_zeros(n_classes, x.shape[-1])
    sums.index_add_(0, y, x)
    counts = torch.bincount(y, minlength=n_classes).to(x.dtype)[:, None].clamp_min(1)
    return sums / counts


def orthonormal_map(d_in: int, d_out: int, seed: int) -> torch.Tensor:
    """First d_out columns of the orthogonal factor of a seeded Gaussian d_in x d_in matrix.

    The matrix is random and orthonormal, so nothing is fitted to data. It brings the attention output
    (768 values for ViT-B/16) to the width of the final embedding (512 values).
    """
    gaussian = np.random.RandomState(seed).normal(size=(d_in, d_in))
    return torch.tensor(np.linalg.qr(gaussian)[0][:, :d_out].copy()).float()


class Whitener:
    """Centering and partial whitening fitted on the base-class images.

    The map is z = unit((x - mu) W) with W = U diag((lambda_j + rho * mean(lambda))^(-p/2)), where lambda_j and U
    are the eigenvalues and eigenvectors of the covariance of the base images. ``power`` is p and ``ridge`` is rho.
    """

    def __init__(self, x_base: torch.Tensor, power: float = 0.75, ridge: float = 1.0, floor: float = 1e-9):
        data = x_base.double()
        mean = data.mean(0)
        centered = data - mean
        covariance = (centered.T @ centered) / max(1, len(centered) - 1)
        values, vectors = scipy.linalg.eigh(covariance.cpu().numpy())
        values = torch.tensor(values.copy()).float().clamp_min(0)
        vectors = torch.tensor(vectors.copy()).float()
        self.mean = mean.float()
        self.matrix = vectors * (values + ridge * values.mean()).clamp_min(floor).pow(-0.5 * power)[None]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return unit((x - self.mean) @ self.matrix)


class FisherProjection:
    """Directions that separate the base classes (Fisher's criterion) fitted on the base-class images.

    The columns of the projection are the leading generalized eigenvectors of S_b G = (S_w + gamma I) G eta, with
    gamma = ridge_scale * trace(S_w) / d. At most (number of base classes - 1) directions are useful.
    """

    def __init__(self, x_base: torch.Tensor, y_base: torch.Tensor, n_base: int, rank: int = 32,
                 ridge_scale: float = 1.0):
        data = x_base.double()
        means = class_means(data, y_base, n_base)
        mean = data.mean(0)
        residual = data - means[y_base]
        within = residual.T @ residual / max(1, len(data) - n_base)
        centered = means - means.mean(0)
        between = centered.T @ centered / max(1, n_base - 1)
        gamma = float(torch.trace(within) / len(within)) * ridge_scale
        _, vectors = scipy.linalg.eigh(between.numpy(), (within + gamma * torch.eye(len(within))).numpy())
        self.matrix = torch.tensor(vectors[:, ::-1].copy()).float()[:, :min(rank, n_base - 1)]
        self.mean = mean.float()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return unit((x - self.mean) @ self.matrix)
