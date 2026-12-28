"""Matern product kernels and the Nystroem subspace G of Section 4.3."""

from typing import NamedTuple

import numpy as np
from sklearn.gaussian_process.kernels import Matern

from src import config

_BLOCK_ROWS = 10_000  # rows evaluated at once, limits the peak memory


def matern(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """k_o(u_i, v_j) = (1 + 4 sqrt(3)|u_i - v_j|) exp(-4 sqrt(3)|u_i - v_j|) for vectors u, v."""
    # scikit-learn Matern kernel with nu = 3/2 and length scale 1/4
    kernel = Matern(length_scale=config.MATERN_LENGTH_SCALE, nu=config.MATERN_NU)
    return kernel(np.reshape(u, (-1, 1)), np.reshape(v, (-1, 1)))


def product_kernel(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Product of k_o over the coordinates (Eq. 37); x is (n, dim), z is (m, dim)."""
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1]:
        raise ValueError("x and z must be matrices with the same number of columns")
    gram = matern(x[:, 0], z[:, 0])
    for j in range(1, x.shape[1]):
        gram *= matern(x[:, j], z[:, j])
    return gram


class NystroemBasis(NamedTuple):
    """Orthonormal basis psi(z) = L^+ k_m(z) of the span of k(z_1, .), .., k(z_m, .) (Eq. 26).

    points: Nystroem points, shape (m, dim).
    pinv_factor: L^+ of K_m = L L^T, shape (p, m).
    eigenvalues: the p retained eigenvalues of K_m.
    """

    points: np.ndarray
    pinv_factor: np.ndarray
    eigenvalues: np.ndarray

    def evaluate(self, x: np.ndarray) -> np.ndarray:
        """Matrix with the rows psi(x_i)^T, shape (n, p)."""
        blocks = [
            product_kernel(x[i : i + _BLOCK_ROWS], self.points) @ self.pinv_factor.T
            for i in range(0, len(x), _BLOCK_ROWS)
        ]
        return np.concatenate(blocks)


def nystroem_basis(points: np.ndarray) -> NystroemBasis:
    """Factor K_m = L L^T by its eigendecomposition, L = U diag(sqrt(eigenvalues))."""
    eigenvalues, vectors = np.linalg.eigh(product_kernel(points, points))
    keep = eigenvalues > config.RANK_TOLERANCE * eigenvalues[-1]
    eigenvalues, vectors = eigenvalues[keep], vectors[:, keep]
    return NystroemBasis(points, (vectors / np.sqrt(eigenvalues)).T, eigenvalues)


class ModelBasis(NamedTuple):
    """Basis of G for the kernel k(1) or k(1)k(2).

    For k(1)k(2) the Nystroem points are the product of the points y_j and the values chi_l,
    so K_m is the Kronecker product of the two Gram matrices and the basis functions are the
    products psi_j(y) phi_l(chi). ``common`` is None if the loadings do not depend on chi.
    """

    asset: NystroemBasis
    common: NystroemBasis | None

    @property
    def dimension(self) -> int:
        """p = dim G."""
        return len(self.asset.eigenvalues) * (
            1 if self.common is None else len(self.common.eigenvalues)
        )


def model_basis(model: int, use_common: bool) -> ModelBasis:
    """Nystroem basis of Section 7.1 for a model; ``use_common`` selects k(1)k(2) in model 3."""
    if use_common and model != 3:
        raise ValueError("only model 3 has a common component")
    if model == 2:
        points = np.linspace(-1.0, 1.0, config.MODEL2_NYSTROEM_POINTS)[:, None]
    elif model in (1, 3):
        axis = np.linspace(-1.0, 1.0, config.GRID_POINTS_PER_AXIS)
        points = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    else:
        raise ValueError(f"unknown model {model}")
    asset = nystroem_basis(points)
    if not use_common:
        return ModelBasis(asset, None)
    limit = config.COMMON_GRID_LIMIT
    common = nystroem_basis(np.linspace(-limit, limit, config.COMMON_GRID_POINTS)[:, None])
    # The product basis equals the basis of the full Gram matrix only without dropped eigenvalues.
    smallest = asset.eigenvalues[0] * common.eigenvalues[0]
    largest = asset.eigenvalues[-1] * common.eigenvalues[-1]
    full_rank = len(asset.eigenvalues) == len(points) and len(common.eigenvalues) == len(
        common.points
    )
    if not full_rank or smallest <= config.RANK_TOLERANCE * largest:
        raise ValueError("the Gram matrix of the product kernel is numerically singular")
    return ModelBasis(asset, common)
