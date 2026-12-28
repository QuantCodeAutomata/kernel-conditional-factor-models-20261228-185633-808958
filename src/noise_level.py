"""Noise level lambda_*, approximation error delta_G and trace norm of Q h0 (Corollary 6.4)."""

from typing import NamedTuple

import numpy as np

from data.generate_synthetic import Panel, return_function
from src import config
from src.estimator import evaluate_basis, fitted_returns, panel_statistics
from src.kernels import ModelBasis


class NoiseMoments(NamedTuple):
    """Sums over periods of B, of b b^T and of M^{-1} ||h0(x) - (Q h0)(x)||^2."""

    second: np.ndarray
    approximation: np.ndarray
    squared_error: float
    periods: int

    def __add__(self, other: "NoiseMoments") -> "NoiseMoments":  # type: ignore[override]
        """Pool the periods of two panels."""
        return NoiseMoments(*(x + y for x, y in zip(self, other)))


def _nystroem_grid(basis: ModelBasis) -> tuple[np.ndarray, np.ndarray | None]:
    """Nystroem points as (1, m, dim) and their values of chi as (1, m)."""
    points = basis.asset.points
    if basis.common is None:
        return points[None], None
    values = basis.common.points[:, 0]
    grid = np.repeat(points, len(values), axis=0)
    return grid[None], np.tile(values, len(points))[None]


def projection_coefficients(basis: ModelBasis, model: int, draws: np.ndarray) -> np.ndarray:
    """Rows L^+ (h0(z_1), .., h0(z_m))^T, the coefficients of Q h0, one row per draw."""
    points, chi = _nystroem_grid(basis)
    values = return_function(model, draws, points, chi)
    if basis.common is None:
        return values @ basis.asset.pinv_factor.T
    # L^+ is a Kronecker product for the product grid.
    tensor = values.reshape(len(draws), len(basis.asset.points), -1)
    return (basis.asset.pinv_factor @ tensor @ basis.common.pinv_factor.T).reshape(len(draws), -1)


def panel_noise_moments(basis: ModelBasis, model: int, panel: Panel) -> NoiseMoments:
    """Sums of the three quantities over the periods of one panel."""
    values = evaluate_basis(basis, panel)
    projection = fitted_returns(values, projection_coefficients(basis, model, panel.draws))
    residual = panel.noise_free - projection
    stats = panel_statistics(values, residual)  # its a_t is the vector b of period t
    periods = len(residual)
    p1, q = stats.b_asset.shape[1], stats.common.shape[1]
    # sum_t B1_t (x) phi_t phi_t^T without forming the Kronecker products of the periods
    outer = (stats.common[:, :, None] * stats.common[:, None, :]).reshape(periods, -1)
    second = (stats.b_asset.reshape(periods, -1).T @ outer).reshape(p1, p1, q, q)
    second = second.transpose(0, 2, 1, 3).reshape(p1 * q, p1 * q)
    return NoiseMoments(second, stats.a.T @ stats.a, float(stats.c.sum()), periods)


def noise_level(moments: NoiseMoments, noise_std: float, assets: int) -> tuple[float, float]:
    """lambda_* and delta_G.

    lambda_*^2 is the largest eigenvalue of (s^2 / M) E[B] + E[b b^T] (Appendix C).
    """
    matrix = noise_std**2 / assets * moments.second + moments.approximation
    largest = np.linalg.eigvalsh(matrix / moments.periods)[-1]
    return float(np.sqrt(largest)), float(np.sqrt(moments.squared_error / moments.periods))


def _second_moment_root(means: tuple[float, ...], stds: tuple[float, ...]) -> np.ndarray:
    """R with R^T R = E[F F^T] = diag(stds^2) + means means^T for independent factors."""
    return np.vstack([np.diag(stds), np.array(means)])


def projection_trace_norm(basis: ModelBasis, model: int) -> float:
    """||Q h0||_{S_1}: sum of the square roots of the eigenvalues of E[c0 c0^T].

    c0 is linear in the normal factors, so E[c0 c0^T] = W^T W where the rows of W are the
    coefficients for the rows of the root of E[F F^T]; the singular values of W are summed.
    In model 2 the expectation over zeta is a Gauss-Legendre quadrature.
    """
    if model == 1:
        root = _second_moment_root(config.MODEL1_FACTOR_MEANS, config.MODEL1_FACTOR_STDS)
        rows = projection_coefficients(basis, model, root)
    elif model == 3:
        root = _second_moment_root(config.MODEL3_FACTOR_MEANS, config.MODEL3_FACTOR_STDS)
        rows = projection_coefficients(basis, model, root)
    elif model == 2:
        root = _second_moment_root(config.MODEL2_XI_MEANS, config.MODEL2_XI_STDS)
        nodes, weights = np.polynomial.legendre.leggauss(config.QUADRATURE_NODES)
        draws = np.column_stack([np.tile(root, (len(nodes), 1)), np.repeat(nodes, len(root))])
        scale = np.sqrt(np.repeat(weights, len(root)) / 2.0)  # density 1/2 on [-1, 1]
        rows = projection_coefficients(basis, model, draws) * scale[:, None]
    else:
        raise ValueError(f"unknown model {model}")
    return float(np.linalg.norm(rows, "nuc"))


def error_bound(lam: float, trace_norm: float, approximation_error: float) -> float:
    """Right-hand side of (34) for lambda = lambda_*."""
    return float(np.sqrt(2.0 * lam * trace_norm) + approximation_error)
