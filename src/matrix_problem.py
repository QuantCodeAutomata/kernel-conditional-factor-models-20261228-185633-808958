"""The matrix problem with trace norm penalty (Eq. 25) and its solver (Algorithm 1).

The basis functions are products psi_j(y) phi_l(chi) of functions of the asset-specific
characteristics and of the common component. chi is constant in a period, so
B_t = B1_t (x) phi_t phi_t^T with B1_t = M^{-1} psi(y_t)^T psi(y_t), and B_t g is computed
without forming B_t. Without a common component phi_t = 1 and B_t = B1_t.
"""

from typing import NamedTuple

import numpy as np

from src import config


class PeriodStatistics(NamedTuple):
    """a_t, B_t, c_t of Eq. (23).

    a: rows a_t^T, shape (T, p) with p = p1 q.
    b_asset: B1_t, shape (T, p1, p1).
    common: phi_t, shape (T, q).
    c: mean squared returns, shape (T,).
    """

    a: np.ndarray
    b_asset: np.ndarray
    common: np.ndarray
    c: np.ndarray


class Solution(NamedTuple):
    """Result of Algorithm 1.

    matrix: G, shape (T, p). singular_values, right_vectors: the positive s_j and the e_j
    (rows) of the last proximal step. objective, gap: Phi(G) and the duality gap.
    iterations: number of passes through steps 3 to 5.
    """

    matrix: np.ndarray
    singular_values: np.ndarray
    right_vectors: np.ndarray
    objective: float
    gap: float
    iterations: int

    @property
    def num_factors(self) -> int:
        """d_hat_T of Eq. (28)."""
        return len(self.singular_values)


def period_statistics(
    psi: np.ndarray, common: np.ndarray, returns: np.ndarray
) -> PeriodStatistics:
    """One pass over the panel; psi is (T, M, p1), common (T, q), returns (T, M)."""
    periods, assets, _ = psi.shape
    if returns.shape != (periods, assets) or common.shape[0] != periods:
        raise ValueError("psi, common and returns do not have matching shapes")
    transposed = psi.transpose(0, 2, 1)
    a_asset = (transposed @ returns[:, :, None])[:, :, 0] / assets
    a = (a_asset[:, :, None] * common[:, None, :]).reshape(periods, -1)
    return PeriodStatistics(a, transposed @ psi / assets, common, (returns**2).mean(axis=1))


def apply_b(stats: PeriodStatistics, matrix: np.ndarray) -> np.ndarray:
    """Matrix with the rows (B_t g_t)^T."""
    periods, width = stats.common.shape
    tensor = matrix.reshape(periods, -1, width)
    contracted = stats.b_asset @ (tensor @ stats.common[:, :, None])
    return (contracted * stats.common[:, None, :]).reshape(periods, -1)


def lambda_max(stats: PeriodStatistics) -> float:
    """Threshold lambda_max,T = T^{-1/2} ||A||_op (Eq. 24)."""
    return _operator_norm(stats.a) / np.sqrt(len(stats.a))


def _operator_norm(matrix: np.ndarray) -> float:
    """Largest singular value, from the smaller of the two Gram matrices."""
    gram = matrix @ matrix.T if matrix.shape[0] <= matrix.shape[1] else matrix.T @ matrix
    return float(np.sqrt(max(np.linalg.eigvalsh(gram)[-1], 0.0)))


def soft_threshold(
    matrix: np.ndarray, threshold: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps 3 and 4 of Algorithm 1: sum_j max(s_j - threshold, 0) q_j e_j^T.

    Returns this matrix, its positive singular values (descending) and its right singular
    vectors (rows). Only the singular values above the threshold enter, so the decomposition
    is computed from the eigendecomposition of the smaller Gram matrix, which costs a fraction
    of a full singular value decomposition when T is much smaller than p.
    """
    wide = matrix.shape[0] <= matrix.shape[1]
    squares, vectors = np.linalg.eigh(matrix @ matrix.T if wide else matrix.T @ matrix)
    values = np.sqrt(np.maximum(squares[::-1], 0.0))
    rank = int(np.sum(values > threshold))
    values, vectors = values[:rank], vectors[:, ::-1][:, :rank]
    shrunk = values - threshold
    if wide:
        right = (vectors.T @ matrix) / values[:, None]
        return (vectors * shrunk) @ right, shrunk, right
    return (matrix @ (vectors * (shrunk / values))) @ vectors.T, shrunk, vectors.T


def objective_and_gap(
    stats: PeriodStatistics, lam: float, matrix: np.ndarray, b_matrix: np.ndarray, nuclear: float
) -> tuple[float, float]:
    """Phi(G) of Eq. (25) and the duality gap of Proposition 4.3.

    b_matrix has the rows (B_t g_t)^T, nuclear is the trace norm of G.
    """
    periods = len(stats.a)
    linear = np.sum(stats.a * matrix) / periods
    quadratic = np.sum(matrix * b_matrix) / periods
    mean_square = stats.c.mean()
    fit = mean_square - 2.0 * linear + quadratic
    objective = fit + 2.0 * lam / np.sqrt(periods) * nuclear
    eta = max(1.0, _operator_norm(stats.a - b_matrix) / (lam * np.sqrt(periods)))
    lower = 2.0 / eta * (mean_square - linear) - fit / eta**2
    return float(objective), float(objective - lower)


def solve(
    stats: PeriodStatistics,
    lam: float,
    start: np.ndarray | None = None,
    tolerance: float = config.GAP_TOLERANCE,
    continue_after_increase: bool = True,
) -> Solution:
    """Algorithm 1 with the acceleration of Beck and Teboulle and restart by the objective.

    If the objective increases from one iteration to the next, the momentum is reset and the
    next iteration starts at the current matrix (function scheme of O'Donoghue and Candes).
    With ``continue_after_increase`` this is the matrix with the increased objective, otherwise
    the one before; the paper does not specify which.
    """
    if lam <= 0 or not 0 < tolerance < 1:
        raise ValueError("lambda must be positive and the tolerance in (0, 1)")
    periods, dimension = stats.a.shape
    zero = np.zeros((periods, dimension))
    # Largest eigenvalue of B_t = B1_t (x) phi_t phi_t^T.
    b_bar = float(
        np.max(np.linalg.eigvalsh(stats.b_asset)[:, -1] * np.sum(stats.common**2, axis=1))
    )
    if b_bar <= 0.0 or not np.any(stats.c):
        return Solution(zero, np.empty(0), np.empty((0, dimension)), 0.0, 0.0, 0)

    current = zero if start is None else np.array(start, dtype=float)
    if current.shape != zero.shape:
        raise ValueError("the start does not have the shape (T, p)")
    b_current = apply_b(stats, current)
    nuclear = 0.0 if start is None else float(np.linalg.norm(current, "nuc"))
    objective, _ = objective_and_gap(stats, lam, current, b_current, nuclear)
    point, b_point, momentum = current, b_current, 1.0
    threshold = lam * np.sqrt(periods) / b_bar  # 2 lambda alpha / T^{1/2}, alpha = T/(2 b_bar)

    for iteration in range(1, config.MAX_SOLVER_ITERATIONS + 1):
        # alpha grad = (B g - a) / b_bar
        updated, shrunk, right = soft_threshold(point - (b_point - stats.a) / b_bar, threshold)
        b_updated = apply_b(stats, updated)
        new_objective, gap = objective_and_gap(stats, lam, updated, b_updated, shrunk.sum())
        if gap <= tolerance * new_objective:
            return Solution(updated, shrunk, right, new_objective, gap, iteration)
        if new_objective > objective and not continue_after_increase:
            momentum, point, b_point = 1.0, current, b_current
            continue
        if new_objective > objective:
            momentum, point, b_point = 1.0, updated, b_updated
        else:
            next_momentum = (1.0 + np.sqrt(1.0 + 4.0 * momentum**2)) / 2.0
            weight = (momentum - 1.0) / next_momentum
            point = updated + weight * (updated - current)
            b_point = b_updated + weight * (b_updated - b_current)
            momentum = next_momentum
        current, b_current, objective = updated, b_updated, new_objective
    raise RuntimeError(f"no convergence after {config.MAX_SOLVER_ITERATIONS} iterations")
