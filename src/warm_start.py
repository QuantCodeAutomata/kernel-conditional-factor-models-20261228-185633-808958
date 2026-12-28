"""Warm start of Algorithm 1 for an expanding window (Appendix E)."""

import numpy as np

from src.matrix_problem import PeriodStatistics, Solution


def slice_periods(stats: PeriodStatistics, begin: int, end: int) -> PeriodStatistics:
    """Statistics of the periods begin, .., end - 1; those of a period never change."""
    return PeriodStatistics(*(part[begin:end] for part in stats))


def predictor_rows(solution: Solution, lam: float, added: PeriodStatistics) -> np.ndarray:
    """Rows g_t = Gamma (Gamma^T B_t Gamma + lambda I_d)^{-1} Gamma^T a_t of Eq. (66)."""
    rank = solution.num_factors
    if rank == 0:
        return np.zeros_like(added.a)
    if added.common.shape[1] != 1:
        raise ValueError("the warm start is implemented for models without a common component")
    periods = len(solution.matrix)
    # columns (s_j / T^{1/2})^{1/2} e_j
    gamma = solution.right_vectors.T * np.sqrt(solution.singular_values / np.sqrt(periods))
    second = added.b_asset * added.common[:, :, None] ** 2
    gram = gamma.T @ second @ gamma + lam * np.eye(rank)
    factors = np.linalg.solve(gram, (added.a @ gamma)[..., None])[..., 0]
    return factors @ gamma.T


def warm_start(solution: Solution, lam: float, added: PeriodStatistics) -> np.ndarray:
    """G^0: the rows of G for t <= T and the rows (66) for the added periods."""
    return np.vstack([solution.matrix, predictor_rows(solution, lam, added)])
