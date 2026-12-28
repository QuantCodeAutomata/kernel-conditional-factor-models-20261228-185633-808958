"""Matrix problem, Algorithm 1, cross-validation and warm start."""

import numpy as np
import pytest

from data.generate_synthetic import Panel, simulate_panel
from src.estimator import (
    PanelBasis,
    evaluate_basis,
    fitted_returns,
    fold_validation_error,
    panel_statistics,
)
from src.kernels import model_basis
from src.matrix_problem import (
    PeriodStatistics,
    apply_b,
    lambda_max,
    period_statistics,
    soft_threshold,
    solve,
)
from src.warm_start import predictor_rows, slice_periods, warm_start


def _objective(values: PanelBasis, returns: np.ndarray, lam: float, matrix: np.ndarray) -> float:
    """Eq. (21) computed from the fitted returns."""
    fit = np.mean((returns - fitted_returns(values, matrix)) ** 2)
    return fit + 2 * lam / np.sqrt(len(matrix)) * np.linalg.norm(matrix, "nuc")


def test_statistics_equal_their_definitions(
    small_panel: Panel, small_values: PanelBasis, small_stats: PeriodStatistics
) -> None:
    psi, returns = small_values.psi[3], small_panel.returns[3]
    np.testing.assert_allclose(small_stats.a[3], psi.T @ returns / 60)
    np.testing.assert_allclose(small_stats.b_asset[3], psi.T @ psi / 60)
    assert small_stats.c[3] == pytest.approx(returns @ returns / 60)


def test_kronecker_product_of_b_is_applied_correctly() -> None:
    panel = simulate_panel(3, 0.5, 10, 3, np.random.default_rng(0))
    values = evaluate_basis(model_basis(3, True), panel)
    stats = panel_statistics(values, panel.returns)
    matrix = np.random.default_rng(1).standard_normal(stats.a.shape)
    applied = apply_b(stats, matrix)
    for t in range(3):
        full = np.kron(values.psi[t], values.common[t][None])
        np.testing.assert_allclose(stats.a[t], full.T @ panel.returns[t] / 10, atol=1e-12)
        np.testing.assert_allclose(applied[t], full.T @ (full @ matrix[t]) / 10, atol=1e-10)
        np.testing.assert_allclose(fitted_returns(values, matrix)[t], full @ matrix[t], atol=1e-10)


@pytest.mark.parametrize("shape", [(8, 20), (20, 8)])
def test_soft_threshold_equals_singular_value_decomposition(shape: tuple[int, int]) -> None:
    matrix = np.random.default_rng(2).standard_normal(shape)
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    threshold = (s[2] + s[3]) / 2.0  # exactly three singular values are above it
    result, values, right = soft_threshold(matrix, threshold)
    np.testing.assert_allclose(result, (u * np.maximum(s - threshold, 0)) @ vt, atol=1e-10)
    np.testing.assert_allclose(values, s[:3] - threshold, atol=1e-10)
    np.testing.assert_allclose(right @ right.T, np.eye(3), atol=1e-10)


def test_zero_is_optimal_exactly_above_the_threshold(small_stats: PeriodStatistics) -> None:
    threshold = lambda_max(small_stats)
    assert threshold == pytest.approx(np.linalg.norm(small_stats.a, 2) / np.sqrt(40))
    above, below = solve(small_stats, 1.001 * threshold), solve(small_stats, 0.99 * threshold)
    assert above.num_factors == 0 and not above.matrix.any()
    assert below.num_factors >= 1


def test_solution_satisfies_gap_and_beats_perturbations(
    small_panel: Panel, small_values: PanelBasis, small_stats: PeriodStatistics
) -> None:
    lam = 0.1 * lambda_max(small_stats)
    solution = solve(small_stats, lam)
    assert 0 <= solution.gap <= 1e-6 * solution.objective
    direct = _objective(small_values, small_panel.returns, lam, solution.matrix)
    assert solution.objective == pytest.approx(direct, rel=1e-10)
    rng = np.random.default_rng(3)
    for size in (1e-3, 1e-1):
        moved = solution.matrix + size * rng.standard_normal(solution.matrix.shape)
        moved_objective = _objective(small_values, small_panel.returns, lam, moved)
        assert moved_objective >= direct * (1 - 1e-6)
    assert np.linalg.matrix_rank(solution.matrix) == solution.num_factors


def test_known_solution_for_identity_design() -> None:
    """With B_t = I the minimizer is the soft-thresholded matrix A."""
    a = np.random.default_rng(4).standard_normal((12, 5))
    stats = PeriodStatistics(a, np.tile(np.eye(5), (12, 1, 1)), np.ones((12, 1)), (a**2).sum(1) + 1)
    solution = solve(stats, 0.3)
    expected, _, _ = soft_threshold(a, 0.3 * np.sqrt(12))
    np.testing.assert_allclose(solution.matrix, expected, atol=1e-10)
    assert solution.iterations == 1


def test_special_cases_and_invalid_arguments(small_stats: PeriodStatistics) -> None:
    zero = period_statistics(np.ones((3, 4, 2)), np.ones((3, 1)), np.zeros((3, 4)))
    assert solve(zero, 0.1).num_factors == 0
    with pytest.raises(ValueError):
        solve(small_stats, 0.0)
    with pytest.raises(ValueError):
        period_statistics(np.ones((3, 4, 2)), np.ones((3, 1)), np.zeros((3, 5)))


def test_validation_uses_only_the_other_folds(
    small_panel: Panel, small_values: PanelBasis
) -> None:
    lam, fold = 0.02, 2
    held_out = np.arange(60) % 5 == fold  # assets i with i - 3 a multiple of 5, i from 1
    training = PanelBasis(small_values.psi[:, ~held_out], small_values.common)
    matrix = solve(panel_statistics(training, small_panel.returns[:, ~held_out]), lam).matrix
    errors = (small_panel.returns - fitted_returns(small_values, matrix))[:, held_out]
    expected = np.sum(errors**2) / (40 * 60)
    value = fold_validation_error(small_values, small_panel.returns, fold, lam)
    assert value == pytest.approx(expected)


def test_warm_start_rows_reproduce_the_minimizer(small_stats: PeriodStatistics) -> None:
    """The rows of a minimizer satisfy the ridge regression (66)."""
    lam = 0.1 * lambda_max(small_stats)
    solution = solve(small_stats, lam, tolerance=1e-11)
    rows = predictor_rows(solution, lam, small_stats)
    np.testing.assert_allclose(rows, solution.matrix, atol=1e-3 * np.abs(solution.matrix).max())


def test_warm_start_needs_fewer_iterations_and_same_objective(
    small_stats: PeriodStatistics,
) -> None:
    lam = 0.05 * lambda_max(small_stats)
    initial = solve(slice_periods(small_stats, 0, 38), lam)
    start = warm_start(initial, lam, slice_periods(small_stats, 38, 40))
    assert start.shape == small_stats.a.shape
    cold, warm = solve(small_stats, lam), solve(small_stats, lam, start)
    assert warm.iterations < cold.iterations
    assert warm.objective == pytest.approx(cold.objective, rel=2e-6)


def test_warm_start_from_zero_matrix(small_stats: PeriodStatistics) -> None:
    lam = 2 * lambda_max(small_stats)
    initial = solve(slice_periods(small_stats, 0, 38), lam)
    assert not warm_start(initial, lam, slice_periods(small_stats, 38, 40)).any()


def test_both_restart_forms_reach_the_same_minimum(small_stats: PeriodStatistics) -> None:
    lam = 0.03 * lambda_max(small_stats)
    results = [solve(small_stats, lam, continue_after_increase=form) for form in (True, False)]
    assert results[0].objective == pytest.approx(results[1].objective, rel=2e-6)
    assert results[0].num_factors == results[1].num_factors
