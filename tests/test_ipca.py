"""IPCA and the regression benchmark."""

import numpy as np
import pytest

from data.generate_synthetic import simulate_panel
from src import ipca


@pytest.fixture(scope="module")
def panel_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Characteristics, regressors and returns of a small panel of model 1."""
    panel = simulate_panel(1, 0.5, 30, 50, np.random.default_rng(7))
    return panel.characteristics, ipca.add_constant(panel.characteristics), panel.returns


def test_largest_k_is_period_regression(
    panel_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    _, regressors, returns = panel_arrays
    fitted = ipca.ipca_fitted_returns(
        regressors, ipca.ipca_from_eigenvectors(regressors, returns, 3)
    )
    for t in (0, 17):
        beta = np.linalg.lstsq(regressors[t], returns[t], rcond=None)[0]
        np.testing.assert_allclose(fitted[t], regressors[t] @ beta, atol=1e-8)


def test_objective_decreases_in_k_and_six_starts_do_not_increase_it(
    panel_arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> None:
    _, regressors, returns = panel_arrays
    fits = [ipca.ipca_from_eigenvectors(regressors, returns, k) for k in (1, 2, 3)]
    assert fits[0].objective > fits[1].objective > fits[2].objective
    best = ipca.ipca_best_of_starts(regressors, returns, fits[0], np.random.default_rng(0))
    assert best.objective <= fits[0].objective


def test_noise_free_linear_model_is_recovered() -> None:
    rng = np.random.default_rng(8)
    regressors = ipca.add_constant(rng.uniform(-1, 1, (60, 20, 2)))
    gamma, factors = rng.standard_normal((3, 2)), rng.standard_normal((60, 2))
    returns = np.einsum("tml,lk,tk->tm", regressors, gamma, factors)
    fit = ipca.ipca_from_eigenvectors(regressors, returns, 2)
    np.testing.assert_allclose(ipca.ipca_fitted_returns(regressors, fit), returns, atol=1e-6)
    assert fit.objective < 1e-12


def test_initial_gamma_spans_leading_eigenvectors() -> None:
    moments = np.diag([1.0, 3.0, 2.0])
    np.testing.assert_allclose(np.abs(ipca.initial_gamma(moments, 2)), [[0, 0], [1, 0], [0, 1]])


def test_benchmark_is_exact_without_noise() -> None:
    panel = simulate_panel(1, 0.0, 25, 10, np.random.default_rng(9))
    fitted = ipca.benchmark_fitted_returns(panel.characteristics, panel.returns)
    np.testing.assert_allclose(fitted, panel.noise_free, atol=1e-10)
