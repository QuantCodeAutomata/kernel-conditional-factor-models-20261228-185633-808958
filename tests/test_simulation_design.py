"""Simulated models of Section 7.1 and the kernels."""

import pickle

import numpy as np
import pytest

from data.generate_synthetic import SEPARATE_PANEL, case_panel, return_function, simulate_panel
from src import config
from src.kernels import matern, model_basis, nystroem_basis, product_kernel
from src.simulation import cached_basis


def test_matern_equals_formula_of_the_paper() -> None:
    u, v = np.linspace(-1, 1, 7), np.linspace(-0.9, 1, 5)
    scaled = 4 * np.sqrt(3) * np.abs(u[:, None] - v[None])
    np.testing.assert_allclose(matern(u, v), (1 + scaled) * np.exp(-scaled), atol=1e-14)


def test_nystroem_basis_reproduces_kernel_at_the_points() -> None:
    points = np.linspace(-1, 1, 20)[:, None]
    basis = nystroem_basis(points)
    values = basis.evaluate(points)
    np.testing.assert_allclose(values @ values.T, product_kernel(points, points), atol=1e-10)
    off_grid = np.random.default_rng(0).uniform(-1, 1, (50, 1))
    diagonal = np.sum(basis.evaluate(off_grid) ** 2, axis=1)
    assert np.all(diagonal <= 1 + 1e-10)  # projection of k(z, .) with k(z, z) = 1


@pytest.mark.parametrize(
    ("model", "common", "dimension"), [(1, False, 225), (2, False, 120), (3, True, 2025)]
)
def test_dimension_of_nystroem_subspace(model: int, common: bool, dimension: int) -> None:
    assert model_basis(model, common).dimension == dimension


def test_product_basis_equals_basis_of_full_gram_matrix() -> None:
    basis = model_basis(3, True)
    rng = np.random.default_rng(2)
    y, chi = rng.uniform(-1, 1, (6, 2)), rng.uniform(-0.3, 0.3, (6, 1))
    psi, phi = basis.asset.evaluate(y), basis.common.evaluate(chi)
    from_product = (psi @ psi.T) * (phi @ phi.T)
    grid = np.hstack(
        [np.repeat(basis.asset.points, 9, axis=0), np.tile(basis.common.points, (225, 1))]
    )
    cross = product_kernel(np.hstack([y, chi]), grid)
    direct = cross @ np.linalg.solve(product_kernel(grid, grid), cross.T)
    np.testing.assert_allclose(from_product, direct, atol=1e-8)


def test_model_basis_rejects_common_component_outside_model_3() -> None:
    with pytest.raises(ValueError, match="only model 3"):
        model_basis(1, True)


def test_return_functions_at_known_points() -> None:
    y = np.array([[[0.5, -0.4]]])
    assert return_function(1, np.array([[1.0, 2.0, 3.0, 4.0]]), y)[0, 0] == pytest.approx(0.0)
    bump = return_function(2, np.array([[1.0, 2.0, 0.0]]), y[..., :1])[0, 0]
    assert bump == pytest.approx(1 + 2 * np.exp(-1.0))
    value = return_function(3, np.array([[1.0, 2.0]]), y, np.array([[0.5 / 3]]))[0, 0]
    assert value == pytest.approx(3.0)


@pytest.mark.parametrize("model", [1, 2, 3])
def test_noise_has_the_stated_standard_deviation(model: int) -> None:
    panel = simulate_panel(model, 2.0, 100, 400, np.random.default_rng(3))
    noise = panel.returns - panel.noise_free
    assert noise.mean() == pytest.approx(0.0, abs=0.04)
    assert noise.std() == pytest.approx(2.0, rel=0.02)
    assert np.abs(panel.characteristics).max() <= 1


def test_factor_moments_of_model_1() -> None:
    draws = simulate_panel(1, 0.5, 1, 40000, np.random.default_rng(4)).draws
    np.testing.assert_allclose(draws.mean(axis=0), config.MODEL1_FACTOR_MEANS, atol=0.02)
    np.testing.assert_allclose(draws.std(axis=0), config.MODEL1_FACTOR_STDS, atol=0.02)


def test_common_component_of_model_3() -> None:
    panel = simulate_panel(3, 0.5, 400, 500, np.random.default_rng(5))
    products = panel.characteristics[..., 0] * panel.characteristics[..., 1]
    np.testing.assert_allclose(panel.common, products.mean(axis=1))
    # For large M chi is close to (2/pi) arcsin(iota/2)-type values inside (-1/3, 1/3).
    assert 0.2 < np.abs(panel.common).max() < 0.4
    # The characteristics are uniform on [-1, 1].
    np.testing.assert_allclose(panel.characteristics.var(axis=(0, 1)), 1 / 3, atol=0.01)


def test_panels_are_reproducible_and_distinct() -> None:
    first, again = case_panel(2, 0.5, 25, 0, 10), case_panel(2, 0.5, 25, 0, 10)
    np.testing.assert_array_equal(first.returns, again.returns)
    for stream in (1, SEPARATE_PANEL):
        assert not np.allclose(first.returns, case_panel(2, 0.5, 25, stream, 10).returns)


def test_invalid_simulation_arguments() -> None:
    with pytest.raises(ValueError):
        simulate_panel(4, 0.5, 5, 5, np.random.default_rng(0))
    with pytest.raises(ValueError):
        simulate_panel(1, 0.5, 0, 5, np.random.default_rng(0))


def test_basis_function_can_be_sent_to_worker_processes() -> None:
    assert pickle.loads(pickle.dumps(cached_basis)) is cached_basis
