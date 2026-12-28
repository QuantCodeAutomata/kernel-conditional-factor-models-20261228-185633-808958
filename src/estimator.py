"""Kernel factor estimator on a panel: basis values, fitted returns, validation error."""

from typing import NamedTuple

import numpy as np

from data.generate_synthetic import Panel
from src import config
from src.kernels import ModelBasis
from src.matrix_problem import PeriodStatistics, period_statistics, solve


class PanelBasis(NamedTuple):
    """Basis functions at the characteristics: psi (T, M, p1) and phi(chi_t) (T, q)."""

    psi: np.ndarray
    common: np.ndarray


def evaluate_basis(basis: ModelBasis, panel: Panel) -> PanelBasis:
    """Evaluate the basis of G at all characteristics of the panel."""
    periods, assets, dim = panel.characteristics.shape
    psi = basis.asset.evaluate(panel.characteristics.reshape(-1, dim))
    if basis.common is None:
        common = np.ones((periods, 1))
    elif panel.common is None:
        raise ValueError("the kernel k(1)k(2) needs a panel with a common component")
    else:
        common = basis.common.evaluate(panel.common[:, None])
    return PanelBasis(psi.reshape(periods, assets, -1), common)


def fitted_returns(values: PanelBasis, matrix: np.ndarray) -> np.ndarray:
    """psi(x_t) g_t for every period, shape (T, M)."""
    periods, width = values.common.shape
    coefficients = matrix.reshape(periods, -1, width) @ values.common[:, :, None]
    return (values.psi @ coefficients)[:, :, 0]


def panel_statistics(values: PanelBasis, returns: np.ndarray) -> PeriodStatistics:
    """a_t, B_t, c_t of the full panel."""
    return period_statistics(values.psi, values.common, returns)


def fold_validation_error(
    values: PanelBasis, returns: np.ndarray, fold: int, lam: float
) -> float:
    """Contribution of one fold (numbered from 0) to CV(lambda) of Section 4.4.

    Asset i = 1, .., M belongs to fold l if i - l is a multiple of J. The common component
    in ``values`` is that of all assets of the period, also for the fit without the fold.
    """
    periods, assets = returns.shape
    if not 0 <= fold < config.NUM_FOLDS <= assets:
        raise ValueError("the fold number or the number of assets is not valid")
    held_out = np.arange(assets) % config.NUM_FOLDS == fold
    training = period_statistics(values.psi[:, ~held_out], values.common, returns[:, ~held_out])
    held_out_values = PanelBasis(values.psi[:, held_out], values.common)
    prediction = fitted_returns(held_out_values, solve(training, lam).matrix)
    return float(np.sum((returns[:, held_out] - prediction) ** 2) / (periods * assets))
