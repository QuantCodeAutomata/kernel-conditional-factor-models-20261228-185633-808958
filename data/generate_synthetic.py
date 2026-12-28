"""Simulated panels of the three models of Section 7.1."""

from typing import NamedTuple

import numpy as np
from scipy.special import erf

from src import config

SEPARATE_PANEL = 1000  # stream of the cross-validation panel of the (first) kernel of a model
SEPARATE_PANEL_ASSET_KERNEL = 1001  # stream of that of the kernel k(1) in model 3
EXTENDED_PANEL = 2000  # stream of the longer panel of Appendix E; further draws follow it
DELTA_PANEL = 3000  # first stream of the sets of periods that repeat delta_G
STANDARD_ERROR_PANEL = 4000  # first stream of the sets of panels that repeat the standard errors
IPCA_STARTS_PANEL = 5000  # first stream of the sets of panels for IPCA with six starts


class Panel(NamedTuple):
    """A balanced panel of T periods with M assets.

    characteristics: asset-specific characteristics y, shape (T, M, dim).
    common: common component chi of each period, shape (T,), or None (models 1 and 2).
    returns: r = h0(x) + epsilon, shape (T, M).
    noise_free: h0(x), shape (T, M).
    draws: realized random variables of h0 per period, shape (T, n): (F1, .., F4) in
        model 1, (xi1, xi2, zeta) in model 2, (F1, F2) in model 3.
    """

    characteristics: np.ndarray
    common: np.ndarray | None
    returns: np.ndarray
    noise_free: np.ndarray
    draws: np.ndarray


def _bump(distance: np.ndarray) -> np.ndarray:
    """exp(-4 distance^2) of Eqs. (38) and (39)."""
    return np.exp(-config.BUMP_RATE * distance**2)


def return_function(
    model: int, draws: np.ndarray, y: np.ndarray, chi: np.ndarray | None = None
) -> np.ndarray:
    """Evaluate h0 of Eqs. (36), (38), (39).

    draws: shape (T, n) as in ``Panel``. y: shape (T, M, dim) or (1, M, dim).
    chi: broadcastable to (T, M), for example (T, 1) or (1, M); only for model 3.
    Returns an array of shape (T, M).
    """
    f = [draws[:, j, None] for j in range(draws.shape[1])]
    if model == 1:
        first, second = y[..., 0], y[..., 1]
        return f[0] + first * f[1] + second * f[2] + first * second * f[3]
    if model == 2:
        return f[0] + _bump(y[..., 0] - f[2]) * f[1]
    if model == 3:
        if chi is None:
            raise ValueError("model 3 needs the common component")
        return f[0] + _bump(y[..., 0] - config.MODEL3_COMMON_SCALE * chi) * f[1]
    raise ValueError(f"unknown model {model}")


def _draw_period_variables(model: int, periods: int, rng: np.random.Generator) -> np.ndarray:
    """Draw the random variables of h0 for every period."""
    if model == 1:
        return rng.normal(config.MODEL1_FACTOR_MEANS, config.MODEL1_FACTOR_STDS, (periods, 4))
    if model == 2:
        xi = rng.normal(config.MODEL2_XI_MEANS, config.MODEL2_XI_STDS, (periods, 2))
        return np.column_stack([xi, rng.uniform(-1.0, 1.0, periods)])
    if model == 3:
        return rng.normal(config.MODEL3_FACTOR_MEANS, config.MODEL3_FACTOR_STDS, (periods, 2))
    raise ValueError(f"unknown model {model}")


def _draw_characteristics(
    model: int, periods: int, assets: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray | None]:
    """Draw y, and compute the common component chi in model 3."""
    if model in (1, 2):
        return rng.uniform(-1.0, 1.0, (periods, assets, 2 if model == 1 else 1)), None
    limit = config.MODEL3_MAX_CORRELATION
    iota = rng.uniform(-limit, limit, (periods, 1))
    u1, u2 = rng.standard_normal((2, periods, assets))
    first = erf(u1 / np.sqrt(2.0))
    second = erf((iota * u1 + np.sqrt(1.0 - iota**2) * u2) / np.sqrt(2.0))
    return np.stack([first, second], axis=-1), (first * second).mean(axis=1)


def simulate_panel(
    model: int, noise_std: float, assets: int, periods: int, rng: np.random.Generator
) -> Panel:
    """Simulate one panel of ``periods`` independent periods with ``assets`` assets."""
    if model not in (1, 2, 3):
        raise ValueError(f"unknown model {model}")
    if periods < 1 or assets < 1 or noise_std < 0:
        raise ValueError("periods and assets must be positive, noise_std non-negative")
    y, chi = _draw_characteristics(model, periods, assets, rng)
    draws = _draw_period_variables(model, periods, rng)
    noise_free = return_function(model, draws, y, None if chi is None else chi[:, None])
    returns = noise_free + rng.normal(0.0, noise_std, noise_free.shape)
    return Panel(y, chi, returns, noise_free, draws)


def case_panel(
    model: int, noise_std: float, assets: int, stream: int, periods: int = config.NUM_PERIODS
) -> Panel:
    """The panel with the number ``stream`` (0..19, or a named stream above) of a case."""
    key = [config.BASE_SEED, model, int(round(1000 * noise_std)), assets, stream]
    rng = np.random.default_rng(np.random.SeedSequence(key))
    return simulate_panel(model, noise_std, assets, periods, rng)
