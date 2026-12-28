"""IPCA by alternating least squares (Eq. 35, Appendix C) and the regression benchmark."""

from typing import NamedTuple

import numpy as np

from src import config


class IpcaFit(NamedTuple):
    """Gamma (L, K), factors F_t (T, K), value of (35) and the number of alternations."""

    gamma: np.ndarray
    factors: np.ndarray
    objective: float
    alternations: int


def add_constant(characteristics: np.ndarray) -> np.ndarray:
    """Regressors (1, y_i^T) of IPCA, shape (T, M, 1 + dim)."""
    return np.concatenate([np.ones((*characteristics.shape[:2], 1)), characteristics], axis=2)


def _least_squares_moments(
    regressors: np.ndarray, returns: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """S_t = M^{-1} Z_t^T Z_t and u_t = M^{-1} Z_t^T r_t for the regressors Z_t."""
    transposed = regressors.transpose(0, 2, 1)
    assets = returns.shape[1]
    return transposed @ regressors / assets, (transposed @ returns[..., None])[..., 0] / assets


def initial_gamma(moments: np.ndarray, num_factors: int) -> np.ndarray:
    """The K leading eigenvectors of sum_t u_t u_t^T; ``moments`` has the rows u_t."""
    _, vectors = np.linalg.eigh(moments.T @ moments)
    return vectors[:, ::-1][:, :num_factors]


def random_gamma(size: int, num_factors: int, rng: np.random.Generator) -> np.ndarray:
    """Random matrix with orthonormal columns."""
    return np.linalg.qr(rng.standard_normal((size, num_factors)))[0]


def _update_factors(second: np.ndarray, moments: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    """F_t = least squares fit of r_t on Z_t Gamma."""
    gram = gamma.T @ second @ gamma
    return np.linalg.solve(gram, (moments @ gamma)[..., None])[..., 0]


def _update_gamma(second: np.ndarray, moments: np.ndarray, factors: np.ndarray) -> np.ndarray:
    """Gamma = pooled least squares fit of all returns for given factors."""
    size, num_factors = moments.shape[1], factors.shape[1]
    # Normal equations of vec(Gamma) with the regressor Z_{t,il} F_{t,k} for the entry (l, k).
    left = np.einsum("tab,tk,tj->akbj", second, factors, factors, optimize=True)
    right = moments.T @ factors
    solution = np.linalg.solve(left.reshape(size * num_factors, -1), right.reshape(-1))
    return solution.reshape(size, num_factors)


def fit_ipca(regressors: np.ndarray, returns: np.ndarray, start: np.ndarray) -> IpcaFit:
    """Alternating least squares for (35) from the matrix ``start`` (custom, Appendix C).

    After each alternation Gamma is orthonormalized and the factors are transformed so that
    the products Gamma F_t, on which the fit and the stopping rule depend, do not change.
    """
    second, moments = _least_squares_moments(regressors, returns)
    gamma, previous = start, None
    for alternation in range(1, config.IPCA_MAX_ALTERNATIONS + 1):
        factors = _update_factors(second, moments, gamma)
        gamma, triangular = np.linalg.qr(_update_gamma(second, moments, factors))
        factors = factors @ triangular.T
        coefficients = factors @ gamma.T
        if previous is not None:
            change = np.linalg.norm(coefficients - previous)
            if change < config.IPCA_TOLERANCE * np.linalg.norm(coefficients):
                break
        previous = coefficients
    fit = (regressors @ coefficients[..., None])[..., 0]
    return IpcaFit(gamma, factors, float(np.mean((returns - fit) ** 2)), alternation)


def ipca_from_eigenvectors(
    regressors: np.ndarray, returns: np.ndarray, num_factors: int
) -> IpcaFit:
    """IPCA from the start at the leading eigenvectors (main results)."""
    _, moments = _least_squares_moments(regressors, returns)
    return fit_ipca(regressors, returns, initial_gamma(moments, num_factors))


def ipca_best_of_starts(
    regressors: np.ndarray, returns: np.ndarray, first: IpcaFit, rng: np.random.Generator
) -> IpcaFit:
    """Smallest value of (35) among ``first`` and the fits from the random starts."""
    size, num_factors = first.gamma.shape
    fits = [first]
    for _ in range(config.IPCA_RANDOM_STARTS):
        fits.append(fit_ipca(regressors, returns, random_gamma(size, num_factors, rng)))
    return min(fits, key=lambda fit: fit.objective)


def ipca_fitted_returns(regressors: np.ndarray, fit: IpcaFit) -> np.ndarray:
    """(1, y^T) Gamma F_t for every asset and period, shape (T, M)."""
    return (regressors @ (fit.factors @ fit.gamma.T)[..., None])[..., 0]


def benchmark_fitted_returns(characteristics: np.ndarray, returns: np.ndarray) -> np.ndarray:
    """Least squares fit per period on the loadings 1, y(1), y(2), y(1) y(2) of model 1."""
    product = characteristics[..., :1] * characteristics[..., 1:2]
    loadings = np.concatenate([add_constant(characteristics), product], axis=2)
    second, moments = _least_squares_moments(loadings, returns)
    return (loadings @ np.linalg.solve(second, moments[..., None]))[..., 0]
