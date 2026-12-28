"""Shared simulation pipeline: cross-validated lambda, panel errors and their tables."""

from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config

from data.generate_synthetic import (
    SEPARATE_PANEL,
    SEPARATE_PANEL_ASSET_KERNEL,
    case_panel,
)
from src import config, ipca
from src.estimator import (
    evaluate_basis,
    fitted_returns,
    fold_validation_error,
    panel_statistics,
)
from src.evaluation import median_standard_error, return_error
from src.kernels import ModelBasis, model_basis
from src.matrix_problem import lambda_max, solve

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
CASE = ["s", "M"]
Case = tuple[float, int]


@lru_cache(maxsize=4)
def cached_basis(model: int, use_common: bool) -> ModelBasis:
    """Nyström basis of a model, computed once per process."""
    return model_basis(model, use_common)


def all_cases() -> list[Case]:
    """The six pairs (s, M) of Section 7.1."""
    return [(s, m) for s in config.NOISE_STDS for m in config.ASSET_COUNTS]


def model_kernels(model: int) -> dict[str, bool]:
    """Names of the kernel estimators of a model and whether the kernel includes k(2)."""
    return {"kernel_k1k2": True, "kernel_k1": False} if model == 3 else {"kernel": False}


def separate_stream(estimator: str) -> int:
    """Stream of the separate panel; every kernel has its own (Section 7.1)."""
    return SEPARATE_PANEL_ASSET_KERNEL if estimator == "kernel_k1" else SEPARATE_PANEL


def run_parallel(function: Callable, arguments: Iterable[tuple], workers: int) -> list:
    """Call ``function`` for all argument tuples in processes with one BLAS thread each."""
    with parallel_config(backend="loky", inner_max_num_threads=1):
        return Parallel(n_jobs=workers)(delayed(function)(*args) for args in arguments)


def _validation_task(
    model: int, estimator: str, s: float, m: int, periods: int, fold: int, fraction: float
) -> dict:
    """Threshold of the separate panel and the part of CV(lambda) of one fold."""
    panel = case_panel(model, s, m, separate_stream(estimator), periods)
    values = evaluate_basis(cached_basis(model, model_kernels(model)[estimator]), panel)
    threshold = lambda_max(panel_statistics(values, panel.returns))
    error = fold_validation_error(values, panel.returns, fold, fraction * threshold)
    return {
        "estimator": estimator, "s": s, "M": m, "lambda_max": threshold,
        "fraction": fraction, "cv": error,
    }  # fmt: skip


def choose_lambdas(
    model: int, cases: list[Case], periods: int = config.NUM_PERIODS, workers: int = 1
) -> pd.DataFrame:
    """Chosen lambda of every kernel and case by the cross-validation of Section 4.4.

    Returns the rows (estimator, s, M) with lambda_max, fraction, lambda and CV(lambda) for
    every fraction of the grid in the columns cv_<fraction>.
    """
    tasks = [
        (model, estimator, s, m, periods, fold, fraction)
        for fraction in sorted(config.LAMBDA_FRACTIONS)  # the slowest fits first
        for estimator in model_kernels(model)
        for s, m in cases
        for fold in range(config.NUM_FOLDS)
    ]
    parts = pd.DataFrame(run_parallel(_validation_task, tasks, workers))
    keys = ["estimator", *CASE]
    errors = parts.pivot_table(index=keys, columns="fraction", values="cv", aggfunc="sum")
    table = parts.groupby(keys)[["lambda_max"]].first()
    table["fraction"] = errors.idxmin(axis=1)
    table["lambda"] = table["fraction"] * table["lambda_max"]
    errors.columns = [f"cv_{fraction}" for fraction in errors.columns]
    return table.join(errors).reset_index()


def _panel_task(
    model: int, s: float, m: int, periods: int, number: int, lambdas: dict[str, float]
) -> list[dict]:
    """Errors err_T of all estimators on one panel."""
    panel = case_panel(model, s, m, number, periods)
    rows = []

    def add(estimator: str, fitted: np.ndarray, factors: float, iterations: int) -> None:
        error = return_error(fitted, panel.noise_free)
        rows.append(
            {
                "s": s, "M": m, "panel": number, "estimator": estimator, "error": error,
                "num_factors": factors, "iterations": iterations,
            }
        )  # fmt: skip

    for estimator, lam in lambdas.items():
        values = evaluate_basis(cached_basis(model, model_kernels(model)[estimator]), panel)
        solution = solve(panel_statistics(values, panel.returns), lam)
        fitted = fitted_returns(values, solution.matrix)
        add(estimator, fitted, solution.num_factors, solution.iterations)

    regressors = ipca.add_constant(panel.characteristics)
    largest = regressors.shape[2]
    rng = np.random.default_rng([config.BASE_SEED, model, int(1000 * s), m, number, 1])
    for k in range(1, largest + 1):
        fit = ipca.ipca_from_eigenvectors(regressors, panel.returns, k)
        fitted = ipca.ipca_fitted_returns(regressors, fit)
        add(f"ipca_K{k}", fitted, k, fit.alternations)
        if k < largest:
            best = ipca.ipca_best_of_starts(regressors, panel.returns, fit, rng)
            fitted = ipca.ipca_fitted_returns(regressors, best)
            add(f"ipca_K{k}_six_starts", fitted, k, best.alternations)
    if model == 1:
        fitted = ipca.benchmark_fitted_returns(panel.characteristics, panel.returns)
        add("benchmark", fitted, 4, 0)
    return rows


def panel_errors(
    model: int,
    choices: pd.DataFrame,
    periods: int = config.NUM_PERIODS,
    num_panels: int = config.NUM_PANELS,
    workers: int = 1,
) -> pd.DataFrame:
    """Errors of all estimators on all panels of the cases in ``choices``.

    ``choices`` has the layout of ``choose_lambdas``. Returns the rows (s, M, panel,
    estimator) with error, num_factors and iterations (alternations for IPCA).
    """
    tasks = [
        (model, s, m, periods, number, dict(zip(group["estimator"], group["lambda"])))
        for (s, m), group in choices.groupby(CASE)
        for number in range(num_panels)
    ]
    results = run_parallel(_panel_task, tasks, workers)
    return pd.DataFrame([row for rows in results for row in rows])


def summarize(errors: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median error, its standard error and average number of factors for each group."""
    grouped = errors.groupby(keys)
    return pd.DataFrame(
        {
            "error": grouped["error"].median(),
            "standard_error": grouped["error"].agg(
                lambda values: median_standard_error(values.to_numpy())
            ),
            "num_factors": grouped["num_factors"].mean(),
            "median_iterations": grouped["iterations"].median(),
        }
    ).reset_index()


def load_choices(model: int, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Chosen lambdas that the experiment of the model has saved."""
    path = results_dir / f"exp{model}_lambda_choice.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m exp.exp{model}` first")
    return pd.read_csv(path)
