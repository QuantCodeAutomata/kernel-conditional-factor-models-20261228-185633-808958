"""Error measure, standard errors and comparison with the values of the paper."""

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from src import config


def return_error(fitted: np.ndarray, noise_free: np.ndarray) -> float:
    """err_T of Eq. (31): root of the mean over periods and assets of the squared error."""
    if fitted.shape != noise_free.shape or fitted.size == 0:
        raise ValueError("fitted and noise-free returns must be non-empty and match in shape")
    return float(np.sqrt(np.mean((fitted - noise_free) ** 2)))


def median_standard_error(values: np.ndarray) -> float:
    """Bootstrap standard error of the median over the panels (Appendix C)."""
    if len(values) < 2:
        raise ValueError("the bootstrap needs at least two panels")
    result = stats.bootstrap(
        (np.asarray(values),),
        np.median,
        n_resamples=config.BOOTSTRAP_SAMPLES,
        method="percentile",
        random_state=np.random.default_rng(config.BASE_SEED),
    )
    return float(result.standard_error)


def verdict(value: float, paper: float) -> str:
    """Verdict on one number from its relative difference to the paper's value."""
    difference = abs(value - paper) / abs(paper)
    if difference <= config.REPRODUCED_TOLERANCE + 1e-12:
        return "reproduced"
    if value * paper < 0 or difference > config.MATERIAL_TOLERANCE:
        return "not reproduced"
    return "partially reproduced"


class Claim(NamedTuple):
    """A result stated in the text of the paper, the value found here and the verdict."""

    claim: str
    value: float
    paper: str
    verdict: str


def count_claim(claim: str, count: int, paper: int) -> Claim:
    """An exact count is reproduced only if it is equal."""
    result = "reproduced" if count == paper else "not reproduced"
    return Claim(claim, count, str(paper), result)


def range_claims(claim: str, values: pd.Series, low: float, high: float) -> list[Claim]:
    """Compare the smallest and the largest value over the cases with the paper's range."""
    claims = []
    for label, value, end in (("min", values.min(), low), ("max", values.max(), high)):
        result = "reproduced" if low <= value <= high else verdict(value, end)
        claims.append(Claim(f"{claim} ({label})", float(value), f"{low:.4g} to {high:.4g}", result))
    return claims


def limit_claim(claim: str, value: float, limit: float) -> Claim:
    """An upper limit stated in the paper holds or does not hold."""
    result = "reproduced" if value <= limit else "not reproduced"
    return Claim(claim, float(value), f"at most {limit:.4g}", result)


def is_below(
    first: pd.Series, second: pd.Series, first_se: pd.Series, second_se: pd.Series
) -> pd.Series:
    """Whether a median error is below another one.

    They must differ by more than the standard error of each of them (Section 7.1).
    """
    return second - first > np.maximum(first_se, second_se)


def compare(values: pd.DataFrame, paper: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Join long tables on ``keys``; adds the relative difference and the verdict."""
    table = values.merge(paper, on=keys, how="inner", validate="one_to_one")
    if table.empty:
        raise ValueError("no value to compare with the paper")
    table["relative_difference"] = table["value"] / table["paper"] - 1.0
    table["verdict"] = [verdict(v, p) for v, p in zip(table["value"], table["paper"])]
    return table
