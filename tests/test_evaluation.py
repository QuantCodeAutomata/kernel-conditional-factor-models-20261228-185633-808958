"""Error measure, verdicts, noise level and the values of the paper."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import simulate_panel
from src import evaluation, noise_level, paper_values
from src.estimator import evaluate_basis
from src.kernels import model_basis


def test_return_error_definition_and_validation() -> None:
    fitted, truth = np.array([[1.0, 2.0], [0.0, 0.0]]), np.zeros((2, 2))
    assert evaluation.return_error(fitted, truth) == pytest.approx(np.sqrt(5 / 4))
    assert evaluation.return_error(truth, truth) == 0
    with pytest.raises(ValueError):
        evaluation.return_error(np.empty((0, 2)), np.empty((0, 2)))


def test_median_standard_error() -> None:
    values = np.random.default_rng(0).normal(1.0, 0.1, 400)
    # asymptotic standard error of the median of a normal sample
    expected = 0.1 * np.sqrt(np.pi / 2 / 400)
    assert evaluation.median_standard_error(values) == pytest.approx(expected, rel=0.35)
    with pytest.raises(ValueError):
        evaluation.median_standard_error(np.array([1.0]))


@pytest.mark.parametrize(
    ("value", "result"),
    [
        (1.1, "reproduced"),
        (1.2, "partially reproduced"),
        (1.6, "not reproduced"),
        (-0.9, "not reproduced"),
    ],
)
def test_verdicts(value: float, result: str) -> None:
    assert evaluation.verdict(value, 1.0) == result


def test_claims_and_order_of_medians() -> None:
    assert evaluation.count_claim("n", 5, 6).verdict == "not reproduced"
    low, high = evaluation.range_claims("r", pd.Series([0.3, 0.6]), 0.24, 0.48)
    assert (low.verdict, high.verdict) == ("reproduced", "partially reproduced")
    limits = [evaluation.limit_claim("d", value, 0.017).verdict for value in (0.017, 0.018)]
    assert limits == ["reproduced", "not reproduced"]
    below = evaluation.is_below(
        pd.Series([1.0, 1.0]), pd.Series([1.1, 1.01]), pd.Series([0.02] * 2), pd.Series([0.01] * 2)
    )
    assert below.tolist() == [True, False]


def test_compare_requires_matching_rows() -> None:
    values = pd.DataFrame({"k": [1], "value": [1.05]})
    table = evaluation.compare(values, pd.DataFrame({"k": [1], "paper": [1.0]}), ["k"])
    assert table["verdict"].tolist() == ["reproduced"]
    with pytest.raises(ValueError):
        evaluation.compare(values, pd.DataFrame({"k": [2], "paper": [1.0]}), ["k"])


@pytest.mark.parametrize(("model", "norm"), [(1, 8.68), (2, 3.85), (3, 11.05)])
def test_projection_trace_norm_equals_the_paper(model: int, norm: float) -> None:
    value = noise_level.projection_trace_norm(model_basis(model, model == 3), model)
    assert value == pytest.approx(norm, abs=0.006)


@pytest.mark.parametrize("model", [1, 2, 3])
def test_projection_approximates_the_return_function(model: int) -> None:
    basis = model_basis(model, model == 3)
    panel = simulate_panel(model, 1.0, 50, 20, np.random.default_rng(1))
    moments = noise_level.panel_noise_moments(basis, model, panel)
    lam, delta = noise_level.noise_level(moments, 1.0, 50)
    assert delta < 0.02
    double, _ = noise_level.noise_level(moments, 2.0, 50)
    assert double == pytest.approx(2 * lam, rel=0.01)  # the noise dominates lambda_*


def test_noise_level_is_operator_norm_of_the_noise() -> None:
    """lambda_*^2 is the largest eigenvalue of E[a_G a_G^T] for a_G = psi^T eps_G / M."""
    basis = model_basis(2, False)
    panel = simulate_panel(2, 0.5, 25, 20000, np.random.default_rng(2))
    psi = evaluate_basis(basis, panel).psi
    a = np.einsum("tmp,tm->tp", psi, panel.returns - panel.noise_free) / 25
    direct = np.sqrt(np.linalg.eigvalsh(a.T @ a / len(a))[-1])
    lam, _ = noise_level.noise_level(noise_level.panel_noise_moments(basis, 2, panel), 0.5, 25)
    assert lam == pytest.approx(direct, rel=0.03)


def test_bounds_of_table_4_follow_from_equation_34() -> None:
    for model, norm in enumerate(paper_values.PROJECTION_TRACE_NORMS, start=1):
        for lam, _, bound, _, _ in paper_values.TABLE4[model]:
            assert bound == pytest.approx(noise_level.error_bound(lam, norm, 0.0), abs=0.018)
