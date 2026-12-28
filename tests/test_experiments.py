"""Reduced runs of the five experiments."""

from pathlib import Path

import pandas as pd
import pytest

from exp import exp2, exp3, exp4, exp5
from src.reporting import ArmResult, arm_claims, comparison_table, run_arm, save_arm

CASES = [(0.5, 25), (0.5, 100)]
PERIODS, PANELS = 40, 3


@pytest.fixture(scope="module")
def arms() -> dict[int, ArmResult]:
    """Reduced runs of Tables 1 to 3."""
    return {model: run_arm(model, CASES, PERIODS, PANELS, workers=2) for model in (1, 2, 3)}


@pytest.mark.parametrize("model", [1, 2, 3])
def test_kernel_estimator_beats_ipca(arms: dict[int, ArmResult], model: int) -> None:
    median = arms[model].summary.pivot(index="M", columns="estimator", values="error")
    kernels = [name for name in median if name.startswith("kernel")]
    ipca = [name for name in median if name.startswith("ipca")]
    assert (median[kernels].max(axis=1) < median[ipca].min(axis=1)).all()
    assert (median.loc[100, kernels] < median.loc[25, kernels]).all()


def test_benchmark_is_a_lower_reference_for_small_noise(arms: dict[int, ArmResult]) -> None:
    median = arms[1].summary.pivot(index="M", columns="estimator", values="error")
    assert (median["benchmark"] < median["kernel"]).all()


def test_common_component_lowers_the_error() -> None:
    # Learning loadings that depend on chi needs more periods than the other reduced runs have.
    result = run_arm(3, CASES, 100, PANELS, workers=2)
    errors = result.errors.pivot(index=["M", "panel"], columns="estimator", values="error")
    assert (errors["kernel_k1k2"] < errors["kernel_k1"]).all()
    assert len(exp3.common_component_claims(result)) == 3


def test_chosen_lambda_minimizes_the_validation_error(arms: dict[int, ArmResult]) -> None:
    for row in arms[2].choices.to_dict("records"):
        errors = {f: row[f"cv_{f}"] for f in (0.9, 0.3, 0.1, 0.03, 0.01)}
        assert row["fraction"] == min(errors, key=errors.get)
        assert row["lambda"] == pytest.approx(row["fraction"] * row["lambda_max"])


def test_arm_files(arms: dict[int, ArmResult], tmp_path: Path) -> None:
    result = arms[2]
    claims = arm_claims(2, result) + exp2.factor_claims(result)
    save_arm(2, result, claims, tmp_path)
    assert len(comparison_table(2, result)) == 2 * 5
    names = {path.name for path in tmp_path.iterdir()}
    assert {"exp2_summary.csv", "exp2_comparison.csv", "exp2_median_errors.png"} <= names


def test_noise_level_experiment(arms: dict[int, ArmResult], tmp_path: Path) -> None:
    for model, result in arms.items():
        save_arm(model, result, [], tmp_path)
    raw, errors = exp4.run(CASES, periods=PERIODS, num_panels=PANELS, workers=2)
    table = exp4.add_main_simulation(raw, tmp_path)
    assert len(table) == 6 and len(errors) == 6 * PANELS
    assert (table["periods"] == (PANELS + 1) * PERIODS).all()
    assert (table["error"] < table["bound"]).all()
    assert (table["delta"] < 0.017).all()
    assert len(exp4.comparison_table(table)) == 6 * 5
    assert isinstance(pd.DataFrame(exp4.claims(table)), pd.DataFrame)


@pytest.mark.parametrize("model", [1, 2])
def test_warm_start_experiment(arms: dict[int, ArmResult], model: int) -> None:
    lam = arms[model].choices.query("M == 100")["lambda"].item()
    rows = exp5.expanding_window(model, 0.5, 100, lam, PERIODS, (PERIODS + 1, PERIODS + 4))
    for row in rows:
        assert row["iterations_warm"] < row["iterations_zero"]
        assert row["objective_difference"] < 2e-6
        assert abs(row["relative_error_difference"]) < 0.25
