"""Reduced runs of the five experiments."""

from pathlib import Path

import pandas as pd
import pytest

from data.generate_synthetic import SEPARATE_PANEL
from exp import exp2, exp3, exp4, exp5, sensitivity
from src import config
from src.reporting import ArmResult, arm_claims, comparison_table, run_arm, save_arm
from src.simulation import load_choices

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


@pytest.mark.parametrize("model", [1, 2])
def test_sensitivity_threshold_is_that_of_the_main_simulation(model: int) -> None:
    saved = load_choices(model).query("s == 0.5 and M == 25")["lambda_max"].item()
    row = sensitivity._threshold_task(model, 0.5, 25, SEPARATE_PANEL)
    assert row["threshold"] == pytest.approx(saved)


def test_sensitivity_of_the_approximation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DELTA_SETS", 2)
    monkeypatch.setattr(config, "NUM_PANELS", 1)
    row = sensitivity.delta_table(workers=1).iloc[0]
    assert row["periods"] == 2 * config.NUM_PERIODS and row["sets"] == 2
    assert 0 < row["min"] <= row["median"] <= row["max"] < 0.1


def test_sensitivity_of_the_warm_start_covers_the_variants() -> None:
    lam = load_choices(2).query("s == 2.0 and M == 25")["lambda"].item()
    rows = [
        row
        for variant in sensitivity.WARM_START_VARIANTS
        for row in sensitivity._warm_start_task(2, 2.0, 25, lam, 1, variant)
    ]
    assert [row["variant"] for row in rows[::2]] == list(sensitivity.WARM_START_VARIANTS)
    assert all(row["draw"] == 1 and row["objective_difference"] < 2e-6 for row in rows)


def test_sensitivity_of_the_standard_errors() -> None:
    ratios = sensitivity._standard_error_task(2, 0.5, 25, 0)
    assert set(ratios) == {1, 2}
    assert all(0 < ratio < 0.1 for ratio in ratios.values())


def test_sensitivity_of_the_ipca_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sensitivity.config, "IPCA_STARTS_SETS", 1)
    row = sensitivity.ipca_starts_table(1).iloc[0]
    assert row["panels"] == 20 and row["sets"] == 1
    assert 0 <= row["panels_changed"] <= 20 and row["sets_with_changed_entry"] in (0, 1)


def test_lambdas_of_table_4_lie_near_the_chosen_ones() -> None:
    of_table_4 = sensitivity.paper_lambdas()
    for row in load_choices(1).to_dict("records"):
        assert of_table_4[1, row["s"], row["M"]] == pytest.approx(row["lambda"], rel=0.15)
