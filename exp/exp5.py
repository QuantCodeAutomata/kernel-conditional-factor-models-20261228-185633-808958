"""Warm start for an expanding window: iterations from G^0 and from 0 (Appendix E)."""

from functools import partial
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from data.generate_synthetic import EXTENDED_PANEL, case_panel
from src import config
from src.estimator import PanelBasis, evaluate_basis, fitted_returns, panel_statistics
from src.evaluation import Claim, range_claims, return_error
from src.matrix_problem import solve
from src.reporting import parse_workers, save
from src.simulation import RESULTS_DIR, cached_basis, load_choices, run_parallel
from src.warm_start import slice_periods, warm_start

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

MODELS = (1, 2)
# T': (iterations from 0, iterations from G^0, share of the second in the first), Appendix E
PAPER_RANGES = {
    201: ((17, 116), (11, 57), (0.23, 0.71)),
    220: ((23, 132), (13, 94), (0.50, 0.86)),
}
PAPER_ERROR_RANGE = (-0.04, 0.02)  # error of the rows (66) relative to the full matrix


def expanding_window(
    model: int,
    s: float,
    m: int,
    lam: float,
    periods: int = config.NUM_PERIODS,
    lengths: tuple[int, ...] = config.EXTENDED_LENGTHS,
    stream: int = EXTENDED_PANEL,
    continue_after_increase: bool = True,
) -> list[dict]:
    """Iterations from both starts and errors over the added periods, one row per T'."""
    solver = partial(solve, continue_after_increase=continue_after_increase)
    panel = case_panel(model, s, m, stream, max(lengths))
    values = evaluate_basis(cached_basis(model, False), panel)
    stats = panel_statistics(values, panel.returns)
    initial = solver(slice_periods(stats, 0, periods), lam)
    rows = []
    for length in lengths:
        extended = slice_periods(stats, 0, length)
        start = warm_start(initial, lam, slice_periods(stats, periods, length))
        cold, warm = solver(extended, lam), solver(extended, lam, start)
        added = slice(periods, length)
        added_values = PanelBasis(values.psi[added], values.common[added])
        errors = [
            return_error(fitted_returns(added_values, matrix[added]), panel.noise_free[added])
            for matrix in (start, cold.matrix)
        ]
        rows.append(
            {
                "model": model, "s": s, "M": m, "lambda": lam, "length": length,
                "iterations_zero": cold.iterations, "iterations_warm": warm.iterations,
                "share": warm.iterations / cold.iterations,
                "objective_difference": abs(warm.objective / cold.objective - 1.0),
                "error_predictor": errors[0], "error_full": errors[1],
                "relative_error_difference": errors[0] / errors[1] - 1.0,
            }
        )  # fmt: skip
    return rows


def claims(table: pd.DataFrame) -> list[Claim]:
    """Ranges over the twelve cases stated in Appendix E."""
    statements = []
    for length, ranges in PAPER_RANGES.items():
        rows = table[table["length"] == length]
        for column, (low, high) in zip(("iterations_zero", "iterations_warm", "share"), ranges):
            statements += range_claims(f"{column}, T'={length}", rows[column], low, high)
    longest = table[table["length"] == max(PAPER_RANGES)]
    statements += range_claims(
        "error of the rows (66) relative to the full matrix, minus 1",
        longest["relative_error_difference"],
        *PAPER_ERROR_RANGE,
    )
    return statements


def plot_iterations(table: pd.DataFrame, path: Path) -> None:
    """Iterations from 0 and from G^0 for every case and length."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for axis, (length, rows) in zip(axes, table.groupby("length")):
        position = np.arange(len(rows))
        axis.bar(position - 0.2, rows["iterations_zero"], 0.4, label="start 0")
        axis.bar(position + 0.2, rows["iterations_warm"], 0.4, label="start $G^0$")
        labels = [f"model {r.model}, s={r.s:g}, M={r.M}" for r in rows.itertuples()]
        axis.set_xticks(position, labels, fontsize=8, rotation=90)
        axis.set(title=f"T' = {length}", xlabel="case", ylabel="iterations")
        axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    """Run the twelve cases with the chosen lambdas of Tables 1 and 2 and save the results."""
    tasks = [
        (model, row.s, row.M, row.lambda_value)
        for model in MODELS
        for row in load_choices(model).rename(columns={"lambda": "lambda_value"}).itertuples()
    ]
    results = run_parallel(expanding_window, tasks, parse_workers())
    table = pd.DataFrame([row for rows in results for row in rows])
    statements = pd.DataFrame(claims(table))
    save(table, "exp5_iterations")
    save(statements, "exp5_claims")
    plot_iterations(table, RESULTS_DIR / "exp5_iterations.png")
    print(table.round(4).to_string(index=False))
    print(statements.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
