"""Run of one simulation arm (Tables 1 to 3), result files and figures."""

import argparse
from pathlib import Path
from typing import NamedTuple

import matplotlib
import pandas as pd

from src import config, paper_values
from src.evaluation import Claim, compare, count_claim, is_below, limit_claim, range_claims
from src.simulation import (
    CASE,
    RESULTS_DIR,
    all_cases,
    choose_lambdas,
    model_kernels,
    panel_errors,
    summarize,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

SIX_STARTS = "_six_starts"
LABELS = {
    "kernel": "kernel factor estimator",
    "kernel_k1k2": "kernel factor estimator, $k^{(1)}k^{(2)}$",
    "kernel_k1": "kernel factor estimator, $k^{(1)}$",
    "ipca_K1": "IPCA, K=1",
    "ipca_K2": "IPCA, K=2",
    "ipca_K3": "IPCA, K=3",
    "benchmark": "regression on the true loadings",
}


class ArmResult(NamedTuple):
    """Chosen lambdas, errors per panel, medians per (s, M, estimator)."""

    choices: pd.DataFrame
    errors: pd.DataFrame
    summary: pd.DataFrame


def parse_workers() -> int:
    """Number of parallel processes from the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    return parser.parse_args().workers


def save(table: pd.DataFrame, name: str, results_dir: Path = RESULTS_DIR) -> None:
    """Write an aggregate table to the results directory."""
    table.to_csv(results_dir / f"{name}.csv", index=False, float_format="%.6g")


def run_arm(
    model: int,
    cases: list[tuple[float, int]] | None = None,
    periods: int = config.NUM_PERIODS,
    num_panels: int = config.NUM_PANELS,
    workers: int = 1,
) -> ArmResult:
    """Choose lambda for every kernel and case, then compute the errors of all estimators."""
    choices = choose_lambdas(model, all_cases() if cases is None else cases, periods, workers)
    errors = panel_errors(model, choices, periods, num_panels, workers)
    return ArmResult(choices, errors, summarize(errors, [*CASE, "estimator"]))


def comparison_table(model: int, result: ArmResult) -> pd.DataFrame:
    """The entries of Table 1, 2 or 3 next to the values of the paper."""
    keys = [*CASE, "estimator"]
    values = result.summary.merge(result.choices[[*keys, "fraction"]], on=keys, how="left")
    long = values.melt(
        id_vars=[*keys, "standard_error"],
        value_vars=["error", "num_factors", "fraction"],
        var_name="quantity",
    )
    long["standard_error"] = long["standard_error"].where(long["quantity"] == "error")
    return compare(long, paper_values.simulation_table(model), [*keys, "quantity"])


def _best_ipca_ratio(errors: pd.DataFrame, kernel: str) -> pd.Series:
    """Smallest median error of IPCA over that of the kernel factor estimator, per case."""
    ipca = [name for name in errors if name.startswith("ipca") and SIX_STARTS not in name]
    return errors[ipca].min(axis=1) / errors[kernel]


def arm_claims(model: int, result: ArmResult) -> list[Claim]:
    """Statements of Section 7.3 that hold for each of the three models."""
    median = result.summary.pivot(index=CASE, columns="estimator", values="error")
    error_se = result.summary.pivot(index=CASE, columns="estimator", values="standard_error")
    paper = paper_values.simulation_table(model)
    paper_median = paper[paper["quantity"] == "error"].pivot(
        index=CASE, columns="estimator", values="paper"
    )
    ipca = [name for name in median if name.startswith("ipca") and SIX_STARTS not in name]
    claims = []
    for kernel in model_kernels(model):
        wins = pd.DataFrame(
            {
                name: is_below(median[kernel], median[name], error_se[kernel], error_se[name])
                for name in ipca
            }
        ).all(axis=1)
        claims.append(
            count_claim(f"cases with {kernel} below IPCA for every K", int(wins.sum()), 6)
        )
        ratio = _best_ipca_ratio(median, kernel)
        paper_ratio = _best_ipca_ratio(paper_median, kernel)
        claims += range_claims(
            f"smallest IPCA median error / {kernel}", ratio, paper_ratio.min(), paper_ratio.max()
        )
        growing = sum(group.is_monotonic_increasing for _, group in ratio.groupby(level="s"))
        claims.append(
            count_claim(f"values of s for which this ratio grows with M, {kernel}", growing, 2)
        )
        falling = sum(
            group.is_monotonic_decreasing for _, group in median[kernel].groupby(level="s")
        )
        claims.append(
            count_claim(f"values of s for which the error falls with M, {kernel}", falling, 2)
        )
    in_tables = [name for name in median if SIX_STARTS not in name]
    largest = float((error_se[in_tables] / median[in_tables]).max().max())
    claims.append(limit_claim("largest standard error / median error", largest, 0.02))
    return claims


def six_start_changes(result: ArmResult) -> pd.DataFrame:
    """Median errors of IPCA with one start and with the best of six starts."""
    median = result.summary.pivot(index=CASE, columns="estimator", values="error")
    rows = []
    for name in median:
        if name.endswith(SIX_STARTS):
            single = name.removesuffix(SIX_STARTS)
            for (s, m), row in median.iterrows():
                rows.append((s, m, single, row[single], row[name]))
    table = pd.DataFrame(rows, columns=[*CASE, "estimator", "one_start", "six_starts"])
    table["changes_table_entry"] = table["one_start"].round(3) != table["six_starts"].round(3)
    return table


def plot_medians(model: int, result: ArmResult, path: Path) -> None:
    """Median errors against M for each s, with the values of the paper as crosses."""
    paper = paper_values.simulation_table(model)
    figure, axes = plt.subplots(1, len(config.NOISE_STDS), figsize=(11, 4.5))
    for axis, s in zip(axes, config.NOISE_STDS):
        for name, label in LABELS.items():
            rows = result.summary.query("estimator == @name and s == @s")
            if rows.empty:
                continue
            line = axis.errorbar(
                rows["M"], rows["error"], yerr=rows["standard_error"], marker="o", ms=4, label=label
            )
            reported = paper.query("estimator == @name and s == @s and quantity == 'error'")
            axis.plot(reported["M"], reported["paper"], "x", color=line[0].get_color(), ms=8)
        axis.set(
            xscale="log", yscale="log", xlabel="number of assets M",
            ylabel="median of $err_T$ over the panels", title=f"model {model}, s = {s}",
        )  # fmt: skip
        axis.set_xticks(config.ASSET_COUNTS, [str(m) for m in config.ASSET_COUNTS])
        axis.minorticks_off()
    axes[0].legend(fontsize=8, title="line: this run, cross: paper", title_fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_arm(
    model: int, result: ArmResult, claims: list[Claim], results_dir: Path = RESULTS_DIR
) -> None:
    """Write all tables and the figure of one arm."""
    name = f"exp{model}"
    save(result.choices, f"{name}_lambda_choice", results_dir)
    save(result.errors, f"{name}_panel_errors", results_dir)
    save(result.summary, f"{name}_summary", results_dir)
    save(comparison_table(model, result), f"{name}_comparison", results_dir)
    save(six_start_changes(result), f"{name}_ipca_starts", results_dir)
    save(pd.DataFrame(claims), f"{name}_claims", results_dir)
    plot_medians(model, result, results_dir / f"{name}_median_errors.png")


def print_arm(model: int, result: ArmResult, claims: list[Claim]) -> None:
    """Print the comparison with the paper."""
    table = comparison_table(model, result)
    print(table.round(4).to_string(index=False))
    print(table["verdict"].value_counts().to_string())
    print(pd.DataFrame(claims).round(4).to_string(index=False))
