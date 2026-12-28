"""Kernel factor estimator with lambda = lambda_* and the bound of Corollary 6.4 (Table 4)."""

from functools import reduce
from pathlib import Path

import matplotlib
import pandas as pd

from data.generate_synthetic import SEPARATE_PANEL, case_panel
from src import config, noise_level, paper_values
from src.estimator import evaluate_basis, fitted_returns, panel_statistics
from src.evaluation import (
    Claim,
    compare,
    count_claim,
    is_below,
    limit_claim,
    range_claims,
    return_error,
    verdict,
)
from src.matrix_problem import solve
from src.reporting import parse_workers, save
from src.simulation import (
    CASE,
    RESULTS_DIR,
    all_cases,
    cached_basis,
    load_choices,
    run_parallel,
    summarize,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (the backend must be set first)

MODELS = (1, 2, 3)
KERNELS = {1: "kernel", 2: "kernel", 3: "kernel_k1k2"}  # estimators of Table 4
PAPER_BOUND_RANGE = (0.24, 0.48)  # median error / bound (Section 7.3)
PAPER_DELTA_LIMIT = 0.017  # delta_G in all cases (Appendix C)


def _moments_task(
    model: int, s: float, m: int, periods: int, stream: int
) -> noise_level.NoiseMoments:
    """Sums over the periods of one panel for the noise level."""
    basis = cached_basis(model, model == 3)
    return noise_level.panel_noise_moments(basis, model, case_panel(model, s, m, stream, periods))


def noise_levels(
    model: int, cases: list[tuple[float, int]], periods: int, num_panels: int, workers: int
) -> pd.DataFrame:
    """lambda_*, delta_G, trace norm of Q h0 and the bound (34) for every case.

    The averages are over all periods of the separate panel and of the panels of the case.
    """
    trace_norm = noise_level.projection_trace_norm(cached_basis(model, model == 3), model)
    rows = []
    for s, m in cases:
        tasks = [(model, s, m, periods, n) for n in (SEPARATE_PANEL, *range(num_panels))]
        # Blocks of panels keep only a few p x p matrices in memory.
        partial = [
            reduce(noise_level.NoiseMoments.__add__, run_parallel(_moments_task, block, workers))
            for block in (tasks[i : i + workers] for i in range(0, len(tasks), workers))
        ]
        moments = reduce(noise_level.NoiseMoments.__add__, partial)
        lam, delta = noise_level.noise_level(moments, s, m)
        rows.append(
            {
                "model": model, "s": s, "M": m, "periods": moments.periods, "lambda_star": lam,
                "delta": delta, "trace_norm": trace_norm,
                "bound": noise_level.error_bound(lam, trace_norm, delta),
            }
        )  # fmt: skip
    return pd.DataFrame(rows)


def _fit_task(model: int, s: float, m: int, periods: int, number: int, lam: float) -> dict:
    """Error err_T of the kernel factor estimator with lambda = lambda_* on one panel."""
    panel = case_panel(model, s, m, number, periods)
    values = evaluate_basis(cached_basis(model, model == 3), panel)
    solution = solve(panel_statistics(values, panel.returns), lam)
    return {
        "model": model, "s": s, "M": m, "panel": number,
        "error": return_error(fitted_returns(values, solution.matrix), panel.noise_free),
        "num_factors": solution.num_factors, "iterations": solution.iterations,
    }  # fmt: skip


def run(
    cases: list[tuple[float, int]] | None = None,
    models: tuple[int, ...] = MODELS,
    periods: int = config.NUM_PERIODS,
    num_panels: int = config.NUM_PANELS,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 4 without the column ``ratio``, and the errors per panel."""
    cases = all_cases() if cases is None else cases
    levels = pd.concat(
        [noise_levels(model, cases, periods, num_panels, workers) for model in models],
        ignore_index=True,
    )
    tasks = [
        (row.model, row.s, row.M, periods, number, row.lambda_star)
        for row in levels.itertuples()
        for number in range(num_panels)
    ]
    errors = pd.DataFrame(run_parallel(_fit_task, tasks, workers))
    keys = ["model", *CASE]
    return levels.merge(summarize(errors, keys), on=keys), errors


def add_main_simulation(table: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Add the chosen lambda, its results and the best IPCA from the files of Tables 1 to 3."""
    parts = []
    for model, estimator in KERNELS.items():
        summary = pd.read_csv(results_dir / f"exp{model}_summary.csv")
        chosen = summary[summary["estimator"] == estimator].merge(
            load_choices(model, results_dir)[["estimator", *CASE, "lambda"]],
            on=["estimator", *CASE],
        )
        chosen = chosen[[*CASE, "lambda", "error", "standard_error", "num_factors"]]
        single = summary[summary["estimator"].str.fullmatch(r"ipca_K\d")]
        best = single.loc[single.groupby(CASE)["error"].idxmin()]
        part = chosen.merge(
            best[[*CASE, "error", "standard_error"]], on=CASE, suffixes=("_chosen", "_ipca")
        )
        part = part.rename(
            columns={"lambda": "lambda_chosen", "num_factors": "num_factors_chosen"}
        )
        parts.append(part.assign(model=model))
    joined = table.merge(pd.concat(parts), on=["model", *CASE], validate="one_to_one")
    joined["ratio"] = joined["lambda_chosen"] / joined["lambda_star"]
    joined["error_to_bound"] = joined["error"] / joined["bound"]
    return joined


def comparison_table(table: pd.DataFrame) -> pd.DataFrame:
    """The entries of Table 4 next to the values of the paper."""
    keys = ["model", *CASE]
    quantities = ["lambda_star", "ratio", "bound", "error", "num_factors"]
    long = table.melt(id_vars=keys, value_vars=quantities, var_name="quantity")
    return compare(long, paper_values.noise_level_table(), [*keys, "quantity"])


def claims(table: pd.DataFrame) -> list[Claim]:
    """Statements of Section 7.3 and Appendix C on the noise level."""
    error, error_se = table["error"], table["standard_error"]
    norms = table.groupby("model")["trace_norm"].first()
    below_ipca = is_below(error, table["error_ipca"], error_se, table["standard_error_ipca"])
    chosen_better = is_below(
        table["error_chosen"], error, table["standard_error_chosen"], error_se
    )
    more_factors = table["num_factors_chosen"] > table["num_factors"]
    return [
        *(
            Claim(f"trace norm of Q h0, model {model}", norm, str(paper), verdict(norm, paper))
            for (model, norm), paper in zip(norms.items(), paper_values.PROJECTION_TRACE_NORMS)
        ),
        limit_claim("largest delta_G", table["delta"].max(), PAPER_DELTA_LIMIT),
        *range_claims("median error / bound (34)", table["error_to_bound"], *PAPER_BOUND_RANGE),
        count_claim("cases with the error at lambda_* below every IPCA", int(below_ipca.sum()), 15),
        count_claim("cases with the chosen lambda below lambda_*", int((table["ratio"] < 1).sum()), 17),
        count_claim("cases with a smaller error at the chosen lambda", int(chosen_better.sum()), 16),
        count_claim("cases with more factors at the chosen lambda", int(more_factors.sum()), 16),
    ]


def plot_bound(table: pd.DataFrame, path: Path) -> None:
    """Median error against the bound (34) for the 18 cases."""
    figure, axis = plt.subplots(figsize=(6, 5))
    for model, rows in table.groupby("model"):
        axis.scatter(rows["bound"], rows["error"], label=f"model {model}")
    ends = [0.9 * table["bound"].min(), 1.1 * table["bound"].max()]
    axis.plot(ends, ends, "k-", lw=1, label="error = bound")
    for share, style in zip(PAPER_BOUND_RANGE, (":", "--")):
        axis.plot(ends, [share * x for x in ends], "k", ls=style, lw=1, label=f"{share:.0%} of bound")
    axis.set(
        xscale="log", yscale="log", xlabel="bound (34) for $\\lambda = \\lambda_*$",
        ylabel="median of $err_T$ for $\\lambda = \\lambda_*$",
        title="Median error and bound of Corollary 6.4",
    )  # fmt: skip
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    """Run the 18 cases and save the results."""
    workers = parse_workers()
    for model in MODELS:
        load_choices(model)  # fails before the long run if Tables 1 to 3 are missing
    raw, errors = run(workers=workers)
    table = add_main_simulation(raw)
    comparison, statements = comparison_table(table), pd.DataFrame(claims(table))
    save(table, "exp4_summary")
    save(errors, "exp4_panel_errors")
    save(comparison, "exp4_comparison")
    save(statements, "exp4_claims")
    plot_bound(table, RESULTS_DIR / "exp4_error_and_bound.png")
    print(comparison.round(4).to_string(index=False))
    print(statements.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
