"""Sensitivity of the results of Tables 1 to 4 and Appendix E to random draws and open details.

- Chosen lambda: the threshold lambda_max,T of one separate panel sets its level. The spread of
  the threshold over the panels, and the errors at the lambda implied by Table 4.
- delta_G in model 3 with M = 25 for repeated sets of 4200 periods.
- Largest standard error of a median relative to the median, for repeated sets of 20 panels.
- IPCA with six starts for repeated sets of 20 panels, for the entry that changes in the paper.
- Appendix E for repeated panels, for two forms of the restart by the value of the objective and
  for the lambda implied by Table 4.
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import (
    DELTA_PANEL,
    EXTENDED_PANEL,
    IPCA_STARTS_PANEL,
    STANDARD_ERROR_PANEL,
    case_panel,
)
from exp.exp4 import KERNELS, fit_task
from exp.exp5 import MODELS as WARM_START_MODELS
from exp.exp5 import expanding_window
from src import config, ipca, paper_values
from src.estimator import evaluate_basis, fitted_returns, panel_statistics
from src.evaluation import is_below, median_standard_error, return_error
from src.matrix_problem import lambda_max
from src.noise_level import projection_coefficients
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

KEYS = ["model", *CASE]
WARM_START_VARIANTS = ("main", "discard_increased_iterate", "lambda_of_table_4")


def paper_lambdas() -> pd.Series:
    """Lambda chosen in the paper, ratio times lambda_* of Table 4, by (model, s, M)."""
    paper = paper_values.noise_level_table().pivot(index=KEYS, columns="quantity", values="paper")
    return paper["ratio"] * paper["lambda_star"]


def _threshold_task(model: int, s: float, m: int, number: int) -> dict:
    """lambda_max,T of one panel."""
    panel = case_panel(model, s, m, number)
    values = evaluate_basis(cached_basis(model, model == 3), panel)
    threshold = lambda_max(panel_statistics(values, panel.returns))
    return {"model": model, "s": s, "M": m, "threshold": threshold}


def lambda_table(workers: int) -> pd.DataFrame:
    """Errors at the lambda implied by Table 4 (ratio times lambda_*) next to those of exp4."""
    table = pd.read_csv(RESULTS_DIR / "exp4_summary.csv").set_index(KEYS)
    table["lambda_paper"] = paper_lambdas()

    cases = [(*case, n) for case in table.index for n in range(config.NUM_PANELS)]
    thresholds = pd.DataFrame(run_parallel(_threshold_task, cases, workers)).groupby(KEYS)
    for name in ("min", "median", "max"):
        table[f"threshold_{name}"] = thresholds["threshold"].agg(name)
    choices = pd.concat(
        [
            load_choices(model).query("estimator == @kernel").assign(model=model)
            for model, kernel in KERNELS.items()
        ]
    ).set_index(KEYS)
    table["threshold_separate"] = choices["lambda_max"]
    table["threshold_paper"] = table["lambda_paper"] / choices["fraction"]

    tasks = [
        (*case, config.NUM_PERIODS, n, lam)
        for case, lam in table["lambda_paper"].items()
        for n in range(config.NUM_PANELS)
    ]
    refit = summarize(pd.DataFrame(run_parallel(fit_task, tasks, workers)), KEYS).set_index(KEYS)
    for name in ("error", "standard_error", "num_factors"):
        table[f"{name}_at_paper"] = refit[name]
    for label in ("chosen", "at_paper"):
        table[f"smaller_error_{label}"] = is_below(
            table[f"error_{label}"],
            table["error"],
            table[f"standard_error_{label}"],
            table["standard_error"],
        )
        table[f"more_factors_{label}"] = table[f"num_factors_{label}"] > table["num_factors"]
    table["ipca_ratio_chosen"] = table["error_ipca"] / table["error_chosen"]
    table["ipca_ratio_at_paper"] = table["error_ipca"] / table["error_at_paper"]
    columns = [
        "lambda_star", "lambda_chosen", "lambda_paper", "threshold_separate", "threshold_paper",
        "threshold_min", "threshold_median", "threshold_max", "error", "error_chosen",
        "error_at_paper", "standard_error_at_paper", "num_factors", "num_factors_chosen",
        "num_factors_at_paper", "smaller_error_chosen", "smaller_error_at_paper",
        "more_factors_chosen", "more_factors_at_paper", "ipca_ratio_chosen",
        "ipca_ratio_at_paper",
    ]  # fmt: skip
    return table[columns].reset_index()


def _delta_task(s: float, m: int, number: int, periods: int) -> float:
    """delta_G of model 3 over one set of periods."""
    panel = case_panel(3, s, m, DELTA_PANEL + number, periods)
    basis = cached_basis(3, True)
    coefficients = projection_coefficients(basis, 3, panel.draws)
    return return_error(
        fitted_returns(evaluate_basis(basis, panel), coefficients), panel.noise_free
    )


def delta_table(workers: int) -> pd.DataFrame:
    """Distribution of delta_G over independent sets of 4200 periods, model 3, M = 25."""
    periods = config.NUM_PERIODS * (config.NUM_PANELS + 1)
    tasks = [(0.5, 25, n, periods) for n in range(config.DELTA_SETS)]
    deltas = pd.Series(run_parallel(_delta_task, tasks, workers))
    return pd.DataFrame(
        [
            {
                "model": 3, "M": 25, "periods": periods, "sets": len(deltas),
                "min": deltas.min(), "median": deltas.median(), "max": deltas.max(),
                "share_at_most_0.017": (deltas <= 0.017).mean(),
            }
        ]
    )  # fmt: skip


def _standard_error_task(model: int, s: float, m: int, number: int) -> dict[int, float]:
    """Largest standard error / median error of the IPCA entries of a case, one set of panels."""
    errors: dict[int, list[float]] = {}
    for index in range(config.NUM_PANELS):
        stream = STANDARD_ERROR_PANEL + number * config.NUM_PANELS + index
        panel = case_panel(model, s, m, stream)
        regressors = ipca.add_constant(panel.characteristics)
        for k in range(1, regressors.shape[2] + 1):
            fit = ipca.ipca_from_eigenvectors(regressors, panel.returns, k)
            fitted = ipca.ipca_fitted_returns(regressors, fit)
            errors.setdefault(k, []).append(return_error(fitted, panel.noise_free))
    return {k: median_standard_error(np.array(e)) / np.median(e) for k, e in errors.items()}


def standard_error_table(workers: int) -> pd.DataFrame:
    """Largest standard error / median over the IPCA entries of Tables 1 and 2, by set."""
    tasks = [
        (model, s, m, number)
        for model in (1, 2)
        for s, m in all_cases()
        for number in range(config.STANDARD_ERROR_SETS)
    ]
    results = run_parallel(_standard_error_task, tasks, workers)
    rows = pd.DataFrame(
        [
            {"model": model, "set": number, "largest": max(ratios.values())}
            for (model, _, _, number), ratios in zip(tasks, results)
        ]
    )
    largest = rows.groupby(["model", "set"])["largest"].max().groupby("model")
    return pd.DataFrame(
        {
            "sets": largest.size(), "min": largest.min(), "median": largest.median(),
            "max": largest.max(), "share_at_most_0.02": largest.agg(lambda x: (x <= 0.02).mean()),
        }
    ).reset_index()  # fmt: skip


def _ipca_starts_task(number: int) -> dict:
    """Errors of IPCA with one and with six starts on one more panel (model 3, K = 2)."""
    stream = IPCA_STARTS_PANEL + number
    panel = case_panel(3, 2.0, 25, stream)
    regressors = ipca.add_constant(panel.characteristics)
    first = ipca.ipca_from_eigenvectors(regressors, panel.returns, 2)
    rng = np.random.default_rng([config.BASE_SEED, stream])
    best = ipca.ipca_best_of_starts(regressors, panel.returns, first, rng)
    one, six = (
        return_error(ipca.ipca_fitted_returns(regressors, fit), panel.noise_free)
        for fit in (first, best)
    )
    return {"set": number // config.NUM_PANELS, "one_start": one, "six_starts": six}


def ipca_starts_table(workers: int) -> pd.DataFrame:
    """How often six starts change the error of IPCA, for K = 2, s = 2, M = 25 in model 3."""
    numbers = range(config.IPCA_STARTS_SETS * config.NUM_PANELS)
    errors = pd.DataFrame(run_parallel(_ipca_starts_task, [(n,) for n in numbers], workers))
    changed = (errors["six_starts"] - errors["one_start"]).abs() > 1e-6
    medians = errors.groupby("set")[["one_start", "six_starts"]].median().round(3)
    return pd.DataFrame(
        {
            "model": [3], "s": [2.0], "M": [25], "K": [2],
            "panels": len(errors), "panels_changed": int(changed.sum()), "sets": len(medians),
            "sets_with_changed_entry": int((medians["one_start"] != medians["six_starts"]).sum()),
        }
    )  # fmt: skip


def _warm_start_task(
    model: int, s: float, m: int, lam: float, number: int, variant: str
) -> list[dict]:
    """Appendix E on one more panel."""
    rows = expanding_window(
        model, s, m, lam,
        stream=EXTENDED_PANEL + number,
        continue_after_increase=variant != "discard_increased_iterate",
    )  # fmt: skip
    return [{**row, "variant": variant, "draw": number} for row in rows]


def warm_start_table(workers: int) -> pd.DataFrame:
    """Ranges over the twelve cases of Appendix E for each draw of the panels."""
    of_table_4 = paper_lambdas()
    tasks = [
        (
            model, row["s"], row["M"],
            of_table_4[model, row["s"], row["M"]]
            if variant == "lambda_of_table_4"
            else row["lambda"],
            number, variant,
        )
        for model in WARM_START_MODELS
        for row in load_choices(model).to_dict("records")
        for number in range(config.WARM_START_DRAWS)
        for variant in WARM_START_VARIANTS
    ]  # fmt: skip
    results = run_parallel(_warm_start_task, tasks, workers)
    rows = pd.DataFrame([row for part in results for row in part])
    columns = ["iterations_zero", "iterations_warm", "share", "relative_error_difference"]
    ranges = rows.groupby(["variant", "length", "draw"])[columns].agg(["min", "max"])
    ranges.columns = ["_".join(names) for names in ranges.columns]
    return ranges.reset_index()


def main() -> None:
    """Run the five parts and save the tables."""
    workers = parse_workers()
    for name, function in (
        ("warm_start", warm_start_table),
        ("delta", delta_table),
        ("standard_error", standard_error_table),
        ("ipca_starts", ipca_starts_table),
        ("lambda", lambda_table),
    ):
        table = function(workers)
        save(table, f"sensitivity_{name}")
        print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
