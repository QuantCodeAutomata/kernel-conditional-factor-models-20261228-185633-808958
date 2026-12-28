"""Model 3 (Table 3): kernels with and without the common component."""

from src.evaluation import Claim, count_claim, range_claims
from src.reporting import ArmResult, arm_claims, parse_workers, print_arm, run_arm, save_arm

MODEL = 3
PAPER_REDUCTION = (0.02, 0.08)  # median error with k(1)k(2) below that with k(1), Section 7.3
PAPER_PANEL_WINS = 120  # panels in which the kernel k(1)k(2) has the smaller error, Section 7.3


def common_component_claims(result: ArmResult) -> list[Claim]:
    """Comparison of the two kernels, by panel and by the median errors."""
    panels = result.errors.pivot(index=["s", "M", "panel"], columns="estimator", values="error")
    wins = int((panels["kernel_k1k2"] < panels["kernel_k1"]).sum())
    median = result.summary.pivot(index=["s", "M"], columns="estimator", values="error")
    reduction = 1.0 - median["kernel_k1k2"] / median["kernel_k1"]
    return [
        count_claim("panels with kernel_k1k2 below kernel_k1", wins, PAPER_PANEL_WINS),
        *range_claims("reduction of the median error by k(2)", reduction, *PAPER_REDUCTION),
    ]


def main() -> None:
    """Run the six cases of model 3 and save the results."""
    result = run_arm(MODEL, workers=parse_workers())
    claims = arm_claims(MODEL, result) + common_component_claims(result)
    save_arm(MODEL, result, claims)
    print_arm(MODEL, result, claims)


if __name__ == "__main__":
    main()
