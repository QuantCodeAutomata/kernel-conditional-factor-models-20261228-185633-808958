"""Model 2 (Table 2): a return function with infinitely many factors."""

from src.evaluation import Claim, range_claims
from src.reporting import ArmResult, arm_claims, parse_workers, print_arm, run_arm, save_arm

MODEL = 2
PAPER_FACTOR_RANGE = (2.9, 7.3)  # smallest and largest average number of factors in Table 2


def factor_claims(result: ArmResult) -> list[Claim]:
    """Range of the average number of estimated factors over the six cases."""
    factors = result.summary.query("estimator == 'kernel'")["num_factors"]
    return range_claims("average number of factors of kernel", factors, *PAPER_FACTOR_RANGE)


def main() -> None:
    """Run the six cases of model 2 and save the results."""
    result = run_arm(MODEL, workers=parse_workers())
    claims = arm_claims(MODEL, result) + factor_claims(result)
    save_arm(MODEL, result, claims)
    print_arm(MODEL, result, claims)


if __name__ == "__main__":
    main()
