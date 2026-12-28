"""Model 1 (Table 1): kernel factor estimator, IPCA and the regression on the true loadings."""

from src.reporting import arm_claims, parse_workers, print_arm, run_arm, save_arm

MODEL = 1


def main() -> None:
    """Run the six cases of model 1 and save the results."""
    result = run_arm(MODEL, workers=parse_workers())
    claims = arm_claims(MODEL, result)
    save_arm(MODEL, result, claims)
    print_arm(MODEL, result, claims)


if __name__ == "__main__":
    main()
