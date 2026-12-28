"""Values reported in Tables 1 to 4 of the paper, in the column names of this repository."""

import pandas as pd

CASE_COLUMNS = ["s", "M"]
CASES = [(0.5, 25), (0.5, 100), (0.5, 400), (2.0, 25), (2.0, 100), (2.0, 400)]

# (estimator, median errors in the order of CASES)
ERRORS = {
    1: [
        ("kernel", (0.247, 0.145, 0.090, 0.634, 0.448, 0.249)),
        ("ipca_K1", (0.552, 0.544, 0.547, 0.679, 0.589, 0.566)),
        ("ipca_K2", (0.460, 0.453, 0.460, 0.730, 0.541, 0.488)),
        ("ipca_K3", (0.377, 0.359, 0.366, 0.772, 0.499, 0.412)),
        ("benchmark", (0.203, 0.099, 0.050, 0.797, 0.399, 0.200)),
    ],
    2: [
        ("kernel", (0.190, 0.120, 0.061, 0.529, 0.330, 0.195)),
        ("ipca_K1", (0.412, 0.410, 0.405, 0.566, 0.459, 0.416)),
        ("ipca_K2", (0.293, 0.278, 0.268, 0.619, 0.398, 0.303)),
    ],
    3: [
        ("kernel_k1k2", (0.235, 0.121, 0.074, 0.517, 0.354, 0.230)),
        ("kernel_k1", (0.253, 0.129, 0.076, 0.541, 0.369, 0.249)),
        ("ipca_K1", (0.390, 0.389, 0.389, 0.552, 0.431, 0.400)),
        ("ipca_K2", (0.294, 0.286, 0.277, 0.634, 0.395, 0.309)),
        ("ipca_K3", (0.306, 0.289, 0.278, 0.744, 0.438, 0.325)),
    ],
}

# (estimator, average number of factors)
NUM_FACTORS = {
    1: [("kernel", (8.1, 22.3, 6.0, 11.1, 4.0, 9.9))],
    2: [("kernel", (6.7, 5.0, 6.1, 2.9, 5.0, 7.3))],
    3: [
        ("kernel_k1k2", (3.1, 11.1, 21.0, 4.3, 13.2, 3.3)),
        ("kernel_k1", (3.5, 11.5, 21.2, 4.8, 13.3, 3.7)),
    ],
}

# (estimator, chosen lambda / lambda_max,T)
FRACTIONS = {
    1: [("kernel", (0.1, 0.03, 0.03, 0.3, 0.3, 0.1))],
    2: [("kernel", (0.03, 0.03, 0.01, 0.3, 0.1, 0.03))],
    3: [
        ("kernel_k1k2", (0.1, 0.03, 0.01, 0.3, 0.1, 0.1)),
        ("kernel_k1", (0.1, 0.03, 0.01, 0.3, 0.1, 0.1)),
    ],
}

# model: (lambda_*, ratio, bound, error, num_factors) per case of Table 4
TABLE4 = {
    1: [
        (0.0268, 0.68, 0.695, 0.291, 4.0),
        (0.0134, 0.39, 0.495, 0.173, 4.0),
        (0.0067, 0.81, 0.354, 0.100, 4.0),
        (0.1073, 0.55, 1.377, 0.646, 3.9),
        (0.0536, 0.92, 0.978, 0.468, 4.0),
        (0.0268, 0.65, 0.695, 0.297, 4.0),
    ],
    2: [
        (0.0519, 0.30, 0.632, 0.246, 3.0),
        (0.0259, 0.61, 0.447, 0.150, 4.0),
        (0.0130, 0.39, 0.316, 0.089, 4.8),
        (0.2071, 0.82, 1.263, 0.574, 2.0),
        (0.1037, 0.48, 0.894, 0.403, 2.9),
        (0.0518, 0.28, 0.632, 0.245, 3.0),
    ],
    3: [
        (0.0220, 1.03, 0.713, 0.232, 3.2),
        (0.0111, 0.60, 0.504, 0.144, 3.6),
        (0.0055, 0.41, 0.360, 0.087, 4.2),
        (0.0881, 0.84, 1.411, 0.550, 2.2),
        (0.0441, 0.53, 0.998, 0.359, 3.0),
        (0.0221, 0.99, 0.708, 0.231, 3.1),
    ],
}

PROJECTION_TRACE_NORMS = (8.68, 3.85, 11.05)  # ||Q h0||_{S_1} of models 1, 2, 3 (Appendix C)


def simulation_table(model: int) -> pd.DataFrame:
    """Table 1, 2 or 3 as rows (s, M, estimator, quantity, paper)."""
    rows = []
    for quantity, source in (
        ("error", ERRORS),
        ("num_factors", NUM_FACTORS),
        ("fraction", FRACTIONS),
    ):
        for estimator, values in source[model]:
            rows += [
                (s, m, estimator, quantity, value) for (s, m), value in zip(CASES, values)
            ]
    return pd.DataFrame(rows, columns=[*CASE_COLUMNS, "estimator", "quantity", "paper"])


def noise_level_table() -> pd.DataFrame:
    """Table 4 as rows (model, s, M, quantity, paper)."""
    quantities = ("lambda_star", "ratio", "bound", "error", "num_factors")
    rows = [
        (model, s, m, quantity, value)
        for model, table in TABLE4.items()
        for (s, m), values in zip(CASES, table)
        for quantity, value in zip(quantities, values)
    ]
    return pd.DataFrame(rows, columns=["model", *CASE_COLUMNS, "quantity", "paper"])
