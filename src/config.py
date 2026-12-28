"""All experiment parameters.

Section, appendix, equation and table numbers refer to C. Beney and D. Filipovic,
"Kernel conditional factor models", arXiv:2612.39817 (2026).
"""

# --- Simulation design shared by all experiments (Section 7.1) ---------------------------

NUM_PERIODS = 200  # T, periods per panel (Section 7.1)
NUM_PANELS = 20  # independent panels per case (Section 7)
NOISE_STDS = (0.5, 2.0)  # s, standard deviation of the noise (Section 7.1)
ASSET_COUNTS = (25, 100, 400)  # M, assets per period (Section 7.1)
BASE_SEED = 20261223  # root of all random streams (not specified in the paper)

# --- Model 1 (Eq. 36) ----------------------------------------------------------------------

MODEL1_FACTOR_MEANS = (0.5, 0.2, 0.2, 0.5)  # means of F1..F4 (Section 7.1)
MODEL1_FACTOR_STDS = (0.4, 0.5, 0.5, 1.0)  # standard deviations of F1..F4 (Section 7.1)

# --- Model 2 (Eq. 38) ----------------------------------------------------------------------

MODEL2_XI_MEANS = (0.5, 1.0)  # means of xi_1, xi_2 (Section 7.1)
MODEL2_XI_STDS = (0.4, 0.5)  # standard deviations of xi_1, xi_2 (Section 7.1)
BUMP_RATE = 4.0  # rate c in exp(-c (y - centre)^2), models 2 and 3 (Eqs. 38, 39)

# --- Model 3 (Eq. 39) ----------------------------------------------------------------------

MODEL3_FACTOR_MEANS = (0.5, 1.0)  # means of F1, F2 (Section 7.1)
MODEL3_FACTOR_STDS = (0.4, 0.5)  # standard deviations of F1, F2 (Section 7.1)
MODEL3_MAX_CORRELATION = 0.95  # iota is uniform on [-0.95, 0.95] (Section 7.1)
MODEL3_COMMON_SCALE = 3.0  # factor of chi in the centre of the bump (Eq. 39)

# --- Kernel and Nystroem points (Sections 4.3 and 7.1) -------------------------------------

MATERN_NU = 1.5  # smoothness of k_o(u,u') = (1 + 4 sqrt(3)|u-u'|) exp(-4 sqrt(3)|u-u'|)
MATERN_LENGTH_SCALE = 0.25  # length scale giving the factor 4 sqrt(3) in k_o (Section 7.1)
GRID_POINTS_PER_AXIS = 15  # grid on [-1,1]^2 per coordinate, m = 225 (Section 7.1)
MODEL2_NYSTROEM_POINTS = 120  # equally spaced points on [-1,1] (Section 7.1)
COMMON_GRID_POINTS = 9  # equally spaced values of chi (Section 7.1)
COMMON_GRID_LIMIT = 1.0 / 3.0  # the values of chi run from -1/3 to 1/3 (Section 7.1)
RANK_TOLERANCE = 1e-10  # eigenvalues of K_m at most this times the largest one are dropped
# (relative, dimensionless; not specified in the paper)

# --- Solver of the matrix problem (Algorithm 1, Appendix C) --------------------------------

GAP_TOLERANCE = 1e-6  # vartheta, duality gap relative to the objective (Section 7.1)
MAX_SOLVER_ITERATIONS = 20000  # exceeding it raises an error (not specified in the paper)

# --- Cross-validation (Sections 4.4 and 7.1) -----------------------------------------------

NUM_FOLDS = 5  # J, folds over the assets (Section 7.1)
LAMBDA_FRACTIONS = (0.9, 0.3, 0.1, 0.03, 0.01)  # lambda / lambda_max,T (Section 7.1)

# --- IPCA (Eq. 35, Appendix C) -------------------------------------------------------------

IPCA_TOLERANCE = 1e-9  # change of the rows (Gamma F_t)^T relative to the Frobenius norm
IPCA_MAX_ALTERNATIONS = 500  # upper limit of the alternations (Appendix C)
IPCA_RANDOM_STARTS = 5  # additional random orthonormal starts (Appendix C)

# --- Reporting (Appendix C) ----------------------------------------------------------------

BOOTSTRAP_SAMPLES = 2000  # bootstrap samples of the 20 panels (Appendix C)

# --- Noise level, Corollary 6.4 (Section 6.2, Appendix C, Table 4) -------------------------

QUADRATURE_NODES = 400  # Gauss-Legendre nodes for zeta in model 2 (Appendix C)

# --- Warm start for an expanding window (Appendix E) ---------------------------------------

EXTENDED_LENGTHS = (201, 220)  # T', lengths of the extended panel, periods (Appendix E)

# --- Sensitivity to the random draws (not part of the paper) -------------------------------

WARM_START_DRAWS = 10  # panels per case of Appendix E (one in the paper)
DELTA_SETS = 20  # independent sets of 4200 periods for delta_G (one in the paper)
STANDARD_ERROR_SETS = 20  # sets of 20 panels for the standard errors (one in the paper)
IPCA_STARTS_SETS = 20  # sets of 20 panels for IPCA with six starts (one in the paper)

# --- Execution -----------------------------------------------------------------------------

NUM_WORKERS = 4  # parallel processes; does not change the results

# --- Verdicts on the comparison with the paper ---------------------------------------------

REPRODUCED_TOLERANCE = 0.10  # relative difference up to which a value is reproduced
MATERIAL_TOLERANCE = 0.50  # relative difference above which a value is not reproduced
