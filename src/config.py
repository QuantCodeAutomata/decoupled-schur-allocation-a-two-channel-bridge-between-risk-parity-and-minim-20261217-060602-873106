"""All experiment parameters (module-level constants; see each comment for meaning, unit, source)."""

# ---------------------------------------------------------------- common
GAMMA_GRID_11 = [round(0.1 * i, 1) for i in range(11)]  # diagonal grid gamma = 0, 0.1, ..., 1 (Sec. 5.2-5.3)
ANNUALIZATION_DAYS = 252  # trading days per year used for annualizing, including U7 (Sec. 5.1)
RESULTS_DIR = "results"  # output directory for tables and figures (repository layout)

# ---------------------------------------------------------------- exp_1: endpoints and spectral bounds (Sec. 3, App. B)
EXP1_SEED = 2024  # RNG seed of the random universes (not specified in the paper)
EXP1_N_UNIVERSES = 200  # number of random universes in the eigenvalue-floor check (App. B)
EXP1_DIM_MIN = 3  # smallest random dimension (Sec. 4.2 recipe)
EXP1_DIM_MAX = 8  # largest random dimension (Sec. 4.2 recipe)
EXP1_OBS_MIN = 20  # sample correlations use max(2n, EXP1_OBS_MIN) Gaussian draws (Sec. 4.2)
EXP1_LOGVOL_SD = 0.35  # sd of log-volatility, lognormal volatilities (not specified for App. B; Sec. 4.3 value)
EXP1_VOL_SCALE = 0.25  # volatility level multiplying exp(N(0, sd^2)) (not specified; Sec. 4.3 value)
EXP1_G_GRID = [round(0.1 * i, 1) for i in range(11)]  # metric parameters g checked for spectral bounds / long-only edge
EXP1_H_GRID = [round(0.1 * i, 1) for i in range(11)]  # target parameters h in the exact-recovery / scaling checks
EXP1_SCALE_FACTORS = [0.01, 7.3, 1000.0]  # covariance rescaling factors c in Lemma 3.2 checks (not specified)
EXP1_SPLIT_RULE = "merge_height"  # top split rule of the verification trees (not specified in App. B; Sec. 5 rule)

# ---------------------------------------------------------------- exp_2: two assets (Sec. 3.4-3.5, 4.1, App. B)
EXP2_SIGMA_HIGH_CORR = [[400.0, 18.0], [18.0, 1.0]]  # covariance of the singular-curve example (Sec. 4.1)
EXP2_ROOTS_PAPER = [0.1229033, 0.2217569]  # diagonal budget roots reported in Sec. 4.1
EXP2_HSTAR_G = 0.2  # g at which the singular curve is evaluated (Sec. 4.1)
EXP2_HSTAR_PAPER = 0.1950536  # h*(0.2) reported in Sec. 4.1
EXP2_GRIDMISS_RHO = 0.86406  # correlation of the grid-miss example (Sec. 4.1)
EXP2_GRIDMISS_SCALE = 20.0  # sigma_1 in Sigma = [[400, 20 rho], [20 rho, 1]] (Sec. 4.1)
EXP2_GRIDMISS_ROOTS_PAPER = [0.16679, 0.16815]  # roots between adjacent grid points (Sec. 4.1)
EXP2_NONMONO_SIGMA = [[1.0, -2.0], [-2.0, 8.0]]  # non-monotone example (Sec. 4.1)
EXP2_NONMONO_GAMMAS = [0.1, 0.4]  # gammas at which distance to minimum variance is reported (Sec. 4.1)
EXP2_DIAG_SIGMA = [[1.0, 0.0], [0.0, 4.0]]  # constant-endpoint example diag(1, 4) (Sec. 4.1)
EXP2_VANISH_SIGMA = [[4.0, 1.5], [1.5, 1.0]]  # example with vanishing target b_A (Sec. 4.1)
EXP2_FORMULA22_V_MIN = 0.05  # lower end of the v = sigma_2^2/sigma_1^2 grid for formula (22) (App. B)
EXP2_FORMULA22_V_MAX = 20.0  # upper end of the v grid (App. B)
EXP2_FORMULA22_N_V = 59  # number of v values (App. B; spacing not specified, geometric grid assumed)
EXP2_ROOT_SCAN_POINTS = 20001  # dense evaluation points before Brent refinement (not specified)

# ---------------------------------------------------------------- exp_3: augmented formulation (Sec. 4.2, Table 1)
EXP3_SEED = 2025  # RNG seed of the 200 random covariances (not specified in the paper)
EXP3_N_DRAWS = 200  # number of random covariance matrices (Sec. 4.2)
EXP3_DIM_MIN = 3  # smallest dimension (Sec. 4.2)
EXP3_DIM_MAX = 8  # largest dimension (Sec. 4.2)
EXP3_OBS_MIN = 20  # sample correlation from max(2n, 20) Gaussian draws (Sec. 4.2)
EXP3_LOGVOL_SD = 0.35  # sd of log-volatility (not specified in Sec. 4.2)
EXP3_VOL_SCALE = 0.25  # volatility level (not specified in Sec. 4.2)
EXP3_SPLIT_RULE = "merge_height"  # top split rule for random-matrix comparisons (not specified in Sec. 4.2)
EXP3_TERMINAL_SIZES_SENSITIVITY = [1, 2, 3]  # blocks of at most this size get inverse-variance terminal weights (not specified in the paper)
EXP3_SPLIT_RULES_SENSITIVITY = ["merge_height", "midpoint"]  # split rules compared for the random universes (not specified in Sec. 4.2)
EXP3_EQ23_GAMMAS = [0.25, 0.50, 0.75]  # gammas of Table 1
EXP3_TABLE1_PAPER = [0.0152, 0.0112, 0.0020]  # Table 1 l1 distances
EXP3_EQ23_SIGMA = [
    [1.0, 0.6, 0.375, 0.375],
    [0.6, 1.0, 0.375, 0.375],
    [0.375, 0.375, 2.25, 0.9],
    [0.375, 0.375, 0.9, 2.25],
]  # Eq. (23)

# ---------------------------------------------------------------- exp_4: balanced 8+8 generator (Sec. 4.3, Table 2)
EXP4_BLOCK_SIZES = (8, 8)  # assets per block (Sec. 4.3)
EXP4_RHO_WITHIN = (0.55, 0.20)  # within-block correlations (Sec. 4.3)
EXP4_BETA = 0.15  # cross-block correlation (Sec. 4.3)
EXP4_VOL_LEVEL = 0.25  # volatility level in sigma_i = 0.25 exp(N(0, 0.35^2)) (Sec. 4.3)
EXP4_VOL_LOGSD = 0.35  # log-volatility sd (Sec. 4.3)
EXP4_DESIGN_NAME = "balanced 8+8"  # CRC-32 of this string seeds the volatility draw (Sec. 4.3)
EXP4_OBS_SEED = 7  # seed of the single observation stream default_rng (Sec. 4.3)
EXP4_EIG_FLOOR = 1e-10  # eigenvalue floor of the population covariance (Sec. 4.3)
EXP4_INDIVIDUAL_T = (2000, 40)  # sample sizes of the individual draws, in stream order (Sec. 4.3)
EXP4_GRID_N = 21  # parameter grid points per axis for the individual draws (Sec. 4.3; values inferred 0, .05, ..., 1)
EXP4_DETECT_GRID_N = 11  # grid points per axis in the singularity detection (Sec. 4.3)
EXP4_DETECT_T = (40, 250, 2000)  # sample sizes of the 200-draw detection study, in stream order (Sec. 4.3)
EXP4_DETECT_DRAWS = 200  # draws per sample size (Sec. 4.3)
EXP4_COV_DDOF = 1  # sample covariance denominator T - ddof (not specified in the paper)
EXP4_SPLIT_TOP = 8  # top split at the true block boundary (Sec. 4.3)
EXP4_LEVERAGE_EDGE_TOL = 1e-10  # tolerance for "leverage one" on the h = 0 edge (numerical precision)
EXP4_SINGULARITY_ZERO_TOL = 0.0  # budgets are flagged when their sign differs between adjacent grid points
