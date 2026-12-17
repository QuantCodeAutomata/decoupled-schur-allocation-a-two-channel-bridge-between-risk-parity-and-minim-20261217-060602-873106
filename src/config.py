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

# ---------------------------------------------------------------- empirical pipeline shared by exp_5, exp_6, exp_7 (Sec. 5.1, App. A)
UNIVERSES = {
    "U1": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "V", "JNJ", "WMT", "PG", "MA", "HD", "CVX", "XOM",
           "ABBV", "PFE", "KO", "PEP", "MRK", "BAC", "COST", "TMO", "AVGO", "CSCO", "ACN", "MCD", "ADBE", "ORCL", "LLY"],
    "U2": ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "TLT", "IEF", "SHY", "AGG", "BND", "LQD", "HYG", "TIP", "EMB", "MUB"],
    "U3": ["AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA", "JPM", "JNJ", "WMT", "PG", "XOM", "CVX", "KO", "PEP", "MRK",
           "HD", "MA", "V", "ADBE", "CSCO", "TLT", "IEF", "LQD", "AGG"],
    "U4": ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "MTUM", "QUAL", "USMV", "VLUE", "SIZE"],
    "U5": ["GLD", "SLV", "DBC", "DBA", "SPY", "IWM", "EFA", "EEM", "QQQ", "VNQ"],
    "U6": ["EWJ", "EWG", "EWU", "EWC", "EWA", "EWY", "EWZ", "EWW", "TLT", "IEF"],
    "U7": ["BTC-USD", "ETH-USD", "SPY", "QQQ", "IWM", "GLD", "TLT"],
}  # ticker lists of Table A1 (Yahoo-style symbols as in the paper)
UNIVERSE_FIRST_RETURN = {
    "U1": "2014-01-03", "U2": "2010-01-05", "U3": "2014-01-03", "U4": "2014-01-03",
    "U5": "2010-01-05", "U6": "2010-01-05", "U7": "2018-01-03",
}  # first return date of each panel (Table A1)
UNIVERSE_FIRST_UPDATE_PAPER = {
    "U1": "2015-12-29", "U2": "2011-12-28", "U3": "2015-12-29", "U4": "2015-12-29",
    "U5": "2011-12-28", "U6": "2011-12-28", "U7": "2019-05-18",
}  # first allocation update date reported in Table A1
UNIVERSE_UPDATES_PAPER = {"U1": 120, "U2": 168, "U3": 120, "U4": 120, "U5": 168, "U6": 168, "U7": 116}  # update counts (Table 3)
UNIVERSE_EFFECTIVE_PAPER = {"U1": 30, "U2": 15, "U3": 24, "U4": 14, "U5": 10, "U6": 10, "U7": 7}  # effective dimensions (Table 3)
UNIVERSE_SLEEVES_PAPER = {
    "U1": (1, 29), "U2": (7, 8), "U3": (4, 20), "U4": (1, 13), "U5": (2, 8), "U6": (2, 8), "U7": (2, 5),
}  # median sleeve sizes (Table 3)
UNIVERSE_CHANGES_PAPER = {"U1": 8, "U2": 13, "U3": 8, "U4": 0, "U5": 8, "U6": 0, "U7": 15}  # sleeve-size change frequency, % (Table 3)
CRYPTO_TICKERS = {"BTC-USD": "X:BTCUSD", "ETH-USD": "X:ETHUSD"}  # Dataloader symbols of the crypto series (Massive X: prefix)
SEVEN_DAY_UNIVERSES = ["U7"]  # universes on a seven-day calendar with forward-filled ETF prices (Sec. 5.1)
PANEL_START = "2009-12-31"  # first date requested from the data provider, before every first return (Table A1)
PANEL_END = "2025-12-30"  # final return date of every universe (App. A)
ESTIMATION_WINDOW = 500  # observations per rolling covariance window (Sec. 5.1)
UPDATE_STEP = 21  # observations between target updates (Sec. 5.1)
VOL_SCREEN = 0.02  # annualized volatility below which an asset is excluded within a window (Sec. 5.1)
COV_DDOF = 1  # sample covariance denominator T - ddof (not specified in the paper)
TOP_SPLIT_RULE = "merge_height"  # top split rule of S = (merge height, midpoint) (Sec. 5.1)
N_JOBS = 4  # worker processes for the rolling-window allocation (runtime setting)

# ---------------------------------------------------------------- exp_5: budget diagnostics (Sec. 5.2)
EXP5_DENSE_GRID_N = 201  # points of the dense diagonal grid gamma in [0, 1] (Sec. 5.2)
EXP5_REFINE_TOL = 1e-10  # xtol of the bounded local minimization of the budget around the dense-grid minimum (procedure not specified)
EXP5_NONPOSITIVE_TOL = 0.0  # a budget z <= this value counts as nonpositive (Sec. 5.2)

# ---------------------------------------------------------------- exp_6: volatility comparisons (Sec. 5.3)
EXP6_NW_LAG = 8  # Newey-West (Bartlett) lag floor(4 (T/100)^(2/9)) quoted for the paired tests (Sec. 5.3)
EXP6_N_PARAMETER_VALUES = 11  # Bonferroni multiplier: number of grid parameter values (Sec. 5.3)
EXP6_N_UNIVERSES = 7  # across-universe Bonferroni multiplier (Sec. 5.3)
EXP6_STD_DDOF = 1  # ddof of the daily standard deviation used for annualized volatility (not specified in the paper)

# ---------------------------------------------------------------- exp_7: return, drawdown, leverage caps, turnover (Sec. 5.4-5.5)
EXP7_LEVERAGE_CAPS = [1.0, 1.5, "mvo", None]  # gross-leverage caps: 1.0, 1.5, minimum-variance level, none (Sec. 5.5, Table 7)
EXP7_COST_BP = 10.0  # one-way proportional trading cost in basis points (Sec. 5.5)
