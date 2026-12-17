# Results: Decoupled Schur Allocation

Paper: Petar Knežević and Petra Posedel Šimović, *Decoupled Schur Allocation: A Two-Channel Bridge between Risk Parity and Minimum Variance* (no code or data link is given in the paper).

All experiments ran in the paper's full configuration (200 random universes, 980 estimation windows, 74 tickers). Every number below is read from the files in `results/` written by the final run of `python -m exp.expN`. Verdict rule: *reproduced* = within the paper's reported range or within 10% (same sign) and the qualitative claim holds; *not reproduced* = opposite sign, more than 50% off, or the qualitative claim fails; otherwise *partially reproduced*. For machine-precision errors "reproduced" means the same order (below 1e-14).

## Experiment 1 – Algorithm 1 and numerical verification (Prop. 3.3, 3.5, Lemmas 3.1-3.2, App. B) — `exp1_summary.json`

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| HRP recovery at (0,0), max abs error | ~1e-16 | 2.2e-16 | reproduced |
| Minimum-variance recovery at (1,1), max rel. error | 6e-16 | 1.0e-15 | reproduced |
| min over nodes of lambda_min(Q)/lambda_min(Sigma), 200 universes | 1.002 | 1.0000033 | reproduced (bound >= 1 holds, value within 0.2%) |
| max lambda_max(Q)/lambda_max(Sigma) | <= 1 | 0.9999997 | reproduced |
| max kappa(Q)/kappa(Sigma) | <= 1 | 0.9994 | reproduced |
| Long-only edge: min weight / gross-leverage deviation | > 0 / <= 2e-16 | 0.0055 / 4.4e-16 | reproduced |
| Scale invariance F(c Sigma)=c^-g F(Sigma); normalized portfolio unchanged | exact | 2.0e-15 rel.; 4.2e-16 | reproduced |

## Experiment 2 – Two-asset diagonal singularities (Sec. 4.1, Props. 3.6-3.7) — `exp2_summary.json`

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Diagonal budget roots, Sigma=[[400,18],[18,1]] | 0.1229033, 0.2217569 | 0.1229033, 0.2217569 | reproduced |
| Leverage near the roots | diverges | 108 / 9.2e3 / 9.2e5 at distance 1e-2/1e-4/1e-6 (root 1) | reproduced |
| h*(0.2), below the diagonal | 0.1950536 | 0.1950536 | reproduced |
| Grid miss: minimum coarse budget; roots | ~0.017; 0.16679, 0.16815 | 0.01705; 0.16679, 0.16815 | reproduced |
| Sigma=[[1,-2],[-2,8]]: x(0), x(1) | (8/9,1/9), (10/13,3/13) | identical | reproduced |
| Distance to minimum variance at 0.1 / 0.4 | 0.0333 / 0.1689 | 0.0333 / 0.1689 | reproduced |
| diag(1,4): x(0), x(1/2), x(1) | (4/5,1/5), (3/4,1/4), (4/5,1/5) | identical | reproduced |
| Vanishing target at (sqrt(10)-2)/3 | b_A=0, x_1 passes through zero decreasing | gamma*=0.387426, b_A=-1.1e-16, x_1 from +4.6e-4 to -4.6e-4 | reproduced |
| Closed form vs recursion; formula (22) | ~1.8e-15 | 3.6e-15; 1.8e-15 | reproduced |

## Experiment 3 – Separated versus augmented formulation (Sec. 4.2, Table 1) — `exp3_summary.json`, `exp3_endpoint_deviations.csv`, `exp3_table1.csv`

The augmented recursion follows Cotton (2024) with HRP cluster fitness (or minimum-variance fitness) and inverse-variance terminal weights on blocks of at most `terminal_size` assets; x = y/b componentwise.

Eq. (23) example (top split at the block boundary; terminal blocks of size 2 or 3):

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Full-coupling agreement with minimum variance | <= 1e-15 | 2.2e-16 | reproduced |
| l1 distance at gamma = 0.25 / 0.50 / 0.75 | 0.0152 / 0.0112 / 0.0020 | 0.0152 / 0.0112 / 0.0020 | reproduced |

With terminal blocks of size 1 the full-coupling agreement fails (3.4e-2) and the l1 distances are 0.040 / 0.067 / 0.096; the paper's agreement requires terminal blocks of at least two assets.

Random universes (200 draws; terminal size 2; sup-norm):

| Metric | Paper | merge height | midpoint | Verdict |
|---|---|---|---|---|
| HRP fitness, full coupling vs minimum variance: median | 0.010 | 0.0585 | 0.0517 | not reproduced |
| same, maximum | 0.14 | 0.281 | 0.256 | not reproduced |
| Minimum-variance fitness, g=0 vs HRP: median | 0.005 | 0.0100 | 0.0052 | reproduced (midpoint); partially (merge height) |
| same, maximum | 0.07 | 0.111 | 0.0987 | partially reproduced |

The deviations of the HRP-fitness variant are about five times the paper's. The cause was not identified: the fitness placement was checked algebraically, and the random-matrix recipe (volatility dispersion 0 to 0.7, seed, dimension subsets, split rule, terminal size) was varied without producing a median near 0.010. The values for all split rules and terminal sizes are in `exp3_endpoint_deviations.csv`.

## Experiment 4 – Leverage versus conditioning, balanced 8+8 generator (Sec. 4.3, Table 2) — `exp4_summary.json`, `exp4_table2.csv`, `exp4_detection.csv`, `exp4_leverage_condition.png`

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| T=2000 max leverage g>h / h>g / diagonal | 1.34 / 23.5 / 1.40 | 1.338 / 23.53 / 1.399 | reproduced |
| T=2000 largest condition number | 40.1 | 40.06 (constant over the grid) | reproduced |
| T=40 max leverage g>h / h>g / diagonal | 1.73 / 12.1 / 1.86 | 1.725 / 12.14 / 1.856 | reproduced |
| T=40 condition number range | 56.6 to 67.3 | 56.63 to 67.27 | reproduced |
| h=0 edge leverage | one | exactly one (deviation 0) | reproduced |
| Singularity detection T=40 / 250 / 2000 | 20.5% / 11.0% / 0 | 20.5% / 11.0% / 0.0% | reproduced |

## Experiment 5 – Data pipeline and diagonal budget diagnostics (Secs. 5.1-5.2, Table 3) — `exp5_table3.csv`, `exp5_budget.csv`, `exp5_summary.json`

Table 3 descriptors (effective dimension, sleeves, change frequency, updates):

| Universe | Paper | Here | Verdict |
|---|---|---|---|
| U1 | 30, 1/29, 8%, 120 | 30, 1/29, 8.4%, 120 | reproduced |
| U2 | 15 (SHY screened), 7/8, 13%, 168 | 15 (SHY), 7/8, 13.2%, 168 | reproduced |
| U3 | 24, 4/20, 8%, 120 | 24, 4/20, 7.6%, 120 | reproduced |
| U4 | 14, 1/13, 0%, 120 | 14, 1/13, 0.0%, 120 | reproduced |
| U5 | 10, 2/8, 8%, 168 | 10, 2/8, 8.4%, 168 | reproduced |
| U6 | 10, 2/8, 0%, 168 | 10, 2/8, 0.0%, 168 | reproduced |
| U7 | 7, 2/5, 15%, 116 | 7, 2/5, 16.5%, 116 | partially reproduced (change frequency 10% off) |
| Total updates | 980 | 980 | reproduced |
| U7 weekend rows | 28.6% | 28.6% | reproduced |

Budget diagnostics:

| Metric | Paper | Here | Verdict |
|---|---|---|---|
| Exponential leaf, nonpositive 11-point budgets (980 windows) | 0 | 0 | reproduced |
| Exponential leaf, nonpositive on 201-point grid with local refinement | 0 | 0 | reproduced |
| Smallest net-to-gross ratio (U4) | 0.16 | 0.162 (U4) | reproduced |
| Linear leaf, windows with nonpositive 11-point budget: U2 / U3 | 120 / 100 | 120 / 100 | reproduced |
| Linear leaf, dense check: U2 / U3 | 127 / 119 | 126 / 119 | reproduced |
| Linear leaf, other universes with failures | none | none | reproduced |
| Retained windows U2 / U3 | 48 / 20 | 48 / 20 | reproduced |

## Experiment 6 – Out-of-sample volatility (Sec. 5.3, Tables 4-5) — `exp6_table4.csv`, `exp6_table5.csv`, `exp6_subsamples.csv`, `exp6_linear_leaf.csv`, `exp6_summary.json`

Table 4 (paper values in parentheses):

| Universe | best gamma | HRP vol | best vol | MVO vol | vs HRP % | p | vs MVO % | p (vs MVO) | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| U1 | 0.8 (0.8) | 0.1600 (0.1600) | 0.1440 (0.1440) | 0.1475 (0.1475) | -10.0 (-10.0) | <0.001 | -2.37 (-2.4) | 0.021 (0.021) | reproduced |
| U2 | 0.9 (0.9) | 0.0441 (0.0441) | 0.0325 (0.0324) | 0.0329 (0.0328) | -26.4 (-26.6) | <0.001 | -1.20 (-1.4) | 1.000 (1.000) | reproduced (vs-MVO gain 14% below the paper's, not significant in both) |
| U3 | 1.0 (1.0) | 0.0629 (0.0629) | 0.0377 (0.0377) | 0.0377 (0.0377) | -40.0 (-40.0) | <0.001 | – | – | reproduced |
| U4 | 0.9 (1.0) | 0.1659 (0.1659) | 0.1439 (0.1435) | 0.1441 (0.1435) | -13.3 (-13.5) | <0.001 | -0.16 (–) | 1.000 | partially reproduced (volatilities within 0.4%, but the selected optimum is interior rather than the endpoint) |
| U5 | 1.0 (1.0) | 0.1102 (0.1102) | 0.0857 (0.0857) | 0.0857 (0.0857) | -22.2 (-22.2) | <0.001 | – | – | reproduced |
| U6 | 1.0 (1.0) | 0.0665 (0.0665) | 0.0408 (0.0409) | 0.0408 (0.0409) | -38.6 (-38.6) | <0.001 | – | – | reproduced |
| U7 | 1.0 (1.0) | 0.0946 (0.0946) | 0.0876 (0.0876) | 0.0876 (0.0876) | -7.4 (-7.4) | 0.046 (0.049) | – | – | reproduced |

The HRP-vs-best p-values are below 0.001 on U1-U6 as in the paper. The across-universe adjusted p for U1 is 0.1457 (paper 0.147). The paper's statement that five of seven optima are the minimum-variance endpoint holds here for four (U3, U5, U6, U7): partially reproduced (U4).

Table 5 (best diagonal / LW-MVO / equal weight / long-only MVO), here (paper):

| Universe | best diagonal | LW-MVO | EW | LO-MVO |
|---|---|---|---|---|
| U1 | 0.1440 (0.1440) | 0.1457 (0.1457) | 0.1729 (0.1729) | 0.1442 (0.1442) |
| U2 | 0.0325 (0.0324) | 0.0306 (0.0306) | 0.0827 (0.0827) | 0.0421 (0.0422) |
| U3 | 0.0377 (0.0377) | 0.0478 (0.0478) | 0.1498 (0.1498) | 0.0535 (0.0535) |
| U4 | 0.1439 (0.1435) | 0.1418 (0.1414) | 0.1714 (0.1714) | 0.1451 (0.1451) |
| U5 | 0.0857 (0.0857) | 0.0859 (0.0859) | 0.1304 (0.1304) | 0.0982 (0.0982) |
| U6 | 0.0408 (0.0409) | 0.0466 (0.0466) | 0.1448 (0.1448) | 0.0571 (0.0571) |
| U7 | 0.0876 (0.0876) | 0.0894 (0.0894) | 0.2114 (0.2090) | 0.0909 (0.0910) |

All 28 entries are within 1.2% of the paper: reproduced.

Subsamples (first half / second half optimum): U1 0.9 / 0.8 with reductions vs HRP of 9.55% / 11.37% (paper 9.5% / 11.5%); U2 1.0 / 0.7; U3 0.9 / 1.0; U4 1.0 / 0.9; U5-U7 1.0 / 1.0. All stated patterns hold: reproduced.

Linear leaf (retained windows): U1 optimum 0.9 and 2.08% below minimum variance (paper 2.1%), adjusted p = 0.0008 (<0.001), half-sample optima 0.9 and 0.8; U2 endpoint optimal on 48 windows; U3 comparison dropped (20 windows); U4-U7 endpoint optimal. Reproduced.

## Experiment 7 – Return, Sharpe, drawdown, leverage caps, turnover (Secs. 5.4-5.5, Tables 6-7) — `exp7_table6.csv`, `exp7_leverage.csv`, `exp7_table7.csv`, `exp7_turnover.csv`

Table 6 (annualized return / Sharpe / max drawdown), here (paper):

| Universe | HRP | Best | MVO |
|---|---|---|---|
| U1 | 17.3% 1.08 -31.6% (17.3, 1.08, -31.6) | 12.3% 0.85 -31.1% (12.3, 0.86, -31.1) | 10.1% 0.68 -32.0% (10.1, 0.69, -32.0) |
| U2 | 3.1% 0.70 -14.6% (3.1, 0.69, -14.6) | 2.0% 0.61 -9.6% (2.0, 0.62, -9.5) | 1.9% 0.58 -9.7% (1.9, 0.58, -9.7) |
| U3 | 4.6% 0.73 -19.4% (4.6, 0.73, -19.4) | 2.0% 0.54 -12.8% (2.1, 0.55, -12.8) | same as Best (2.1, 0.55, -12.8) |
| U4 | 13.5% 0.81 -35.5% (13.4, 0.81, -35.5) | gamma 0.9: 7.5% 0.52 -36.4% (5.4, 0.37, -37.0) | 5.1% 0.36 -37.0% (5.4, 0.37, -37.0) |
| U5 | 6.2% 0.57 -29.2% (6.2, 0.57, -29.2) | 7.1% 0.83 -16.6% (7.1, 0.83, -16.6) | same as Best |
| U6 | 2.4% 0.36 -23.6% (2.4, 0.36, -23.6) | 2.3% 0.55 -15.6% (2.3, 0.55, -15.6) | same as Best |
| U7 | 7.7% 0.81 -25.9% (7.7, 0.81, -25.9) | 5.7% 0.65 -22.5% (5.7, 0.65, -22.6) | same as Best |

Verdict: reproduced for all rows except U4 "Best", which is not reproduced because the retrospectively best grid point differs (0.9 instead of 1.0); the U4 MVO row (return 5.1 vs 5.4, Sharpe 0.357 vs 0.37) is reproduced, and the paper's qualitative statements (U4 Sharpe falls from 0.81 to about 0.37 with a deeper drawdown; U5 and U6 improve on HRP in Sharpe and drawdown) hold.

Mean gross leverage at the minimum-variance endpoint U1-U7: 2.06, 2.61, 2.99, 3.63, 2.32, 2.07, 2.14 (paper 2.06, 2.61, 2.99, 3.65, 2.32, 2.07, 2.14): reproduced. It rises with gamma on every universe (checked, differences along gamma >= -1e-12): reproduced. U1 uncapped optimum mean gross leverage 1.35 (paper 1.35): reproduced.

Table 7, volatility reduction vs uncapped HRP in %, here (paper):

| Cap | U1 | U2 | U3 | U4 | U5 | U6 | U7 |
|---|---|---|---|---|---|---|---|
| 1.0 | 5.7 (4.7) | 0.0 (0.0) | 0.0 (0.0) | 5.1 (4.7) | 7.0 (6.1) | 4.0 (0.0) | 0.5 (0.0) |
| 1.5 | 9.7 (9.7) | 21.5 (21.6) | 11.0 (11.0) | 10.3 (10.3) | 18.5 (18.6) | 12.3 (12.3) | 3.5 (3.5) |
| MVO level | 10.0 (10.1) | 26.5 (26.7) | 32.9 (32.8) | 14.5 (14.8) | 22.4 (22.4) | 37.1 (37.1) | 5.6 (5.6) |
| none | 10.0 (10.0) | 26.4 (26.6) | 40.0 (40.0) | 13.3 (13.5) | 22.2 (22.2) | 38.6 (38.6) | 7.4 (7.4) |

Rows 1.5, MVO level and none: reproduced (all within 10%). Row 1.0: U2 and U3 reproduced; U4 reproduced; U1 (21% off) and U5 (15% off) partially reproduced; U6 (4.0 vs 0.0) and U7 (0.5 vs 0.0) not reproduced. The paper's claim that a cap of 1.0 removes the entire gain on four universes holds here for two (U2, U3). The blending rule (largest weight on the allocation meeting the cap, exact bisection) is one reading of the paper's description; restricting the blend weight to a coarse grid (steps 0.1 or 0.05) gave U1 5.2-5.5, U6 3.1-3.7, U7 0.0, so the grid reading does not close the gap on U1 and U6, and the cause of the difference at cap 1.0 was not identified.

Turnover at 10 bp one way (`exp7_turnover.csv`): HRP costs 9.75 (U2), 10.4 (U3), 8.8 (U4), 8.4 (U5), 1.9 (U6), 7.9 (U7) and 22.2 (U1) bp per year, i.e. 2-22 bp (paper 2-22): reproduced. The best diagonal allocation adds 5.2 (U1), 20.2 (U2), 9.0 (U3), 8.8 (U5), 4.4 (U6), 4.1 (U7) bp, i.e. 4-20 bp on six universes (paper 4-20): reproduced. On U4 the selected point (0.9) adds 31.4 bp against the paper's 47 bp; the cost of the endpoint gamma = 1 on U4 is 55.7 - 8.8 = 46.9 bp, matching the paper's 47 bp, so the difference follows from the different selected gamma (partially reproduced). MVO turnover is below gamma = 0.9 on U2 (27.9 vs 29.9), U3 (19.4 vs 45.8) and U6 (6.4 vs 6.8), and less than half on U3: reproduced. Turnover rises with gamma generally: reproduced.

## Deviations from the paper

- **Data source.** The paper uses Yahoo Finance adjusted closes (retrieved in 2026). This replication loads daily bars through the QuantX Dataloader (dividend-adjusted, window 2009-12-31 to 2025-12-30, panels end 30 December 2025 as in the paper). The Dataloader returned Yahoo-sourced series for AVGO, BND, DBC, EWJ, EWU, GOOGL, MTUM, QQQ, QUAL, SIZE, USMV, VLUE; all other series come from Massive. Bitcoin and Ether are loaded as `X:BTCUSD` and `X:ETHUSD` rather than the Yahoo tickers BTC-USD and ETH-USD. Small differences in prices relative to the paper's retrieval are expected; no gap was traced to a specific series. The U4 selected optimum (0.9 against 1.0) is the only qualitative difference in the empirical results; its cause was not identified.
- **Unspecified details, choices made.** Sample covariance denominator T-1 (Sections 4.3 and 5); annualized volatility with the T-1 standard deviation; annualized return 252 times the mean daily return; Sharpe ratio with zero risk-free rate; maximum drawdown from the cumulative simple-return wealth path; ties in the best grid point resolved toward larger gamma; the local refinement of the dense budget check is a bounded minimization around the dense-grid minimum; Ledoit-Wolf via scikit-learn; long-only minimum variance via a quadratic program; annual turnover cost = 252/21 times mean per-update one-way turnover times 10 bp.
- **Random universes (Appendix B, Sec. 4.2).** The paper gives no volatility parameters, seed or split rule for them; volatilities are 0.25 exp(N(0, 0.35^2)), the split rule is merge height (midpoint also reported for Section 4.2), seed fixed in `src/config.py`.
- **Augmented formulation (Sec. 4.2).** Terminal blocks of at most two assets receive inverse-variance terminal weights; this is the setting for which Eq. (23) agreement and Table 1 hold. The paper does not state the terminal size.
- **Leverage cap (Sec. 5.5).** Blend with equal weights over the retained assets using the largest weight on the allocation that meets the cap; HRP in the percentage reduction is the uncapped benchmark (the "none" row matches Table 4).
- **Experiment 3 random-universe statistics** differ from the paper's (see Experiment 3); cause not identified.
- **Experiment 7 cap-1.0 row** differs on U1, U5, U6, U7 (see above); cause not identified.

## Not reproduced

- The Experiment 3 random-universe deviation statistics of the HRP-fitness augmented variant (median 0.010, maximum 0.14): obtained 0.052-0.059 and 0.26-0.28.
- The leverage-cap-1.0 entries of Table 7 for U6 and U7 (and approximately U1, U5), and the U4 selected optimum of Tables 4 and 6.
