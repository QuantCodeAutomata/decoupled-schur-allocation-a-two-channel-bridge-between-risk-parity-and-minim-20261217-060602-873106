"""Out-of-sample strategy returns, performance measures, paired tests, leverage caps and turnover (Sections 5.3-5.5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from src import config
from src.empirical import GAMMA_GRID, portfolio_returns

BENCHMARKS = ("hrp", "mvo", "lw", "ew", "lo")  # weight arrays stored per update by the rolling allocation


def retained_windows(res: dict, leaf: str) -> np.ndarray:
    """Windows whose eleven diagonal budgets are all positive (Section 5.2); all windows for the exponential leaf."""
    return (res[f"z_{leaf}"] > config.EXP5_NONPOSITIVE_TOL).all(axis=1)


def strategy_weights(res: dict, leaf: str) -> dict[str, np.ndarray]:
    """Per-update weights (updates x assets) of every strategy; keys are gamma values and benchmark names."""
    weights = {float(g): res[f"X_{leaf}"][:, k, :] for k, g in enumerate(GAMMA_GRID)}
    weights.update({name: res[name] for name in BENCHMARKS})
    return weights


def strategy_returns(
    returns: pd.DataFrame, res: dict, weights: dict[str, np.ndarray], retained: np.ndarray
) -> pd.DataFrame:
    """Daily out-of-sample returns R_t' x of each strategy with constant weights between updates.

    Rows belonging to windows that are not retained are dropped; the rows of retained windows are kept
    for every strategy so that all strategies are evaluated on the same dates.
    """
    positions = res["positions"]
    ends = np.append(positions[1:], len(returns))
    keep_rows = np.zeros(len(returns), dtype=bool)
    for k, (s, e) in enumerate(zip(positions, ends)):
        keep_rows[s:e] = retained[k]
    out = {}
    for name, W in weights.items():
        W = np.where(retained[:, None], W, 0.0)
        out[name] = portfolio_returns(returns, positions, W)
    frame = pd.DataFrame(out)
    return frame.loc[keep_rows[positions[0]:]]


def annualized_vol(r: pd.Series | np.ndarray) -> float:
    """sqrt(252) times the standard deviation of daily returns (Section 5.1)."""
    return float(np.sqrt(252.0) * np.std(np.asarray(r, dtype=float), ddof=config.EXP6_STD_DDOF))


def annualized_return(r: pd.Series | np.ndarray) -> float:
    """252 times the mean daily return (arithmetic convention; not specified in the paper)."""
    return float(252.0 * np.mean(np.asarray(r, dtype=float)))


def sharpe_ratio(r: pd.Series | np.ndarray) -> float:
    """Annualized return over annualized volatility, zero risk-free rate (not specified in the paper)."""
    return annualized_return(r) / annualized_vol(r)


def max_drawdown(r: pd.Series | np.ndarray) -> float:
    """Largest peak-to-trough decline of the cumulative simple-return wealth path (negative number)."""
    wealth = np.cumprod(1.0 + np.asarray(r, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1.0).min())


def newey_west_pvalue(candidate: pd.Series, reference: pd.Series, lag: int = config.EXP6_NW_LAG) -> float:
    """Two-sided p-value for mean(candidate^2 - reference^2) = 0 with Bartlett-weighted Newey-West standard errors."""
    d = (candidate.to_numpy() ** 2 - reference.to_numpy() ** 2)
    fit = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
    return float(2.0 * stats.norm.sf(abs(fit.tvalues[0])))


def bonferroni(p: float, m: int) -> float:
    """Bonferroni-adjusted p-value min(1, m p)."""
    return float(min(1.0, m * p))


def best_gamma(vols: dict[float, float]) -> float:
    """Retrospective argmin of volatility over the grid; ties go to the larger gamma."""
    lowest = min(vols.values())
    return max(g for g, v in vols.items() if v <= lowest + 1e-15)


def gross_leverage(W: np.ndarray) -> np.ndarray:
    """||x||_1 of each row."""
    return np.abs(W).sum(axis=1)


def cap_gross_leverage(W: np.ndarray, active: np.ndarray, cap: float | None) -> np.ndarray:
    """Blend each row towards equal weights over its active assets until ||x||_1 <= cap (Section 5.5).

    x_capped = lam x + (1 - lam)/n 1 with the largest lam in [0, 1] meeting the cap (bisection; the gross
    leverage is convex in lam and equals one at lam = 0).
    """
    if cap is None:
        return W.copy()
    out = np.empty_like(W)
    for k in range(W.shape[0]):
        x = W[k]
        ew = np.where(active[k], 1.0 / active[k].sum(), 0.0)
        if np.abs(x).sum() <= cap:
            out[k] = x
            continue
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if np.abs(mid * x + (1 - mid) * ew).sum() <= cap + 1e-12:
                lo = mid
            else:
                hi = mid
        out[k] = lo * x + (1 - lo) * ew
    return out


def annual_turnover_cost_bp(W: np.ndarray, cost_bp: float = config.EXP7_COST_BP) -> float:
    """Cost in basis points per year of rebalancing between consecutive targets (Section 5.5).

    Per update: sum over tickers of |change in target weight|; one-way cost ``cost_bp`` on traded notional;
    252/21 updates per year. Drift-related trading is ignored, as in the paper.
    """
    turnover = np.abs(np.diff(W, axis=0)).sum(axis=1)
    return float(cost_bp * turnover.mean() * 252.0 / config.UPDATE_STEP)


def universe_strategy_returns(returns: pd.DataFrame, res: dict, leaf: str) -> tuple[pd.DataFrame, dict, np.ndarray]:
    """Strategy return panel of one universe for one leaf rule, its per-update weights and retained-window mask.

    Columns are the eleven gamma values (floats) and the benchmark names in ``BENCHMARKS``.
    """
    retained = retained_windows(res, leaf)
    weights = strategy_weights(res, leaf)
    return strategy_returns(returns, res, weights, retained), weights, retained


def volatility_table(rets: pd.DataFrame) -> dict[float, float]:
    """Annualized volatility at each diagonal grid point."""
    return {float(g): annualized_vol(rets[float(g)]) for g in GAMMA_GRID}


def best_vs_endpoints(rets: pd.DataFrame) -> dict:
    """Retrospectively best grid point and its comparison with HRP (gamma = 0) and minimum variance (gamma = 1).

    Percentage differences are relative to the endpoint volatility; p-values are Newey-West paired tests on
    squared daily returns with the Bonferroni multiplier for the grid (Section 5.3). The test against
    minimum variance is reported only for an interior optimum.
    """
    vols = volatility_table(rets)
    g = best_gamma(vols)
    hrp, mvo = vols[0.0], vols[1.0]
    out = {"best_gamma": g, "vol_hrp": hrp, "vol_best": vols[g], "vol_mvo": mvo,
           "vs_hrp_pct": 100.0 * (vols[g] / hrp - 1.0), "vs_mvo_pct": 100.0 * (vols[g] / mvo - 1.0)}
    out["p_vs_hrp"] = bonferroni(newey_west_pvalue(rets[g], rets[0.0]), config.EXP6_N_PARAMETER_VALUES) if g > 0 else np.nan
    out["p_vs_mvo"] = bonferroni(newey_west_pvalue(rets[g], rets[1.0]), config.EXP6_N_PARAMETER_VALUES) if g < 1 else np.nan
    return out
