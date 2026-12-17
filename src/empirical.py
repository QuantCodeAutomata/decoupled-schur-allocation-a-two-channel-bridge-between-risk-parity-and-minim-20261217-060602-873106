"""Rolling-window estimation and allocation on the empirical universes (paper Section 5.1-5.2)."""

from __future__ import annotations

import hashlib
import os
import tempfile
from multiprocessing import Pool

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.covariance import LedoitWolf

from src import config
from src.schur import (
    LEAF_EXPONENTIAL,
    LEAF_LINEAR,
    Node,
    cluster_order_and_tree,
    dsa_portfolio,
    hrp_on_tree,
)

GAMMA_GRID = np.round(np.linspace(0.0, 1.0, 11), 10)  # diagonal grid gamma = 0, 0.1, ..., 1 (Section 5.3)
LEAVES = (LEAF_EXPONENTIAL, LEAF_LINEAR)
CACHE_DIR = os.path.join(tempfile.gettempdir(), "dsa_windows_cache")


def update_positions(n_obs: int) -> np.ndarray:
    """Row positions of the allocation updates: 500, 521, ... (Section 5.1).

    Weights at position i use returns [i - 500, i) and are held for rows i, ..., i + 20.
    """
    return np.arange(config.ESTIMATION_WINDOW, n_obs, config.UPDATE_STEP)


def screen_assets(window: np.ndarray) -> np.ndarray:
    """Boolean mask of assets whose annualized volatility (sqrt(252)) is at least 2% (Section 5.1)."""
    vol = window.std(axis=0, ddof=config.COV_DDOF) * np.sqrt(252.0)
    return vol >= config.VOL_SCREEN


def unit_mean_variance_covariance(window: np.ndarray) -> np.ndarray:
    """Sample covariance divided by its average variance (Section 5.1)."""
    cov = np.cov(window, rowvar=False, ddof=config.COV_DDOF)
    return cov / np.mean(np.diag(cov))


def minimum_variance(cov: np.ndarray) -> np.ndarray:
    """Unconstrained minimum-variance portfolio Sigma^{-1} 1 / (1' Sigma^{-1} 1)."""
    x = np.linalg.solve(cov, np.ones(cov.shape[0]))
    return x / x.sum()


def long_only_minimum_variance(cov: np.ndarray) -> np.ndarray:
    """Long-only minimum variance: min w'Sigma w, 1'w = 1, w >= 0 (quadratic program, Clarabel)."""
    n = cov.shape[0]
    w = cp.Variable(n)
    chol = np.linalg.cholesky(cov + 1e-12 * np.eye(n))
    problem = cp.Problem(cp.Minimize(cp.sum_squares(chol.T @ w)), [cp.sum(w) == 1, w >= 0])
    problem.solve(solver=cp.CLARABEL)
    if w.value is None:
        raise RuntimeError("long-only minimum variance did not solve")
    x = np.clip(w.value, 0.0, None)
    return x / x.sum()


def ledoit_wolf_minimum_variance(window: np.ndarray) -> np.ndarray:
    """Minimum variance on the Ledoit-Wolf shrinkage covariance (scikit-learn LedoitWolf)."""
    return minimum_variance(LedoitWolf().fit(window).covariance_)


def net_to_gross(cov: np.ndarray, gamma: float, tree: Node | None, leaf: str) -> float:
    """Budget z over gross exposure ||w||_1 on the diagonal g = h = gamma (Section 5.2)."""
    w, z = dsa_portfolio(cov, gamma, gamma, tree, leaf)
    return z / np.abs(w).sum()


def dense_budget_check(cov: np.ndarray, tree: Node | None, leaf: str) -> dict[str, float]:
    """201-point diagonal grid with bounded local refinement at the minimum (Section 5.2).

    Returns the smallest net-to-gross ratio found; the refinement procedure is not specified in the paper.
    """
    grid = np.linspace(0.0, 1.0, config.EXP5_DENSE_GRID_N)
    ratios = np.array([net_to_gross(cov, g, tree, leaf) for g in grid])
    k = int(np.argmin(ratios))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    res = minimize_scalar(
        lambda g: net_to_gross(cov, g, tree, leaf), bounds=(lo, hi), method="bounded",
        options={"xatol": config.EXP5_REFINE_TOL},
    )
    best = min(float(ratios[k]), float(res.fun))
    return {"min_ratio": best, "min_ratio_grid": float(ratios[k])}


def allocate_window(args: tuple[np.ndarray, bool]) -> dict:
    """All allocations of one estimation window.

    ``args`` is (window returns of shape (500, n_assets), dense_check). Weights are returned on the full
    asset vector (zero for screened-out assets).
    """
    window, dense_check = args
    n_total = window.shape[1]
    keep = screen_assets(window)
    sub = window[:, keep]
    cov = unit_mean_variance_covariance(sub)
    order, tree = cluster_order_and_tree(cov, config.TOP_SPLIT_RULE)
    cov_o = cov[np.ix_(order, order)]
    n = cov.shape[0]
    out: dict = {"keep": keep, "sleeves": (tree.p, n - tree.p) if tree is not None else (n, 0)}

    def full(x_ordered: np.ndarray) -> np.ndarray:
        x = np.zeros(n_total)
        idx = np.flatnonzero(keep)[order]
        x[idx] = x_ordered
        return x

    for leaf in LEAVES:
        X = np.full((len(GAMMA_GRID), n_total), np.nan)
        z = np.zeros(len(GAMMA_GRID))
        gross = np.zeros(len(GAMMA_GRID))
        for k, g in enumerate(GAMMA_GRID):
            w, zk = dsa_portfolio(cov_o, g, g, tree, leaf)
            z[k], gross[k] = zk, np.abs(w).sum()
            if zk > config.EXP5_NONPOSITIVE_TOL:
                X[k] = full(w / zk)
        out[f"X_{leaf}"], out[f"z_{leaf}"], out[f"gross_{leaf}"] = X, z, gross
        if dense_check:
            dense = dense_budget_check(cov_o, tree, leaf)
            out[f"dense_min_ratio_{leaf}"] = dense["min_ratio"]
    out["hrp"] = full(hrp_on_tree(cov_o, tree))
    out["mvo"] = full(minimum_variance(cov_o))
    out["lw"] = np.zeros(n_total)
    out["lw"][keep] = ledoit_wolf_minimum_variance(sub)
    out["ew"] = np.zeros(n_total)
    out["ew"][keep] = 1.0 / n
    out["lo"] = np.zeros(n_total)
    out["lo"][keep] = long_only_minimum_variance(cov)
    return out


def run_universe(returns: pd.DataFrame, dense_check: bool = True, n_jobs: int | None = None) -> dict:
    """Allocate every rolling window of one universe; returns arrays stacked over updates."""
    values = returns.to_numpy(dtype=float)
    positions = update_positions(len(values))
    jobs = [(values[i - config.ESTIMATION_WINDOW:i], dense_check) for i in positions]
    with Pool(n_jobs or config.N_JOBS) as pool:
        results = pool.map(allocate_window, jobs, chunksize=4)
    stacked: dict = {"positions": positions, "dates": returns.index[positions].to_numpy()}
    for key in results[0]:
        if key == "sleeves":
            stacked[key] = np.array([r[key] for r in results])
        else:
            stacked[key] = np.stack([np.asarray(r[key]) for r in results])
    return stacked


def run_universe_cached(code: str, returns: pd.DataFrame) -> dict:
    """``run_universe`` with an on-disk cache outside the repository, keyed by the panel contents."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cfg = f"{config.ESTIMATION_WINDOW}{config.UPDATE_STEP}{config.VOL_SCREEN}{config.COV_DDOF}{config.TOP_SPLIT_RULE}"
    key = hashlib.sha256(returns.to_numpy().tobytes() + cfg.encode()).hexdigest()[:16]
    path = os.path.join(CACHE_DIR, f"{code}_{key}.npz")
    if os.path.exists(path):
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    stacked = run_universe(returns)
    np.savez(path, **stacked)
    return stacked


def portfolio_returns(returns: pd.DataFrame, positions: np.ndarray, weights: np.ndarray) -> pd.Series:
    """Out-of-sample daily returns R_t' x with constant weights between updates (Section 5.1).

    ``weights`` has one row per update; row k applies to rows positions[k] ... positions[k+1] - 1.
    """
    values = returns.to_numpy(dtype=float)
    ends = np.append(positions[1:], len(values))
    out = np.full(len(values), np.nan)
    for k, (s, e) in enumerate(zip(positions, ends)):
        out[s:e] = values[s:e] @ weights[k]
    return pd.Series(out[positions[0]:], index=returns.index[positions[0]:])
