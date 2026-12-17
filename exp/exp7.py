"""Experiment 7: return, Sharpe ratio, drawdown, leverage caps and turnover costs (Sections 5.4-5.5)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from data.data_loader import load_universe_returns
from src import config
from src.empirical import GAMMA_GRID, portfolio_returns, run_universe_cached
from src.evaluation import (
    annual_turnover_cost_bp, annualized_return, annualized_vol, best_gamma, cap_gross_leverage, gross_leverage,
    max_drawdown, sharpe_ratio, universe_strategy_returns, volatility_table,
)


def performance(r: pd.Series) -> dict:
    """Table 6 measures of one return series."""
    return {"ann_return": annualized_return(r), "sharpe": sharpe_ratio(r), "max_drawdown": max_drawdown(r)}


def capped_best(returns: pd.DataFrame, res: dict, weights: dict, retained: np.ndarray, cap: float | None) -> dict:
    """Best diagonal grid point when every period's allocation is blended towards equal weights to meet ``cap``."""
    active = res["keep"].astype(bool)
    capped = {float(g): cap_gross_leverage(weights[float(g)], active, cap) for g in GAMMA_GRID}
    rets = {g: portfolio_returns(returns, res["positions"], np.where(retained[:, None], W, 0.0)) for g, W in capped.items()}
    keep_rows = np.zeros(len(returns), dtype=bool)
    ends = np.append(res["positions"][1:], len(returns))
    for k, (s, e) in enumerate(zip(res["positions"], ends)):
        keep_rows[s:e] = retained[k]
    frame = pd.DataFrame(rets).loc[keep_rows[res["positions"][0]:]]
    vols = volatility_table(frame)
    g = best_gamma(vols)
    return {"best_gamma": g, "vol_best": vols[g], "mean_gross_leverage_best": float(gross_leverage(capped[g]).mean())}


def main() -> None:
    """Compute Table 6, mean gross leverage, Table 7 and turnover costs for all universes."""
    panels, _ = load_universe_returns()
    t6, lev, t7, turn = [], [], [], []
    for code, returns in panels.items():
        res = run_universe_cached(code, returns)
        rets, weights, retained = universe_strategy_returns(returns, res, "exp")
        vols = volatility_table(rets)
        g_best = best_gamma(vols)
        for label, col in (("HRP", 0.0), ("Best", g_best), ("MVO", 1.0)):
            t6.append({"universe": code, "strategy": label, "gamma": col, **performance(rets[col])})
        lev.append({"universe": code, **{f"gamma_{g:.1f}": float(gross_leverage(weights[float(g)]).mean()) for g in GAMMA_GRID}})
        mvo_level = float(gross_leverage(weights[1.0]).mean())
        for cap in config.EXP7_LEVERAGE_CAPS:
            cap_value = mvo_level if cap == "mvo" else cap
            cb = capped_best(returns, res, weights, retained, cap_value)
            t7.append({"universe": code, "cap": str(cap), "cap_value": cap_value, **cb,
                       "vol_reduction_vs_hrp_pct": 100.0 * (1.0 - cb["vol_best"] / vols[0.0])})
        cost = {g: annual_turnover_cost_bp(weights[float(g)]) for g in GAMMA_GRID}
        turn.append({"universe": code, "best_gamma": g_best, "hrp_cost_bp": cost[0.0],
                     "best_incremental_cost_bp": cost[g_best] - cost[0.0],
                     "mvo_cost_bp": cost[1.0], "gamma_0.9_cost_bp": cost[0.9],
                     **{f"cost_bp_gamma_{g:.1f}": c for g, c in cost.items()}})

    out = config.RESULTS_DIR
    os.makedirs(out, exist_ok=True)
    tables = {"exp7_table6": t6, "exp7_leverage": lev, "exp7_table7": t7, "exp7_turnover": turn}
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, "exp7_summary.json"), "w") as f:
        json.dump(tables, f, indent=2, default=float)
    for name, rows in tables.items():
        print(name)
        print(pd.DataFrame(rows).to_string())


if __name__ == "__main__":
    main()
