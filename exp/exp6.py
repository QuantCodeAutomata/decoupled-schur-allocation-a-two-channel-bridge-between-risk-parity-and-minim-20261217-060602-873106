"""Experiment 6: out-of-sample volatility of the diagonal family versus HRP, MVO and benchmarks (Section 5.3)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from data.data_loader import load_universe_returns
from src import config
from src.empirical import GAMMA_GRID, run_universe_cached
from src.evaluation import (
    annualized_vol, best_gamma, best_vs_endpoints, bonferroni, universe_strategy_returns, volatility_table,
)

MIN_LINEAR_WINDOWS = 30  # linear-leaf comparison is dropped when fewer windows are retained (U3 keeps 20; Sec. 5.3)


def subsample_selection(rets: pd.DataFrame) -> list[dict]:
    """Retrospective optimum and reduction versus HRP on each half of the evaluation sample."""
    half = len(rets) // 2
    rows = []
    for name, part in (("first_half", rets.iloc[:half]), ("second_half", rets.iloc[half:])):
        vols = volatility_table(part)
        g = best_gamma(vols)
        rows.append({"subsample": name, "best_gamma": g, "vs_hrp_pct": 100.0 * (vols[g] / vols[0.0] - 1.0)})
    return rows


def benchmark_row(rets: pd.DataFrame, best: float) -> dict:
    """Table 5 volatilities."""
    return {"best_diagonal": annualized_vol(rets[best]), "lw_mvo": annualized_vol(rets["lw"]),
            "equal_weight": annualized_vol(rets["ew"]), "long_only_mvo": annualized_vol(rets["lo"])}


def main() -> None:
    """Run Tables 4-5, subsample stability and the linear-leaf variant for all universes."""
    panels, _ = load_universe_returns()
    t4, t5, subs, lin = [], [], [], []
    for code, returns in panels.items():
        res = run_universe_cached(code, returns)
        rets, _, _ = universe_strategy_returns(returns, res, "exp")
        stats = best_vs_endpoints(rets)
        stats["p_vs_mvo_across_universes"] = (
            bonferroni(stats["p_vs_mvo"] / config.EXP6_N_PARAMETER_VALUES, config.EXP6_N_PARAMETER_VALUES * config.EXP6_N_UNIVERSES)
            if not np.isnan(stats["p_vs_mvo"]) else np.nan)
        stats["eval_days"] = len(rets)
        t4.append({"universe": code, **stats})
        t5.append({"universe": code, **benchmark_row(rets, stats["best_gamma"])})
        subs += [{"universe": code, **r} for r in subsample_selection(rets)]

        rets_l, _, retained = universe_strategy_returns(returns, res, "linear")
        row = {"universe": code, "windows_retained": int(retained.sum())}
        if retained.sum() >= MIN_LINEAR_WINDOWS:
            row.update(best_vs_endpoints(rets_l))
            row["subsample_optima"] = [r["best_gamma"] for r in subsample_selection(rets_l)]
        lin.append(row)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    out = config.RESULTS_DIR
    pd.DataFrame(t4).to_csv(os.path.join(out, "exp6_table4.csv"), index=False)
    pd.DataFrame(t5).to_csv(os.path.join(out, "exp6_table5.csv"), index=False)
    pd.DataFrame(subs).to_csv(os.path.join(out, "exp6_subsamples.csv"), index=False)
    pd.DataFrame(lin).to_csv(os.path.join(out, "exp6_linear_leaf.csv"), index=False)
    with open(os.path.join(out, "exp6_summary.json"), "w") as f:
        json.dump({"table4": t4, "table5": t5, "subsamples": subs, "linear_leaf": lin}, f, indent=2, default=float)
    for name, table in (("Table 4", t4), ("Table 5", t5), ("Subsamples", subs), ("Linear leaf", lin)):
        print(name)
        print(pd.DataFrame(table).to_string())


if __name__ == "__main__":
    main()
