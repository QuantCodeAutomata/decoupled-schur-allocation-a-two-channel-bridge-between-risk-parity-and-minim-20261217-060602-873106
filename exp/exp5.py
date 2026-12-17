"""Experiment 5: empirical data pipeline, rolling windows and diagonal budget diagnostics (Sections 5.1-5.2)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from data.data_loader import load_universe_returns
from src import config
from src.empirical import run_universe_cached


def descriptors(code: str, returns: pd.DataFrame, res: dict) -> dict:
    """Table 3 descriptors of one universe."""
    sleeves = np.sort(res["sleeves"], axis=1)
    median = np.median(sleeves, axis=0)
    # share of updates whose (top-left, top-right) sleeve sizes differ from the previous update
    changed = (res["sleeves"][1:] != res["sleeves"][:-1]).any(axis=1).mean()
    return {
        "universe": code,
        "requested": returns.shape[1],
        "effective": int(np.median(res["keep"].sum(axis=1))),
        "screened_out": [c for c, k in zip(returns.columns, res["keep"].all(axis=0)) if not k],
        "first_return": str(returns.index[0].date()),
        "last_return": str(returns.index[-1].date()),
        "first_update": str(pd.Timestamp(res["dates"][0]).date()),
        "sleeve_small": int(median[0]),
        "sleeve_large": int(median[1]),
        "changes_pct": round(100.0 * float(changed), 1),
        "updates": len(res["positions"]),
        "weekend_zero_pct": round(100.0 * float((returns == 0).all(axis=1).mean()), 1),
        "weekend_rows_pct": round(100.0 * float((returns.index.dayofweek >= 5).mean()), 1),
    }


def budget_row(code: str, res: dict) -> dict:
    """Section 5.2 budget diagnostics under both leaf rules."""
    row: dict = {"universe": code, "windows": len(res["positions"])}
    for leaf in ("exp", "linear"):
        z = res[f"z_{leaf}"]
        ratio = z / res[f"gross_{leaf}"]
        row[f"{leaf}_windows_nonpositive_11pt"] = int((z <= config.EXP5_NONPOSITIVE_TOL).any(axis=1).sum())
        row[f"{leaf}_windows_nonpositive_dense"] = int((res[f"dense_min_ratio_{leaf}"] <= 0).sum())
        row[f"{leaf}_min_net_to_gross_11pt"] = float(ratio.min())
        row[f"{leaf}_min_net_to_gross_dense"] = float(res[f"dense_min_ratio_{leaf}"].min())
    row["linear_windows_retained"] = row["windows"] - row["linear_windows_nonpositive_11pt"]
    return row


def main() -> None:
    """Build the panels, run all rolling windows and save Table 3 and the budget diagnostics."""
    panels, meta = load_universe_returns()
    rows, budgets = [], []
    for code, returns in panels.items():
        print(code, returns.shape, flush=True)
        res = run_universe_cached(code, returns)
        rows.append(descriptors(code, returns, res))
        budgets.append(budget_row(code, res))
    table3, budget = pd.DataFrame(rows), pd.DataFrame(budgets)
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    table3.to_csv(os.path.join(config.RESULTS_DIR, "exp5_table3.csv"), index=False)
    budget.to_csv(os.path.join(config.RESULTS_DIR, "exp5_budget.csv"), index=False)
    with open(os.path.join(config.RESULTS_DIR, "exp5_summary.json"), "w") as f:
        json.dump({
            "total_updates": int(table3["updates"].sum()),
            "exp_windows_nonpositive_11pt": int(budget["exp_windows_nonpositive_11pt"].sum()),
            "exp_windows_nonpositive_dense": int(budget["exp_windows_nonpositive_dense"].sum()),
            "exp_min_net_to_gross_dense": float(budget["exp_min_net_to_gross_dense"].min()),
            "non_massive_sources": meta["non_massive_source"],
        }, f, indent=2)
    print(table3.to_string())
    print(budget.T.to_string())


if __name__ == "__main__":
    main()
