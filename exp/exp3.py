"""Experiment 3: separated (Algorithm 1) versus augmented (HRP-choice) allocation (Sec. 4.2, Table 1)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from data.generate_synthetic import eq23_covariance, random_covariance
from src import config
from src.augmented import FITNESS_HRP, FITNESS_MINVAR, augmented_portfolio
from src.schur import cluster_order_and_tree, dsa_portfolio, hrp_on_tree, tree_from_sizes


def minimum_variance(cov: np.ndarray) -> np.ndarray:
    """Sigma^{-1} 1 / (1' Sigma^{-1} 1)."""
    x = np.linalg.solve(cov, np.ones(cov.shape[0]))
    return x / x.sum()


def endpoint_deviations(terminal_size: int, split_rule: str) -> dict[str, float]:
    """Sup-norm endpoint deviations over the random universes (Sec. 4.2).

    HRP fitness at full coupling vs minimum variance; minimum-variance fitness at zero coupling vs HRP.
    """
    rng = np.random.default_rng(config.EXP3_SEED)
    mv_dev, hrp_dev = [], []
    for _ in range(config.EXP3_N_DRAWS):
        cov = random_covariance(
            rng, config.EXP3_DIM_MIN, config.EXP3_DIM_MAX, config.EXP3_OBS_MIN,
            config.EXP3_LOGVOL_SD, config.EXP3_VOL_SCALE,
        )
        order, tree = cluster_order_and_tree(cov, split_rule)
        c = cov[np.ix_(order, order)]
        mv_dev.append(np.abs(augmented_portfolio(c, tree, 1.0, 1.0, FITNESS_HRP, terminal_size) - minimum_variance(c)).max())
        hrp_dev.append(np.abs(augmented_portfolio(c, tree, 0.0, 0.0, FITNESS_MINVAR, terminal_size) - hrp_on_tree(c, tree)).max())
    mv_dev, hrp_dev = np.array(mv_dev), np.array(hrp_dev)
    return {
        "terminal_size": terminal_size, "split_rule": split_rule,
        "hrp_fitness_full_coupling_vs_mv_median": float(np.median(mv_dev)),
        "hrp_fitness_full_coupling_vs_mv_max": float(mv_dev.max()),
        "minvar_fitness_uncoupled_vs_hrp_median": float(np.median(hrp_dev)),
        "minvar_fitness_uncoupled_vs_hrp_max": float(hrp_dev.max()),
    }


def eq23_table(terminal_size: int) -> dict[str, object]:
    """Full-coupling agreement and Table 1 l1 distances on Eq. (23); top split at the block boundary."""
    cov = eq23_covariance()
    tree = tree_from_sizes(2, 4)
    mv = minimum_variance(cov)
    full = float(np.abs(augmented_portfolio(cov, tree, 1.0, 1.0, FITNESS_HRP, terminal_size) - mv).max())
    dist = {}
    for g in config.EXP3_EQ23_GAMMAS:
        w, z = dsa_portfolio(cov, g, g, tree)
        x_hmv = augmented_portfolio(cov, tree, g, g, FITNESS_HRP, terminal_size)
        dist[str(g)] = float(np.abs(w / z - x_hmv).sum())
    return {"terminal_size": terminal_size, "full_coupling_sup_dev": full, "l1_distance": dist}


def main() -> None:
    """Run the endpoint-deviation sweep and the Eq. (23) comparison."""
    sweep = [
        endpoint_deviations(ts, rule)
        for ts in config.EXP3_TERMINAL_SIZES_SENSITIVITY
        for rule in config.EXP3_SPLIT_RULES_SENSITIVITY
    ]
    eq23 = [eq23_table(ts) for ts in config.EXP3_TERMINAL_SIZES_SENSITIVITY]
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(sweep).to_csv(os.path.join(config.RESULTS_DIR, "exp3_endpoint_deviations.csv"), index=False)
    flat = [{"terminal_size": r["terminal_size"], "full_coupling_sup_dev": r["full_coupling_sup_dev"],
             **{f"l1_gamma_{k}": v for k, v in r["l1_distance"].items()}} for r in eq23]
    pd.DataFrame(flat).to_csv(os.path.join(config.RESULTS_DIR, "exp3_table1.csv"), index=False)
    with open(os.path.join(config.RESULTS_DIR, "exp3_summary.json"), "w") as f:
        json.dump({"endpoint_deviations": sweep, "eq23": eq23,
                   "paper": {"hrp_fitness_median": 0.010, "hrp_fitness_max": 0.14,
                             "minvar_fitness_median": 0.005, "minvar_fitness_max": 0.07,
                             "table1": config.EXP3_TABLE1_PAPER}}, f, indent=2)
    print(pd.DataFrame(sweep).to_string())
    print(pd.DataFrame(flat).to_string())


if __name__ == "__main__":
    main()
