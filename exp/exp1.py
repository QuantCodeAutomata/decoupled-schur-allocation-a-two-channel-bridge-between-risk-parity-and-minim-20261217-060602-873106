"""Experiment 1: Decoupled Schur recursion, endpoint recovery and spectral bounds (Sec. 3, Appendix B)."""

from __future__ import annotations

import json
import os

import numpy as np

from data.generate_synthetic import random_covariance
from src import config
from src.verification import (
    hrp_recovery_error,
    long_only_edge,
    minvar_recovery_error,
    ordered_problem,
    scale_invariance_error,
    spectral_ratios,
)


def run() -> dict[str, float]:
    """Run all verification checks over the random universes and return aggregate metrics."""
    rng = np.random.default_rng(config.EXP1_SEED)
    hrp_err, budget_err, mv_err = [], [], []
    min_lmin, max_lmax, max_kappa = [], [], []
    min_w, lev_dev, scale_err, scale_pf = [], [], [], []
    for _ in range(config.EXP1_N_UNIVERSES):
        cov = random_covariance(
            rng, config.EXP1_DIM_MIN, config.EXP1_DIM_MAX, config.EXP1_OBS_MIN,
            config.EXP1_LOGVOL_SD, config.EXP1_VOL_SCALE,
        )
        cov, tree = ordered_problem(cov, config.EXP1_SPLIT_RULE)
        e, b = hrp_recovery_error(cov, tree)
        hrp_err.append(e)
        budget_err.append(b)
        mv_err.append(minvar_recovery_error(cov, tree, rng.standard_normal(cov.shape[0])))
        for g in config.EXP1_G_GRID:
            for h in (g, 0.0, 1.0):
                r = spectral_ratios(cov, tree, g, h)
                min_lmin.append(r["min_lmin_ratio"])
                max_lmax.append(r["max_lmax_ratio"])
                max_kappa.append(r["max_kappa_ratio"])
        w_min, dev = long_only_edge(cov, tree, config.EXP1_G_GRID)
        min_w.append(w_min)
        lev_dev.append(dev)
        for c in config.EXP1_SCALE_FACTORS:
            for g in config.EXP1_G_GRID:
                err, pf = scale_invariance_error(cov, tree, g, g, c, rng.standard_normal(cov.shape[0]))
                scale_err.append(err)
                scale_pf.append(pf)
    return {
        "n_universes": config.EXP1_N_UNIVERSES,
        "hrp_recovery_max_abs_error": max(hrp_err),
        "hrp_budget_max_abs_error": max(budget_err),
        "minvar_recovery_max_rel_error": max(mv_err),
        "min_ratio_lmin_Q_over_lmin_Sigma": min(min_lmin),
        "max_ratio_lmax_Q_over_lmax_Sigma": max(max_lmax),
        "max_ratio_kappa_Q_over_kappa_Sigma": max(max_kappa),
        "long_only_min_weight": min(min_w),
        "long_only_max_gross_leverage_deviation": max(lev_dev),
        "scale_invariance_max_rel_error": max(scale_err),
        "scale_invariance_max_normalized_portfolio_change": max(scale_pf),
    }


def main() -> None:
    """Write the metrics to results/exp1_summary.json."""
    metrics = run()
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "exp1_summary.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    for k, v in metrics.items():
        print(f"{k}: {v:.6g}")


if __name__ == "__main__":
    main()
