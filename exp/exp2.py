"""Experiment 2: two-asset diagonal singularities and non-monotone allocations (Sec. 4.1, App. B)."""

from __future__ import annotations

import json
import os

import numpy as np

from src import config, two_asset
from src.schur import dsa_portfolio, midpoint_tree


def _dsa(cov: np.ndarray, g: float, h: float) -> tuple[np.ndarray, float]:
    """Direct Algorithm 1 recursion on the trivial two-asset tree."""
    return dsa_portfolio(cov, g, h, midpoint_tree(2))


def _x_closed(cov: np.ndarray, g: float, h: float) -> np.ndarray:
    w, z = two_asset.two_asset_weights(cov, g, h)
    return w / z


def singular_curve_example() -> dict[str, float]:
    """Diagonal roots, h*(0.2) and leverage divergence for Sigma = [[400, 18], [18, 1]]."""
    cov = np.array(config.EXP2_SIGMA_HIGH_CORR)
    roots = two_asset.diagonal_roots(cov, config.EXP2_ROOT_SCAN_POINTS)
    hstar = two_asset.singular_curve(cov, config.EXP2_HSTAR_G)
    out: dict[str, float] = {f"root_{i + 1}": r for i, r in enumerate(roots)}
    out["n_roots"] = len(roots)
    out["hstar_0.2"] = hstar
    out["hstar_below_diagonal"] = float(hstar < config.EXP2_HSTAR_G)
    cross = [abs(two_asset.budget(cov, r, two_asset.singular_curve(cov, r))) for r in roots]
    out["budget_at_curve_crossings_max_abs"] = max(cross)
    out["curve_equals_diagonal_at_roots_max_abs"] = max(
        abs(two_asset.singular_curve(cov, r) - r) for r in roots
    )
    for r_i, r in enumerate(roots):
        for eps in (1e-2, 1e-4, 1e-6):
            w, z = two_asset.two_asset_weights(cov, r + eps, r + eps)
            out[f"leverage_root{r_i + 1}_eps{eps:g}"] = float(np.abs(w).sum() / abs(z))
    return out


def grid_miss_example() -> dict[str, float]:
    """Eleven positive coarse diagonal budgets hiding two roots (rho = 0.86406)."""
    rho, s = config.EXP2_GRIDMISS_RHO, config.EXP2_GRIDMISS_SCALE
    cov = np.array([[400.0, s * rho], [s * rho, 1.0]])
    z = np.array([two_asset.budget(cov, g, g) for g in config.GAMMA_GRID_11])
    roots = two_asset.diagonal_roots(cov, config.EXP2_ROOT_SCAN_POINTS, 0.1, 0.3)
    out = {"min_coarse_budget": float(z.min()), "all_coarse_positive": float(np.all(z > 0)), "n_roots": len(roots)}
    out.update({f"root_{i + 1}": r for i, r in enumerate(roots)})
    return out


def nonmonotone_example() -> dict[str, float]:
    """Endpoints and Euclidean distances to minimum variance for Sigma = [[1, -2], [-2, 8]]."""
    cov = np.array(config.EXP2_NONMONO_SIGMA)
    x0, x1 = _x_closed(cov, 0.0, 0.0), _x_closed(cov, 1.0, 1.0)
    out = {"x0_1": x0[0], "x0_2": x0[1], "x1_1": x1[0], "x1_2": x1[1]}
    for g in config.EXP2_NONMONO_GAMMAS:
        out[f"dist_to_minvar_gamma{g}"] = float(np.linalg.norm(_x_closed(cov, g, g) - x1))
    return out


def constant_endpoint_example() -> dict[str, float]:
    """Sigma = diag(1, 4): equal endpoints, different midpoint."""
    cov = np.array(config.EXP2_DIAG_SIGMA)
    out = {}
    for g in (0.0, 0.5, 1.0):
        x = _x_closed(cov, g, g)
        out[f"x1_gamma{g}"], out[f"x2_gamma{g}"] = float(x[0]), float(x[1])
    return out


def vanishing_target_example() -> dict[str, float]:
    """b_A = 0 at gamma = (sqrt(10) - 2)/3 while x_1 passes smoothly and decreasingly through zero."""
    cov = np.array(config.EXP2_VANISH_SIGMA)
    gamma_star = (np.sqrt(10.0) - 2.0) / 3.0
    eps = 1e-3
    gs = np.linspace(gamma_star - 0.05, gamma_star + 0.05, 101)
    x1 = np.array([_x_closed(cov, g, g)[0] for g in gs])
    return {
        "gamma_star": float(gamma_star),
        "b_A_at_gamma_star": float(two_asset.diagonal_targets(cov, gamma_star)[0]),
        "x1_at_gamma_star": float(_x_closed(cov, gamma_star, gamma_star)[0]),
        "x1_before": float(_x_closed(cov, gamma_star - eps, gamma_star - eps)[0]),
        "x1_after": float(_x_closed(cov, gamma_star + eps, gamma_star + eps)[0]),
        "x1_strictly_decreasing_near_gamma_star": float(np.all(np.diff(x1) < 0)),
        "budget_at_gamma_star": two_asset.budget(cov, gamma_star, gamma_star),
    }


def closed_form_vs_recursion() -> dict[str, float]:
    """Closed form against the direct recursion, and formula (22) against the recursion."""
    rng_cov = [np.array(c) for c in (
        config.EXP2_SIGMA_HIGH_CORR, config.EXP2_NONMONO_SIGMA, config.EXP2_DIAG_SIGMA, config.EXP2_VANISH_SIGMA,
    )]
    max_w = 0.0
    for cov in rng_cov:
        for g in config.GAMMA_GRID_11:
            for h in config.GAMMA_GRID_11:
                w_rec, z_rec = _dsa(cov, g, h)
                w_cf, z_cf = two_asset.two_asset_weights(cov, g, h)
                max_w = max(max_w, float(np.max(np.abs(w_rec - w_cf))), abs(z_rec - z_cf))
    v = np.geomspace(config.EXP2_FORMULA22_V_MIN, config.EXP2_FORMULA22_V_MAX, config.EXP2_FORMULA22_N_V)
    err22 = 0.0
    for vi in v:
        w, _ = _dsa(np.diag([1.0, vi]), 0.5, 0.5)
        # rho = 0, sigma_1 = 1: r(gamma) = w_1 / w_2 (Prop. 3.7)
        err22 = max(err22, abs(w[0] / w[1] - vi - float(two_asset.formula22(np.array(vi)))))
    return {"max_abs_closed_form_vs_recursion": max_w, "max_abs_formula22_vs_recursion": err22}


def main() -> None:
    """Run all two-asset examples and write results/exp2_summary.json."""
    sections = {
        "singular_curve": singular_curve_example(),
        "grid_miss": grid_miss_example(),
        "nonmonotone": nonmonotone_example(),
        "constant_endpoint": constant_endpoint_example(),
        "vanishing_target": vanishing_target_example(),
        "closed_form_vs_recursion": closed_form_vs_recursion(),
    }
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "exp2_summary.json"), "w") as f:
        json.dump(sections, f, indent=2)
    for name, d in sections.items():
        print(name)
        for k, v in d.items():
            print(f"  {k}: {v:.8g}")


if __name__ == "__main__":
    main()
