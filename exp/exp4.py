"""Experiment 4: gross leverage versus matrix conditioning, balanced 8+8 generator (Sec. 4.3, Table 2)."""

from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import balanced_population_covariance, sample_covariance
from src import config
from src.schur import Node, schur_allocation, tree_from_sizes


def build_tree() -> Node | None:
    """Top split at the true block boundary, midpoint splits below (Sec. 4.3)."""
    n = sum(config.EXP4_BLOCK_SIZES)
    return tree_from_sizes(config.EXP4_SPLIT_TOP, n)


def evaluate_grid(
    cov: np.ndarray, tree: Node | None, axis: np.ndarray, with_cond: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Budget z, gross leverage and largest intermediate kappa_2 on the (g, h) grid.

    Arrays are indexed [i_g, j_h]. The condition number covers the blocks A, D (used in solves)
    and the Schur complements C, E at every node; the full input covariance is excluded.
    """
    n = len(axis)
    z, lev, kmax = np.full((n, n), np.nan), np.full((n, n), np.nan), np.full((n, n), np.nan)
    ones = np.ones(cov.shape[0])
    for i, g in enumerate(axis):
        for j, h in enumerate(axis):
            trace: list | None = [] if with_cond else None
            w = schur_allocation(cov, ones, g, h, tree, trace=trace)
            z[i, j] = w.sum()
            lev[i, j] = np.abs(w).sum() / abs(z[i, j])
            if with_cond:
                kmax[i, j] = max(
                    np.linalg.cond(Q) for node in trace for Q in (node["A"], node["D"], node["C"], node["E"])
                )
    return z, lev, kmax


def region_maxima(lev: np.ndarray) -> dict[str, float]:
    """Maximum gross leverage in g > h, h > g and on the diagonal."""
    i, j = np.indices(lev.shape)
    return {
        "max_lev_g_gt_h": float(lev[i > j].max()),
        "max_lev_h_gt_g": float(lev[j > i].max()),
        "max_lev_diagonal": float(lev[i == j].max()),
    }


def has_sign_change(z: np.ndarray) -> bool:
    """True if any adjacent grid pair in a row or column scan has opposite budget signs."""
    s = np.sign(z)
    return bool(np.any(s[:, :-1] * s[:, 1:] < 0) or np.any(s[:-1, :] * s[1:, :] < 0))


def individual_draw(cov: np.ndarray, tree: Node | None, rng: np.random.Generator, n_obs: int) -> dict:
    """One sample covariance of n_obs observations allocated over the 21 x 21 grid."""
    axis = np.linspace(0.0, 1.0, config.EXP4_GRID_N)
    s_hat = sample_covariance(rng, cov, n_obs)
    z, lev, kmax = evaluate_grid(s_hat, tree, axis, with_cond=True)
    row = {"T": n_obs, **region_maxima(lev)}
    row["max_cond"] = float(kmax.max())
    row["min_cond"] = float(kmax.min())
    row["cond_range_over_h_max_rel"] = float(np.max(np.abs(kmax - kmax[:, :1]) / kmax[:, :1]))
    row["h0_edge_max_abs_lev_minus_1"] = float(np.abs(lev[:, 0] - 1.0).max())
    row["min_budget_grid"] = float(z.min())
    return {"row": row, "lev": lev, "kmax": kmax, "axis": axis}


def detection_study(cov: np.ndarray, tree: Node | None, rng: np.random.Generator, n_obs: int) -> dict:
    """Share of draws with a sign change of z on the 11 x 11 grid."""
    axis = np.linspace(0.0, 1.0, config.EXP4_DETECT_GRID_N)
    flagged = 0
    for _ in range(config.EXP4_DETECT_DRAWS):
        z, _, _ = evaluate_grid(sample_covariance(rng, cov, n_obs), tree, axis, with_cond=False)
        flagged += has_sign_change(z)
    return {"T": n_obs, "n_draws": config.EXP4_DETECT_DRAWS, "n_flagged": flagged,
            "pct_flagged": 100.0 * flagged / config.EXP4_DETECT_DRAWS}


def plot_individual(results: list[dict], path: str) -> None:
    """Heatmaps of log10 gross leverage and the largest condition number over the (g, h) square."""
    fig, axes = plt.subplots(len(results), 2, figsize=(9, 4 * len(results)))
    for r, ax_row in zip(results, axes):
        ax = r["axis"]
        for a, data, title in zip(ax_row, (np.log10(r["lev"]), r["kmax"]),
                                  ("log10 max gross leverage", "largest intermediate kappa_2")):
            im = a.pcolormesh(ax, ax, data, shading="auto")
            a.set_xlabel("h")
            a.set_ylabel("g")
            a.set_title(f"T={r['row']['T']}: {title}")
            fig.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    """Run the individual draws, then the detection study, from one observation stream."""
    cov = balanced_population_covariance()
    tree = build_tree()
    rng = np.random.default_rng(config.EXP4_OBS_SEED)
    individual = [individual_draw(cov, tree, rng, T) for T in config.EXP4_INDIVIDUAL_T]
    detection = [detection_study(cov, tree, rng, T) for T in config.EXP4_DETECT_T]
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    table2 = pd.DataFrame([r["row"] for r in individual])
    det = pd.DataFrame(detection)
    table2.to_csv(os.path.join(config.RESULTS_DIR, "exp4_table2.csv"), index=False)
    det.to_csv(os.path.join(config.RESULTS_DIR, "exp4_detection.csv"), index=False)
    plot_individual(individual, os.path.join(config.RESULTS_DIR, "exp4_leverage_condition.png"))
    with open(os.path.join(config.RESULTS_DIR, "exp4_summary.json"), "w") as f:
        json.dump({"population_lambda_min": float(np.linalg.eigvalsh(cov)[0]),
                   "table2": table2.to_dict("records"), "detection": detection}, f, indent=2)
    print(table2.to_string())
    print(det.to_string())


if __name__ == "__main__":
    main()
