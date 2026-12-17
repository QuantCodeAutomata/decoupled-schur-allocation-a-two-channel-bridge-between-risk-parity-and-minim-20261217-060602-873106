"""Numerical verification of the algebraic results of Section 3 (Lemma 3.1-3.2, Propositions 3.3, 3.5)."""

from __future__ import annotations

import numpy as np

from src.schur import (
    Node,
    cluster_order_and_tree,
    dsa_portfolio,
    hrp_on_tree,
    schur_allocation,
)


def ordered_problem(cov: np.ndarray, top_rule: str) -> tuple[np.ndarray, Node | None]:
    """Covariance in seriation order together with its split tree S = (top_rule, midpoint)."""
    order, tree = cluster_order_and_tree(cov, top_rule)
    perm = np.asarray(order)
    return cov[np.ix_(perm, perm)], tree


def hrp_recovery_error(cov: np.ndarray, tree: Node | None) -> tuple[float, float]:
    """(sup-norm error of w(0,0) vs tree-matched HRP, |1'w(0,0) - 1|) (Proposition 3.3)."""
    w, z = dsa_portfolio(cov, 0.0, 0.0, tree)
    return float(np.max(np.abs(w - hrp_on_tree(cov, tree)))), abs(z - 1.0)


def minvar_recovery_error(cov: np.ndarray, tree: Node | None, target: np.ndarray) -> float:
    """Relative error of F(Sigma, t; 1, 1, S) vs Sigma^{-1} t (Proposition 3.3)."""
    exact = np.linalg.solve(cov, target)
    out = schur_allocation(cov, target, 1.0, 1.0, tree)
    return float(np.linalg.norm(out - exact) / np.linalg.norm(exact))


def spectral_ratios(cov: np.ndarray, tree: Node | None, g: float, h: float) -> dict[str, float]:
    """Extremes over every intermediate covariance Q of the recursion (Lemma 3.1):
    min lambda_min(Q)/lambda_min(Sigma), max lambda_max(Q)/lambda_max(Sigma), max kappa(Q)/kappa(Sigma).

    The root covariance and the propagated Schur complements C, E at every node are included.
    """
    trace: list = []
    schur_allocation(cov, np.ones(cov.shape[0]), g, h, tree, trace=trace)
    ev = np.linalg.eigvalsh(cov)
    lo, hi = ev[0], ev[-1]
    min_lo, max_hi, max_kappa = np.inf, -np.inf, -np.inf
    for node in trace:
        for Q in (node["C"], node["E"]):
            e = np.linalg.eigvalsh(Q)
            min_lo = min(min_lo, e[0] / lo)
            max_hi = max(max_hi, e[-1] / hi)
            max_kappa = max(max_kappa, (e[-1] / e[0]) / (hi / lo))
    return {"min_lmin_ratio": float(min_lo), "max_lmax_ratio": float(max_hi), "max_kappa_ratio": float(max_kappa)}


def long_only_edge(cov: np.ndarray, tree: Node | None, g_grid: list[float]) -> tuple[float, float]:
    """(min_i w_i over the g grid at h = 0, max | ||x||_1 - 1 |) (Proposition 3.5)."""
    min_w, max_dev = np.inf, 0.0
    for g in g_grid:
        w, z = dsa_portfolio(cov, g, 0.0, tree)
        min_w = min(min_w, float(w.min()))
        max_dev = max(max_dev, abs(float(np.abs(w / z).sum()) - 1.0))
    return min_w, max_dev


def scale_invariance_error(
    cov: np.ndarray, tree: Node | None, g: float, h: float, c: float, target: np.ndarray
) -> tuple[float, float]:
    """(relative error of F(c Sigma, t) vs c^{-g} F(Sigma, t), sup-norm change of the normalized
    portfolio under rescaling) for the exponential leaf (Lemma 3.2)."""
    base = schur_allocation(cov, target, g, h, tree)
    scaled = schur_allocation(c * cov, target, g, h, tree)
    err = float(np.linalg.norm(scaled - c ** (-g) * base) / np.linalg.norm(c ** (-g) * base))
    w1, z1 = dsa_portfolio(cov, g, h, tree)
    w2, z2 = dsa_portfolio(c * cov, g, h, tree)
    return err, float(np.max(np.abs(w1 / z1 - w2 / z2)))
