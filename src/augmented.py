"""Augmented-covariance (Schur complementary / HMV) recursion with a configurable cluster fitness.

Custom implementation of the augmented formulation that Section 2.4 and 4.2 contrast with Algorithm 1:
at every node the sleeve matrices are the Schur complement A_c(gamma) = A - gamma B D^{-1} B',
the sleeve target is b_A(lambda) = 1 - lambda B D^{-1} 1, the inter-sleeve matrix is
A' = (A_c^{-1} o b_A b_A')^{-1} and the matrix passed down is A'' = A_c / (b_A b_A') (elementwise);
a sleeve allocation y is mapped back by x = y / b componentwise.
"""

from __future__ import annotations

import numpy as np

from src.schur import Node, cluster_variance, tree_size

FITNESS_HRP = "hrp"  # nu(Q) = u(Q)' Q u(Q) with the inverse-variance representative u(Q)
FITNESS_MINVAR = "minvar"  # nu(Q) = 1 / (1' Q^{-1} 1), variance of the minimum-variance portfolio


def fitness(Q: np.ndarray, kind: str) -> float:
    """Cluster variance nu(Q) under the chosen fitness rule."""
    if kind == FITNESS_HRP:
        return cluster_variance(Q)
    if kind == FITNESS_MINVAR:
        return float(1.0 / np.linalg.solve(Q, np.ones(Q.shape[0])).sum())
    raise ValueError(f"unknown fitness {kind!r}")


def inverse_variance_weights(Q: np.ndarray) -> np.ndarray:
    """Terminal rule: weights proportional to 1 / diag(Q), summing to one."""
    inv = 1.0 / np.diag(Q)
    return inv / inv.sum()


def _terminal_node_size(tree: Node | None, terminal_size: int) -> bool:
    return tree is None or tree_size(tree) <= terminal_size


def augmented_weights(
    M: np.ndarray,
    tree: Node | None,
    gamma: float,
    lam: float,
    kind: str = FITNESS_HRP,
    terminal_size: int = 1,
) -> np.ndarray:
    """Weights w(M) summing to one for the augmented recursion.

    Blocks of at most ``terminal_size`` assets receive inverse-variance weights.
    ``gamma`` damps the covariance (Schur complement), ``lam`` damps the target b.
    """
    if _terminal_node_size(tree, terminal_size):
        return inverse_variance_weights(M)
    p = tree.p
    A, B, D = M[:p, :p], M[:p, p:], M[p:, p:]
    ones_a, ones_d = np.ones(p), np.ones(M.shape[0] - p)
    BDinv = np.linalg.solve(D, B.T).T
    BtAinv = np.linalg.solve(A, B).T
    Ac, Dc = A - gamma * BDinv @ B.T, D - gamma * BtAinv @ B
    bA, bD = ones_a - lam * BDinv @ ones_d, ones_d - lam * BtAinv @ ones_a
    parts = []
    for Qc, b, sub in ((Ac, bA, tree.left), (Dc, bD, tree.right)):
        Qc = (Qc + Qc.T) / 2
        Q_pp = Qc / np.outer(b, b)  # A'' : matrix passed down
        Q_prec = np.linalg.inv(Qc) * np.outer(b, b)
        Q_inter = np.linalg.inv((Q_prec + Q_prec.T) / 2)  # A' : matrix used for the inter-sleeve ratio
        parts.append((fitness(Q_inter, kind), Q_pp, b, sub))
    inv_nu = np.array([1.0 / parts[0][0], 1.0 / parts[1][0]])
    share = inv_nu / inv_nu.sum()
    out = []
    for s, (_, Q_pp, b, sub) in zip(share, parts):
        y = augmented_weights((Q_pp + Q_pp.T) / 2, sub, gamma, lam, kind, terminal_size)
        out.append(s * y / b)
    return np.concatenate(out)


def augmented_portfolio(
    cov: np.ndarray,
    tree: Node | None,
    gamma: float,
    lam: float | None = None,
    kind: str = FITNESS_HRP,
    terminal_size: int = 1,
) -> np.ndarray:
    """Budget-normalized augmented allocation x = w / 1'w (``lam`` defaults to ``gamma``)."""
    w = augmented_weights(cov, tree, gamma, gamma if lam is None else lam, kind, terminal_size)
    z = w.sum()
    if abs(z) < 1e-12:
        raise ZeroDivisionError("augmented budget is numerically zero")
    return w / z
