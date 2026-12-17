"""Decoupled Schur allocation (paper Algorithm 1), split trees and tree-matched HRP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

LEAF_EXPONENTIAL = "exp"  # leaf t / v^g (Section 2.3)
LEAF_LINEAR = "linear"  # leaf t / ((1 - g) + g v) (Section 2.4)


@dataclass(frozen=True)
class Node:
    """Internal node of a binary split tree over contiguous ordered positions.

    ``p`` is the number of positions in the left child; a child that is ``None``
    is a single-asset leaf.
    """

    p: int
    left: "Node | None"
    right: "Node | None"


def tree_size(tree: Node | None) -> int:
    """Number of assets spanned by a tree."""
    return 1 if tree is None else tree_size(tree.left) + tree_size(tree.right)


def midpoint_tree(n: int) -> Node | None:
    """Tree that bisects every block at floor(n/2) (Section 2.1, midpoint rule)."""
    if n < 1:
        raise ValueError("n must be positive")
    if n == 1:
        return None
    p = n // 2
    return Node(p, midpoint_tree(p), midpoint_tree(n - p))


def tree_from_sizes(top_left: int, n: int) -> Node | None:
    """Top split at ``top_left`` positions, midpoint splits below (e.g. true block boundary)."""
    if not 0 < top_left < n:
        raise ValueError("top split must leave two non-empty children")
    return Node(top_left, midpoint_tree(top_left), midpoint_tree(n - top_left))


def correlation_distance(cov: np.ndarray) -> np.ndarray:
    """d_ij = sqrt((1 - rho_ij)/2) (Section 2.1)."""
    sd = np.sqrt(np.diag(cov))
    rho = np.clip(cov / np.outer(sd, sd), -1.0, 1.0)
    dist = np.sqrt((1.0 - rho) / 2.0)
    np.fill_diagonal(dist, 0.0)
    return dist


def _quasi_diag(link: np.ndarray) -> list[int]:
    """Seriation of Lopez de Prado (2016): expand clusters into their children in order."""
    n = link.shape[0] + 1
    order = [int(link[-1, 0]), int(link[-1, 1])]
    while any(i >= n for i in order):
        expanded: list[int] = []
        for i in order:
            if i >= n:
                row = link[i - n]
                expanded.extend([int(row[0]), int(row[1])])
            else:
                expanded.append(i)
        order = expanded
    return order


def _cluster_size(link: np.ndarray, idx: int) -> int:
    n = link.shape[0] + 1
    return 1 if idx < n else int(link[idx - n, 3])


def cluster_order_and_tree(cov: np.ndarray, top_rule: str = "merge_height") -> tuple[list[int], Node | None]:
    """Single-linkage seriation order and split tree S = (top_rule, midpoint).

    ``top_rule`` is ``"merge_height"`` (two children of the dendrogram root) or
    ``"midpoint"`` (cut at floor(n/2)). Sub-splits are midpoints (Section 5.1).
    """
    n = cov.shape[0]
    if n == 1:
        return [0], None
    if n == 2:
        return [0, 1], midpoint_tree(2)
    link = linkage(squareform(correlation_distance(cov), checks=False), method="single")
    order = _quasi_diag(link)
    if top_rule == "midpoint":
        return order, midpoint_tree(n)
    if top_rule != "merge_height":
        raise ValueError(f"unknown top rule {top_rule!r}")
    p = _cluster_size(link, int(link[-1, 0]))
    return order, tree_from_sizes(p, n)


def cluster_variance(Q: np.ndarray) -> float:
    """nu(Q) = u(Q)' Q u(Q) with the inverse-variance representative u(Q) (Eq. 2)."""
    inv = 1.0 / np.diag(Q)
    u = inv / inv.sum()
    return float(u @ Q @ u)


def schur_allocation(
    M: np.ndarray,
    t: np.ndarray,
    g: float,
    h: float,
    tree: Node | None,
    leaf: str = LEAF_EXPONENTIAL,
    trace: list | None = None,
) -> np.ndarray:
    """Decoupled Schur allocation F(M, t; g, h, S) (Algorithm 1, Eqs. 5-7).

    ``trace`` (optional list) receives one dict per internal node with the blocks
    A, D, C, E and the scaled/residual targets b_A, b_D.
    """
    t = np.asarray(t, dtype=float)
    if tree is None:
        v = float(M[0, 0])
        if not v > 0:
            raise ValueError("scalar block must be positive")
        if leaf == LEAF_EXPONENTIAL:
            return t / v**g
        if leaf == LEAF_LINEAR:
            return t / ((1.0 - g) + g * v)
        raise ValueError(f"unknown leaf rule {leaf!r}")
    p = tree.p
    A, B, D = M[:p, :p], M[:p, p:], M[p:, p:]
    tA, tD = t[:p], t[p:]
    BDinv = np.linalg.solve(D, B.T).T  # B D^{-1}
    BtAinv = np.linalg.solve(A, B).T  # B' A^{-1}
    C = A - g * BDinv @ B.T
    E = D - g * BtAinv @ B
    C, E = (C + C.T) / 2, (E + E.T) / 2
    nuA, nuD = cluster_variance(C), cluster_variance(E)
    alphaA = 1.0 - (1.0 - g) * nuA / (nuA + nuD)
    alphaD = 1.0 - (1.0 - g) * nuD / (nuA + nuD)
    sA, sD = alphaA * tA, alphaD * tD
    bA = sA - h * BDinv @ sD
    bD = sD - h * BtAinv @ sA
    if trace is not None:
        trace.append({"A": A, "D": D, "C": C, "E": E, "bA": bA, "bD": bD})
    return np.concatenate([
        schur_allocation(C, bA, g, h, tree.left, leaf, trace),
        schur_allocation(E, bD, g, h, tree.right, leaf, trace),
    ])


def dsa_portfolio(
    cov: np.ndarray, g: float, h: float, tree: Node | None, leaf: str = LEAF_EXPONENTIAL
) -> tuple[np.ndarray, float]:
    """Unnormalized allocation w = F(Sigma, 1; g, h, S) and budget z = 1'w (Eq. 8)."""
    w = schur_allocation(cov, np.ones(cov.shape[0]), g, h, tree, leaf)
    return w, float(w.sum())


def normalize(w: np.ndarray, z: float, tol: float = 1e-12) -> np.ndarray:
    """x = w / z; refuses a numerically zero budget."""
    if abs(z) <= tol * max(1.0, np.abs(w).sum()):
        raise ZeroDivisionError("budget is numerically zero")
    return w / z


def hrp_on_tree(cov: np.ndarray, tree: Node | None) -> np.ndarray:
    """Independent tree-matched HRP: capital split nu(D):nu(A) at every node (Section 2.1)."""
    n = cov.shape[0]
    x = np.ones(n)

    def split(lo: int, hi: int, node: Node | None) -> None:
        if node is None:
            return
        mid = lo + node.p
        nuA = cluster_variance(cov[lo:mid, lo:mid])
        nuD = cluster_variance(cov[mid:hi, mid:hi])
        x[lo:mid] *= nuD / (nuA + nuD)
        x[mid:hi] *= nuA / (nuA + nuD)
        split(lo, mid, node.left)
        split(mid, hi, node.right)

    split(0, n, tree)
    return x
