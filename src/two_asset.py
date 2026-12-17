"""Closed-form two-asset diagonal allocation (paper Eqs. 15-22, Propositions 3.6-3.7)."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def parts(sigma1_sq: float, sigma2_sq: float, g: float) -> tuple[float, float, float, float]:
    """Branch factors alpha_A, alpha_D and I_g, K_g (Eq. 16) for variances sigma_1^2, sigma_2^2."""
    s1, s2 = np.sqrt(sigma1_sq), np.sqrt(sigma2_sq)
    tot = sigma1_sq + sigma2_sq
    aA = (sigma2_sq + g * sigma1_sq) / tot
    aD = (sigma1_sq + g * sigma2_sq) / tot
    I = aA * sigma1_sq ** (-g) + aD * sigma2_sq ** (-g)
    K = (s1 / s2) * aD * sigma1_sq ** (-g) + (s2 / s1) * aA * sigma2_sq ** (-g)
    return float(aA), float(aD), float(I), float(K)


def two_asset_weights(cov: np.ndarray, g: float, h: float) -> tuple[np.ndarray, float]:
    """Unnormalized weights (Eq. 19) and budget z (Eq. 17), via log-domain powers."""
    v1, v2 = float(cov[0, 0]), float(cov[1, 1])
    rho = float(cov[0, 1] / np.sqrt(v1 * v2))
    aA, aD, I, K = parts(v1, v2, g)
    s1, s2 = np.sqrt(v1), np.sqrt(v2)
    fac = np.exp(-g * np.log1p(-g * rho**2))  # (1 - g rho^2)^(-g)
    w1 = (aA - h * rho * (s1 / s2) * aD) * v1 ** (-g) * fac
    w2 = (aD - h * rho * (s2 / s1) * aA) * v2 ** (-g) * fac
    z = float(fac * (I - h * rho * K))
    return np.array([w1, w2]), z


def budget(cov: np.ndarray, g: float, h: float) -> float:
    """z(g, h) of Eq. (17)."""
    return two_asset_weights(cov, g, h)[1]


def singular_curve(cov: np.ndarray, g: float) -> float:
    """h*(g) = I_g / (rho K_g) of Eq. (18) (requires rho > 0)."""
    v1, v2 = float(cov[0, 0]), float(cov[1, 1])
    rho = float(cov[0, 1] / np.sqrt(v1 * v2))
    if rho <= 0:
        raise ValueError("the singular curve exists only for rho > 0")
    _, _, I, K = parts(v1, v2, g)
    return I / (rho * K)


def diagonal_roots(cov: np.ndarray, n_scan: int, lo: float = 0.0, hi: float = 1.0) -> list[float]:
    """Roots of z(gamma, gamma) on (lo, hi): dense scan for sign changes, then Brent refinement."""
    grid = np.linspace(lo, hi, n_scan)
    vals = np.array([budget(cov, x, x) for x in grid])
    roots = []
    for i in np.nonzero(np.sign(vals[:-1]) * np.sign(vals[1:]) < 0)[0]:
        roots.append(brentq(lambda x: budget(cov, x, x), grid[i], grid[i + 1], xtol=1e-14))
    return roots


def diagonal_targets(cov: np.ndarray, gamma: float) -> tuple[float, float]:
    """Targets (b_A, b_D) reaching the two leaves on the diagonal (Eq. 7 with g = h = gamma)."""
    v1, v2 = float(cov[0, 0]), float(cov[1, 1])
    rho = float(cov[0, 1] / np.sqrt(v1 * v2))
    aA, aD, _, _ = parts(v1, v2, gamma)
    s1, s2 = np.sqrt(v1), np.sqrt(v2)
    return aA - gamma * rho * (s1 / s2) * aD, aD - gamma * rho * (s2 / s1) * aA


def r_rho0(v: float, gamma: float) -> float:
    """r(gamma) = v^gamma (v + gamma) / (1 + gamma v), the rho = 0 ratio of Prop. 3.7."""
    return v**gamma * (v + gamma) / (1.0 + gamma * v)


def formula22(v: np.ndarray) -> np.ndarray:
    """Eq. (22): r(1/2) - v = -s (s - 1)(s^2 - s + 1) / (2 + s^2) with s = sqrt(v)."""
    s = np.sqrt(v)
    return -s * (s - 1.0) * (s**2 - s + 1.0) / (2.0 + s**2)
