"""Synthetic covariance generators for the numerical experiments (paper Sections 4.2-4.3, Appendix B)."""

from __future__ import annotations

import zlib

import numpy as np

from src import config


def random_covariance(
    rng: np.random.Generator,
    dim_min: int,
    dim_max: int,
    obs_min: int,
    logvol_sd: float,
    vol_scale: float,
) -> np.ndarray:
    """Random universe of Section 4.2: n uniform in [dim_min, dim_max], sample correlations from
    max(2n, obs_min) Gaussian draws and lognormal volatilities."""
    n = int(rng.integers(dim_min, dim_max + 1))
    obs = max(2 * n, obs_min)
    corr = np.corrcoef(rng.standard_normal((obs, n)), rowvar=False)
    vol = vol_scale * np.exp(rng.normal(0.0, logvol_sd, size=n))
    cov = corr * np.outer(vol, vol)
    return (cov + cov.T) / 2


def eq23_covariance() -> np.ndarray:
    """Exchangeable 4x4 covariance of Eq. (23)."""
    return np.array(config.EXP3_EQ23_SIGMA, dtype=float)


def balanced_population_covariance() -> np.ndarray:
    """Balanced 8+8 population covariance of Section 4.3.

    Volatilities 0.25 exp(N(0, 0.35^2)) are drawn once from a generator seeded by the CRC-32 hash
    of the design name; eigenvalues are floored at 1e-10 only if the smallest is at most 1e-10.
    """
    na, nd = config.EXP4_BLOCK_SIZES
    rng = np.random.default_rng(zlib.crc32(config.EXP4_DESIGN_NAME.encode()))
    vol = config.EXP4_VOL_LEVEL * np.exp(rng.normal(0.0, config.EXP4_VOL_LOGSD, size=na + nd))
    rho_a, rho_d = config.EXP4_RHO_WITHIN
    corr = np.full((na + nd, na + nd), config.EXP4_BETA)
    corr[:na, :na] = rho_a
    corr[na:, na:] = rho_d
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(vol, vol)
    cov = (cov + cov.T) / 2
    eigval, eigvec = np.linalg.eigh(cov)
    if eigval[0] <= config.EXP4_EIG_FLOOR:
        cov = (eigvec * np.maximum(eigval, config.EXP4_EIG_FLOOR)) @ eigvec.T
    return cov


def sample_covariance(rng: np.random.Generator, cov: np.ndarray, n_obs: int) -> np.ndarray:
    """Sample covariance of n_obs Gaussian observations (Cholesky factor applied to standard normals);
    the denominator is n_obs - EXP4_COV_DDOF."""
    chol = np.linalg.cholesky(cov)
    x = rng.standard_normal((n_obs, cov.shape[0])) @ chol.T
    return np.cov(x, rowvar=False, ddof=config.EXP4_COV_DDOF)
