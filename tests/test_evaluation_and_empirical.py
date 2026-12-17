"""Tests of the rolling-window pipeline (Sec. 5.1), performance measures and the simulation generator (Sec. 4.3)."""

import numpy as np
import pandas as pd
import pytest

from data.generate_synthetic import balanced_population_covariance, sample_covariance
from src import config
from src.empirical import (
    GAMMA_GRID, allocate_window, long_only_minimum_variance, minimum_variance, portfolio_returns, screen_assets,
    unit_mean_variance_covariance, update_positions,
)
from src.evaluation import (
    annual_turnover_cost_bp, annualized_vol, best_gamma, bonferroni, cap_gross_leverage, gross_leverage, max_drawdown,
    newey_west_pvalue,
)


def synthetic_returns(n_obs: int = 600, n_assets: int = 6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    loadings = rng.uniform(0.5, 1.5, n_assets)
    factor = rng.standard_normal((n_obs, 1)) * 0.01
    return factor * loadings + rng.standard_normal((n_obs, n_assets)) * 0.01


def test_update_positions_cadence():
    pos = update_positions(500 + 21 * 3 + 5)
    assert list(pos) == [500, 521, 542, 563]


def test_volatility_screen_removes_low_vol_asset():
    x = synthetic_returns()
    x[:, 0] *= 0.05 / 0.01 * 0.0 + 0.01
    keep = screen_assets(x[:500])
    assert not keep[0] and keep[1:].all()


def test_unit_mean_variance_normalization():
    cov = unit_mean_variance_covariance(synthetic_returns()[:500])
    assert np.mean(np.diag(cov)) == pytest.approx(1.0)


def test_allocate_window_endpoints_and_budget():
    window = synthetic_returns()[:500]
    out = allocate_window((window, False))
    cov = unit_mean_variance_covariance(window)
    np.testing.assert_allclose(out["X_exp"][-1], minimum_variance(cov), atol=1e-10)
    np.testing.assert_allclose(out["X_exp"][0], out["hrp"], atol=1e-12)
    assert np.all(out["z_exp"] > 0)
    assert out["hrp"].sum() == pytest.approx(1.0)
    assert out["ew"].sum() == pytest.approx(1.0)
    assert len(GAMMA_GRID) == 11


def test_long_only_minimum_variance_is_feasible_and_no_worse_than_equal_weight():
    cov = unit_mean_variance_covariance(synthetic_returns()[:500])
    x = long_only_minimum_variance(cov)
    assert x.min() >= 0 and x.sum() == pytest.approx(1.0)
    ew = np.full(len(x), 1 / len(x))
    assert x @ cov @ x <= ew @ cov @ ew + 1e-12


def test_portfolio_returns_use_constant_weights_after_update():
    idx = pd.bdate_range("2020-01-01", periods=1100)
    ret = pd.DataFrame(np.random.default_rng(1).standard_normal((1100, 2)) * 0.01, index=idx)
    positions = update_positions(len(ret))
    weights = np.tile([0.7, 0.3], (len(positions), 1))
    pr = portfolio_returns(ret, positions, weights)
    assert pr.index[0] == idx[500]
    np.testing.assert_allclose(pr.iloc[:5].to_numpy(), ret.iloc[500:505].to_numpy() @ [0.7, 0.3])


def test_max_drawdown_and_volatility_known_values():
    assert max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    r = np.array([0.01, -0.01] * 50)
    assert annualized_vol(r) == pytest.approx(np.sqrt(252) * r.std(ddof=config.EXP6_STD_DDOF))


def test_newey_west_detects_variance_difference_and_bonferroni_caps_at_one():
    rng = np.random.default_rng(2)
    a = pd.Series(rng.standard_normal(3000) * 0.01)
    b = pd.Series(rng.standard_normal(3000) * 0.02)
    assert newey_west_pvalue(a, b) < 1e-6
    assert newey_west_pvalue(a, a.copy()) == pytest.approx(1.0) or np.isnan(newey_west_pvalue(a, a.copy()))
    assert bonferroni(0.2, 11) == 1.0 and bonferroni(0.001, 11) == pytest.approx(0.011)


def test_best_gamma_tie_goes_to_larger():
    assert best_gamma({0.0: 0.2, 0.5: 0.1, 1.0: 0.1}) == 1.0


def test_leverage_cap_blending_meets_cap_and_keeps_budget():
    W = np.array([[1.5, -0.5, 0.0], [0.5, 0.3, 0.2]])
    active = np.ones((2, 3), dtype=bool)
    capped = cap_gross_leverage(W, active, 1.2)
    assert (gross_leverage(capped) <= 1.2 + 1e-9).all()
    np.testing.assert_allclose(capped[1], W[1])
    np.testing.assert_allclose(capped.sum(axis=1), 1.0)
    np.testing.assert_allclose(cap_gross_leverage(W, active, None), W)


def test_turnover_cost_of_constant_weights_is_zero():
    assert annual_turnover_cost_bp(np.tile([0.5, 0.5], (5, 1))) == 0.0
    W = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert annual_turnover_cost_bp(W) == pytest.approx(config.EXP7_COST_BP * 2.0 * 252.0 / config.UPDATE_STEP)


def test_balanced_generator_structure():
    cov = balanced_population_covariance()
    assert cov.shape == (16, 16)
    assert np.linalg.eigvalsh(cov).min() > 1e-10
    vol = np.sqrt(np.diag(cov))
    assert cov[0, 1] / (vol[0] * vol[1]) == pytest.approx(0.55)
    assert cov[8, 9] / (vol[8] * vol[9]) == pytest.approx(0.20)
    assert cov[0, 8] / (vol[0] * vol[8]) == pytest.approx(0.15)
    s = sample_covariance(np.random.default_rng(7), cov, 2000)
    assert s.shape == (16, 16) and np.allclose(s, s.T)


@pytest.mark.market_data
def test_market_slice_pipeline_runs_without_lookahead(market_slice):
    ret = market_slice.ffill().pct_change().dropna()
    assert ret.shape[1] == 4 and len(ret) > 450
    window = ret.to_numpy()[:400]
    out = allocate_window((window, False))
    assert np.all(out["z_exp"] > 0)
    np.testing.assert_allclose(out["X_exp"].sum(axis=1), 1.0, atol=1e-9)
    assert (np.abs(out["X_exp"]).sum(axis=1)[1:] >= 1 - 1e-12).all()
