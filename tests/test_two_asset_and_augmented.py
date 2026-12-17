"""Tests of the two-asset closed form (Props. 3.6-3.7, Sec. 4.1) and the augmented recursion (Sec. 4.2)."""

import numpy as np
import pytest

from data.generate_synthetic import eq23_covariance
from src import config
from src.augmented import FITNESS_HRP, augmented_portfolio
from src.schur import dsa_portfolio, midpoint_tree, tree_from_sizes
from src.two_asset import budget, diagonal_roots, formula22, singular_curve, two_asset_weights

SIGMA = np.array(config.EXP2_SIGMA_HIGH_CORR)


def test_closed_form_matches_recursion():
    rng = np.random.default_rng(3)
    for _ in range(20):
        s1, s2 = rng.uniform(0.5, 3, 2)
        rho = rng.uniform(-0.9, 0.9)
        cov = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
        g, h = rng.uniform(0, 1, 2)
        w, z = dsa_portfolio(cov, g, h, midpoint_tree(2))
        w_cf, z_cf = two_asset_weights(cov, g, h)
        np.testing.assert_allclose(w, w_cf, atol=1e-12)
        assert z == pytest.approx(z_cf, abs=1e-12)


def test_diagonal_roots_of_first_example():
    roots = diagonal_roots(SIGMA, 2001)
    np.testing.assert_allclose(roots, config.EXP2_ROOTS_PAPER, atol=1e-7)
    for r in roots:
        assert abs(budget(SIGMA, r, r)) < 1e-10


def test_singular_curve_below_diagonal():
    h_star = singular_curve(SIGMA, config.EXP2_HSTAR_G)
    assert h_star == pytest.approx(config.EXP2_HSTAR_PAPER, abs=1e-7)
    assert h_star < config.EXP2_HSTAR_G


def test_leverage_diverges_near_root():
    root = diagonal_roots(SIGMA, 2001)[0]
    levs = []
    for eps in (1e-2, 1e-4, 1e-6):
        w, z = two_asset_weights(SIGMA, root + eps, root + eps)
        levs.append(np.abs(w).sum() / abs(z))
    assert levs[0] < levs[1] < levs[2] and levs[2] > 1e5


def test_formula22_zero_at_v_one():
    assert formula22(np.array([1.0]))[0] == pytest.approx(0.0, abs=1e-15)


def test_augmented_hrp_choice_recovers_minvar_on_eq23():
    cov = eq23_covariance()
    tree = tree_from_sizes(2, 4)
    x = augmented_portfolio(cov, tree, 1.0, 1.0, FITNESS_HRP, terminal_size=2)
    mv = np.linalg.solve(cov, np.ones(4))
    np.testing.assert_allclose(x, mv / mv.sum(), atol=1e-14)


def test_separated_and_augmented_agree_at_zero_coupling_on_eq23():
    cov = eq23_covariance()
    tree = tree_from_sizes(2, 4)
    w, z = dsa_portfolio(cov, 0.0, 0.0, tree)
    x_aug = augmented_portfolio(cov, tree, 0.0, 0.0, FITNESS_HRP, terminal_size=2)
    assert np.abs(w / z - x_aug).sum() < 0.05


def test_eq23_interior_l1_distances_match_table1():
    cov = eq23_covariance()
    tree = tree_from_sizes(2, 4)
    out = []
    for gamma in config.EXP3_EQ23_GAMMAS:
        w, z = dsa_portfolio(cov, gamma, gamma, tree)
        x_aug = augmented_portfolio(cov, tree, gamma, gamma, FITNESS_HRP, terminal_size=2)
        out.append(np.abs(w / z - x_aug).sum())
    np.testing.assert_allclose(out, config.EXP3_TABLE1_PAPER, atol=5e-5)
