"""Unit tests of Algorithm 1 and its propositions (Section 3)."""

import numpy as np
import pytest

from src.schur import (
    cluster_order_and_tree, dsa_portfolio, hrp_on_tree, midpoint_tree, normalize, schur_allocation, tree_from_sizes,
)
from src.verification import (
    hrp_recovery_error, long_only_edge, minvar_recovery_error, ordered_problem, scale_invariance_error, spectral_ratios,
)


def test_hrp_endpoint_matches_tree_matched_hrp(random_covs):
    for cov in random_covs:
        for rule in ("merge_height", "midpoint"):
            c, tree = ordered_problem(cov, rule)
            err, budget_err = hrp_recovery_error(c, tree)
            assert err < 1e-14 and budget_err < 1e-14


def test_minimum_variance_endpoint_independent_of_tree(random_covs):
    rng = np.random.default_rng(0)
    for cov in random_covs:
        n = cov.shape[0]
        for tree in (midpoint_tree(n), tree_from_sizes(1, n)):
            assert minvar_recovery_error(cov, tree, rng.standard_normal(n)) < 1e-10


def test_spectral_bounds_of_intermediate_covariances(random_covs):
    for cov in random_covs:
        c, tree = ordered_problem(cov, "merge_height")
        for g in (0.0, 0.3, 0.7, 1.0):
            r = spectral_ratios(c, tree, g, g)
            assert r["min_lmin_ratio"] >= 1 - 1e-10
            assert r["max_lmax_ratio"] <= 1 + 1e-10
            assert r["max_kappa_ratio"] <= 1 + 1e-10


def test_long_only_edge_positive_and_unit_leverage(random_covs):
    for cov in random_covs:
        c, tree = ordered_problem(cov, "merge_height")
        min_w, lev_dev = long_only_edge(c, tree, [0.0, 0.25, 0.5, 0.75, 1.0])
        assert min_w > 0 and lev_dev < 1e-12


def test_scale_invariance(random_covs):
    c, tree = ordered_problem(random_covs[0], "merge_height")
    rel_err, pf_change = scale_invariance_error(c, tree, 0.6, 0.4, 5.0, np.ones(c.shape[0]))
    assert rel_err < 1e-12 and pf_change < 1e-12


def test_normalize_rejects_zero_budget():
    with pytest.raises(ZeroDivisionError):
        normalize(np.array([1.0, -1.0]), 0.0)


def test_tree_shapes():
    assert midpoint_tree(7).p == 3
    assert midpoint_tree(1) is None
    assert tree_from_sizes(8, 16).p == 8


def test_single_asset_and_two_asset_inputs():
    _, z = dsa_portfolio(np.array([[4.0]]), 0.5, 0.5, None)
    assert z == pytest.approx(4.0 ** -0.5)
    cov = np.array([[4.0, 0.5], [0.5, 1.0]])
    assert dsa_portfolio(cov, 0.0, 0.0, midpoint_tree(2))[1] == pytest.approx(1.0)


def test_seriation_is_a_permutation_and_hrp_budget_is_one(random_covs):
    cov = random_covs[1]
    order, tree = cluster_order_and_tree(cov, "midpoint")
    assert sorted(order) == list(range(cov.shape[0]))
    c = cov[np.ix_(order, order)]
    assert hrp_on_tree(c, tree).sum() == pytest.approx(1.0)


def test_leaf_rule_rejects_nonpositive_variance():
    with pytest.raises(ValueError):
        schur_allocation(np.array([[-1.0]]), np.ones(1), 0.5, 0.5, None)
