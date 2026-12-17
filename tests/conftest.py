"""Shared fixtures: synthetic covariances and a cached reduced market-data slice."""

import os

import numpy as np
import pandas as pd
import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_configure(config):
    config.addinivalue_line("markers", "market_data: needs DATALOADER_API_KEY and MASSIVE_API_KEY (live API)")


@pytest.fixture(scope="session")
def random_covs() -> list[np.ndarray]:
    """Small set of random positive definite covariances of dimension 3..8."""
    from data.generate_synthetic import random_covariance

    rng = np.random.default_rng(11)
    return [random_covariance(rng, 3, 8, 20, 0.35, 0.25) for _ in range(12)]


@pytest.fixture(scope="session")
def market_slice(request) -> pd.DataFrame:
    """Daily closes of four ETFs over about two years, loaded once through data/data_loader.py."""
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    from data.data_loader import load_ohlcv

    path = request.config.cache.mkdir("market_slice") / "closes.pkl"
    if path.exists():
        return pd.read_pickle(path)
    bars, _ = load_ohlcv(["SPY", "TLT", "GLD", "IWM"], "2022-01-03", "2023-12-29", "1d", identity_date="2023-12-29")
    close = bars.pivot(index="date", columns="ticker", values="close").sort_index()
    close.to_pickle(path)
    return close
