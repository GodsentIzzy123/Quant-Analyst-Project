"""
Market Data Loader

Fetches historical OHLCV data using yfinance and prepares it for
backtesting. Also includes a synthetic data generator for testing
without network access.
"""

import pandas as pd
import numpy as np
from typing import Optional


class DataLoader:
    """Load historical market data for backtesting."""

    @staticmethod
    def from_yfinance(ticker: str, start: str, end: str,
                      interval: str = "1d") -> pd.DataFrame:
        """
        Fetch data from Yahoo Finance.

        Args:
            ticker: stock symbol (e.g., 'AAPL', 'SPY')
            start: start date 'YYYY-MM-DD'
            end: end date 'YYYY-MM-DD'
            interval: data frequency ('1d', '1h', etc.)

        Returns:
            DataFrame with columns: open, high, low, close, volume
        """
        import yfinance as yf
        data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.droplevel(1)
        data.columns = [c.lower() for c in data.columns]
        data.index.name = "date"
        return data

    @staticmethod
    def from_yfinance_pair(ticker_a: str, ticker_b: str,
                           start: str, end: str) -> pd.DataFrame:
        """
        Fetch data for a pairs trading strategy.
        Returns DataFrame with 'close_a' and 'close_b' columns.
        """
        import yfinance as yf
        data_a = yf.download(ticker_a, start=start, end=end, progress=False)
        data_b = yf.download(ticker_b, start=start, end=end, progress=False)

        if isinstance(data_a.columns, pd.MultiIndex):
            data_a.columns = data_a.columns.droplevel(1)
        if isinstance(data_b.columns, pd.MultiIndex):
            data_b.columns = data_b.columns.droplevel(1)

        df = pd.DataFrame({
            "close_a": data_a["Close"],
            "close_b": data_b["Close"],
        }).dropna()
        df.index.name = "date"
        return df

    @staticmethod
    def generate_synthetic(n_days: int = 1000, initial_price: float = 100.0,
                           drift: float = 0.0005, volatility: float = 0.02,
                           seed: Optional[int] = None) -> pd.DataFrame:
        """
        Generate synthetic OHLCV data using Geometric Brownian Motion.
        Useful for testing without network dependencies.
        """
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(start="2020-01-01", periods=n_days)

        log_returns = rng.normal(drift, volatility, n_days)
        prices = initial_price * np.exp(np.cumsum(log_returns))

        # Simulate OHLCV from close prices
        daily_range = prices * rng.uniform(0.005, 0.03, n_days)
        high = prices + daily_range * rng.uniform(0.3, 0.7, n_days)
        low = prices - daily_range * rng.uniform(0.3, 0.7, n_days)
        open_prices = prices + daily_range * rng.uniform(-0.3, 0.3, n_days)
        volume = rng.integers(1_000_000, 50_000_000, n_days)

        return pd.DataFrame({
            "open": open_prices,
            "high": high,
            "low": low,
            "close": prices,
            "volume": volume,
        }, index=dates)

    @staticmethod
    def generate_synthetic_pair(n_days: int = 1000, correlation: float = 0.85,
                                seed: Optional[int] = None) -> pd.DataFrame:
        """
        Generate synthetic correlated pair data for pairs trading.
        The two assets share a common factor plus idiosyncratic noise,
        producing a mean-reverting spread.
        """
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(start="2020-01-01", periods=n_days)

        # Common market factor
        common = rng.normal(0.0003, 0.015, n_days)

        # Idiosyncratic components
        noise_a = rng.normal(0, 0.008, n_days)
        noise_b = rng.normal(0, 0.008, n_days)

        returns_a = correlation * common + np.sqrt(1 - correlation**2) * noise_a
        returns_b = correlation * common + np.sqrt(1 - correlation**2) * noise_b

        price_a = 100 * np.exp(np.cumsum(returns_a))
        price_b = 95 * np.exp(np.cumsum(returns_b))

        return pd.DataFrame({
            "close_a": price_a,
            "close_b": price_b,
        }, index=dates)
