"""
Moving Average Crossover Strategy (Trend Following)

A classic momentum strategy that uses two moving averages:
  - Fast MA (short period, e.g., 50 days)
  - Slow MA (long period, e.g., 200 days)

Trading logic:
  - BUY (Golden Cross): fast MA crosses above slow MA → uptrend beginning
  - SELL (Death Cross): fast MA crosses below slow MA → downtrend beginning

This is a trend-following strategy — it profits from sustained directional
moves and gives back gains in choppy/range-bound markets.
"""

import pandas as pd
import numpy as np
from strategies.base import Strategy, Signal


class MovingAverageCrossover(Strategy):
    """
    Dual moving average crossover strategy.

    Parameters:
        fast_window: period for the fast moving average (default: 50)
        slow_window: period for the slow moving average (default: 200)
        ma_type: 'sma' for simple or 'ema' for exponential (default: 'sma')
    """

    def __init__(self, fast_window: int = 50, slow_window: int = 200,
                 ma_type: str = "sma"):
        super().__init__(
            name=f"MA Crossover ({fast_window}/{slow_window} {ma_type.upper()})",
            description="Trend-following dual moving average crossover",
        )
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.ma_type = ma_type

        if fast_window >= slow_window:
            raise ValueError("fast_window must be less than slow_window")

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()

        if self.ma_type == "ema":
            df["fast_ma"] = df["close"].ewm(span=self.fast_window, adjust=False).mean()
            df["slow_ma"] = df["close"].ewm(span=self.slow_window, adjust=False).mean()
        else:
            df["fast_ma"] = df["close"].rolling(window=self.fast_window).mean()
            df["slow_ma"] = df["close"].rolling(window=self.slow_window).mean()

        # Signal: +1 when fast > slow, -1 when fast < slow
        df["signal"] = Signal.FLAT
        mask = df["fast_ma"].notna() & df["slow_ma"].notna()
        df.loc[mask & (df["fast_ma"] > df["slow_ma"]), "signal"] = Signal.LONG
        df.loc[mask & (df["fast_ma"] <= df["slow_ma"]), "signal"] = Signal.SHORT

        # Track crossover points for visualization
        df["crossover"] = 0
        prev_signal = df["signal"].shift(1)
        df.loc[(df["signal"] == Signal.LONG) & (prev_signal == Signal.SHORT), "crossover"] = 1   # golden cross
        df.loc[(df["signal"] == Signal.SHORT) & (prev_signal == Signal.LONG), "crossover"] = -1   # death cross

        return df
