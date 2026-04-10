"""
Bollinger Band Mean-Reversion Strategy

Bollinger Bands consist of:
  - Middle band: N-day simple moving average (SMA)
  - Upper band:  SMA + k * σ  (standard deviations)
  - Lower band:  SMA - k * σ

Trading logic (mean reversion):
  - BUY  when price crosses below the lower band (oversold → expect rebound)
  - SELL when price crosses above the upper band (overbought → expect pullback)
  - EXIT when price returns to the middle band (SMA)

This is a classic mean-reversion strategy that works best in range-bound
markets where prices oscillate around a moving average.
"""

import pandas as pd
import numpy as np
from strategies.base import Strategy, Signal


class BollingerBandStrategy(Strategy):
    """
    Bollinger Band mean-reversion strategy.

    Parameters:
        window: lookback period for SMA and standard deviation (default: 20)
        num_std: number of standard deviations for bands (default: 2.0)
    """

    def __init__(self, window: int = 20, num_std: float = 2.0):
        super().__init__(
            name=f"Bollinger Bands ({window}, {num_std}σ)",
            description="Mean-reversion strategy using Bollinger Band breakouts",
        )
        self.window = window
        self.num_std = num_std

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()

        df["sma"] = df["close"].rolling(window=self.window).mean()
        df["std"] = df["close"].rolling(window=self.window).std()
        df["upper_band"] = df["sma"] + self.num_std * df["std"]
        df["lower_band"] = df["sma"] - self.num_std * df["std"]

        # %B indicator: where price sits relative to the bands (0 = lower, 1 = upper)
        df["pct_b"] = (df["close"] - df["lower_band"]) / (df["upper_band"] - df["lower_band"])

        df["signal"] = Signal.FLAT

        # Vectorized signal generation with position tracking
        position = Signal.FLAT
        signals = []

        for i in range(len(df)):
            if pd.isna(df["sma"].iloc[i]):
                signals.append(Signal.FLAT)
                continue

            price = df["close"].iloc[i]
            lower = df["lower_band"].iloc[i]
            upper = df["upper_band"].iloc[i]
            sma = df["sma"].iloc[i]

            if price < lower and position != Signal.LONG:
                position = Signal.LONG
            elif price > upper and position != Signal.SHORT:
                position = Signal.SHORT
            elif position == Signal.LONG and price >= sma:
                position = Signal.FLAT
            elif position == Signal.SHORT and price <= sma:
                position = Signal.FLAT

            signals.append(position)

        df["signal"] = signals
        return df
