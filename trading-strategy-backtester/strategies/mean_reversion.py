"""
Mean Reversion Strategy (Z-Score Based)

This strategy assumes that asset prices tend to revert to their historical
mean. It uses the Z-score (number of standard deviations from the mean)
to identify overbought and oversold conditions.

Trading logic:
  - BUY  when Z-score < -entry_z  (price significantly below mean → oversold)
  - SELL when Z-score > +entry_z  (price significantly above mean → overbought)
  - EXIT when Z-score crosses back within ±exit_z (price reverted to mean)

Works best on assets with strong mean-reverting characteristics
(e.g., ETFs, indices, pairs spreads).
"""

import pandas as pd
import numpy as np
from strategies.base import Strategy, Signal


class MeanReversionStrategy(Strategy):
    """
    Z-score mean reversion strategy.

    Parameters:
        window: rolling lookback for mean and std (default: 60)
        entry_z: Z-score threshold for entry (default: 2.0)
        exit_z: Z-score threshold for exit (default: 0.5)
    """

    def __init__(self, window: int = 60, entry_z: float = 2.0, exit_z: float = 0.5):
        super().__init__(
            name=f"Mean Reversion (Z-score, window={window})",
            description="Z-score based mean reversion strategy",
        )
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        df = data.copy()

        df["rolling_mean"] = df["close"].rolling(window=self.window).mean()
        df["rolling_std"] = df["close"].rolling(window=self.window).std()
        df["z_score"] = (df["close"] - df["rolling_mean"]) / df["rolling_std"]

        position = Signal.FLAT
        signals = []

        for i in range(len(df)):
            if pd.isna(df["z_score"].iloc[i]):
                signals.append(Signal.FLAT)
                continue

            z = df["z_score"].iloc[i]

            if z < -self.entry_z and position != Signal.LONG:
                position = Signal.LONG
            elif z > self.entry_z and position != Signal.SHORT:
                position = Signal.SHORT
            elif abs(z) < self.exit_z and position != Signal.FLAT:
                position = Signal.FLAT

            signals.append(position)

        df["signal"] = signals
        return df
