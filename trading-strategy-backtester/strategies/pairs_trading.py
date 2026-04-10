"""
Sector-Based Pairs Trading Strategy (Statistical Arbitrage)

Pairs trading exploits the mean-reverting relationship between two
correlated assets in the same sector. The algorithm:

  1. Compute the price ratio (or spread) between two assets
  2. Calculate the Z-score of the spread using a rolling window
  3. When the Z-score exceeds a threshold:
     - Z > +threshold → spread is too wide → short Asset A, long Asset B
     - Z < -threshold → spread is too narrow → long Asset A, short Asset B
  4. Exit when Z-score returns near zero

This is a market-neutral strategy: profits come from the convergence
of the spread, not from the direction of the overall market.
"""

import pandas as pd
import numpy as np
from strategies.base import Strategy, Signal


class PairsTradingStrategy(Strategy):
    """
    Statistical arbitrage pairs trading strategy.

    Trades the spread between two correlated assets using Z-score
    thresholds for entry and exit.

    Parameters:
        window: rolling lookback for Z-score calculation (default: 60)
        entry_z: Z-score threshold to enter a trade (default: 2.0)
        exit_z: Z-score threshold to exit a trade (default: 0.5)
    """

    def __init__(self, window: int = 60, entry_z: float = 2.0, exit_z: float = 0.5):
        super().__init__(
            name=f"Pairs Trading (window={window}, entry={entry_z}σ)",
            description="Statistical arbitrage on correlated asset pairs",
        )
        self.window = window
        self.entry_z = entry_z
        self.exit_z = exit_z

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Expects a DataFrame with columns 'close_a' and 'close_b' for the two assets.
        Returns signals for Asset A (+1 = long A / short B, -1 = short A / long B).
        """
        df = data.copy()

        df["ratio"] = df["close_a"] / df["close_b"]
        df["ratio_mean"] = df["ratio"].rolling(window=self.window).mean()
        df["ratio_std"] = df["ratio"].rolling(window=self.window).std()
        df["z_score"] = (df["ratio"] - df["ratio_mean"]) / df["ratio_std"]

        # Spread for visualization
        df["spread"] = df["close_a"] - df["close_b"]

        df["signal"] = Signal.FLAT

        position = Signal.FLAT
        signals = []

        for i in range(len(df)):
            if pd.isna(df["z_score"].iloc[i]):
                signals.append(Signal.FLAT)
                continue

            z = df["z_score"].iloc[i]

            if z > self.entry_z and position != Signal.SHORT:
                # Spread too wide: short A, long B
                position = Signal.SHORT
            elif z < -self.entry_z and position != Signal.LONG:
                # Spread too narrow: long A, short B
                position = Signal.LONG
            elif abs(z) < self.exit_z and position != Signal.FLAT:
                position = Signal.FLAT

            signals.append(position)

        df["signal"] = signals

        # For P&L: we use the spread return, not a single asset
        df["spread_return"] = df["ratio"].pct_change()

        return df

    def compute_hedge_ratio(self, data: pd.DataFrame) -> float:
        """
        Compute the OLS hedge ratio β: close_a = α + β * close_b + ε.
        Used to determine position sizing for dollar-neutral execution.
        """
        from numpy.polynomial.polynomial import polyfit
        mask = data[["close_a", "close_b"]].dropna().index
        b, m = polyfit(data.loc[mask, "close_b"], data.loc[mask, "close_a"], 1)
        return m
