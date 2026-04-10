"""
Backtesting Engine

Simulates strategy execution on historical data with realistic constraints:
  - Transaction costs (configurable commission per trade)
  - Slippage modeling
  - Position tracking and cash management
  - Benchmark comparison (buy-and-hold)

The engine takes signals from any Strategy subclass and computes the
resulting equity curve, returns, and trade log.
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from strategies.base import Strategy, Signal
from backtester.metrics import PerformanceMetrics


@dataclass
class Trade:
    """Record of a single trade."""
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    direction: int        # +1 long, -1 short
    entry_price: float
    exit_price: Optional[float]
    shares: float
    pnl: Optional[float] = None
    return_pct: Optional[float] = None


@dataclass
class BacktestResult:
    """Complete results from a backtest run."""
    strategy_name: str
    data: pd.DataFrame                # full DataFrame with signals, returns, equity
    trades: list[Trade]
    metrics: dict
    initial_capital: float
    final_value: float
    benchmark_final: float


class BacktestEngine:
    """
    Vectorized backtesting engine with transaction cost modeling.

    Runs a strategy on historical data and produces an equity curve,
    trade log, and comprehensive performance metrics.
    """

    def __init__(self, initial_capital: float = 100_000,
                 commission_pct: float = 0.001,
                 slippage_pct: float = 0.0005):
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct   # 0.1% per trade (10 bps)
        self.slippage_pct = slippage_pct       # 0.05% slippage

    def run(self, strategy: Strategy, data: pd.DataFrame,
            price_col: str = "close") -> BacktestResult:
        """
        Execute a backtest.

        Args:
            strategy: Strategy instance with generate_signals()
            data: DataFrame with OHLCV data
            price_col: column to use for execution prices

        Returns:
            BacktestResult with equity curve, trades, and metrics
        """
        signals_df = strategy.generate_signals(data)
        return self._simulate(signals_df, strategy.name, price_col)

    def run_pairs(self, strategy: Strategy, data: pd.DataFrame) -> BacktestResult:
        """
        Execute a backtest for pairs trading strategies.
        Uses spread returns instead of single-asset returns.
        """
        signals_df = strategy.generate_signals(data)
        return self._simulate_pairs(signals_df, strategy.name)

    def _simulate(self, df: pd.DataFrame, strategy_name: str,
                  price_col: str = "close") -> BacktestResult:
        """Core simulation loop."""
        df = df.copy()
        df["returns"] = df[price_col].pct_change().fillna(0)

        # Position changes trigger transaction costs
        df["position"] = df["signal"]
        df["position_change"] = df["position"].diff().fillna(0).abs()
        df["transaction_cost"] = df["position_change"] * (self.commission_pct + self.slippage_pct)

        # Strategy returns: position * asset return - costs
        df["strategy_returns"] = (
            df["position"].shift(1).fillna(0) * df["returns"]
            - df["transaction_cost"]
        )

        # Equity curves
        df["strategy_equity"] = self.initial_capital * (1 + df["strategy_returns"]).cumprod()
        df["benchmark_equity"] = self.initial_capital * (1 + df["returns"]).cumprod()

        # Cumulative returns
        df["strategy_cumulative"] = (1 + df["strategy_returns"]).cumprod() - 1
        df["benchmark_cumulative"] = (1 + df["returns"]).cumprod() - 1

        # Extract trades
        trades = self._extract_trades(df, price_col)

        # Compute metrics
        metrics = PerformanceMetrics.compute_all(
            df["strategy_returns"],
            df["returns"],
            trades,
        )

        return BacktestResult(
            strategy_name=strategy_name,
            data=df,
            trades=trades,
            metrics=metrics,
            initial_capital=self.initial_capital,
            final_value=float(df["strategy_equity"].iloc[-1]),
            benchmark_final=float(df["benchmark_equity"].iloc[-1]),
        )

    def _simulate_pairs(self, df: pd.DataFrame, strategy_name: str) -> BacktestResult:
        """Simulation for pairs trading using spread returns."""
        df = df.copy()

        if "spread_return" not in df.columns:
            df["spread_return"] = (df["close_a"] / df["close_b"]).pct_change().fillna(0)

        df["returns"] = df["spread_return"]
        df["position"] = df["signal"]
        df["position_change"] = df["position"].diff().fillna(0).abs()
        df["transaction_cost"] = df["position_change"] * (self.commission_pct + self.slippage_pct)

        df["strategy_returns"] = (
            df["position"].shift(1).fillna(0) * df["returns"]
            - df["transaction_cost"]
        )

        # Benchmark: buy-and-hold Asset A
        df["benchmark_returns"] = df["close_a"].pct_change().fillna(0)
        df["strategy_equity"] = self.initial_capital * (1 + df["strategy_returns"]).cumprod()
        df["benchmark_equity"] = self.initial_capital * (1 + df["benchmark_returns"]).cumprod()
        df["strategy_cumulative"] = (1 + df["strategy_returns"]).cumprod() - 1
        df["benchmark_cumulative"] = (1 + df["benchmark_returns"]).cumprod() - 1

        trades = self._extract_trades_pairs(df)

        metrics = PerformanceMetrics.compute_all(
            df["strategy_returns"],
            df["benchmark_returns"],
            trades,
        )

        return BacktestResult(
            strategy_name=strategy_name,
            data=df,
            trades=trades,
            metrics=metrics,
            initial_capital=self.initial_capital,
            final_value=float(df["strategy_equity"].iloc[-1]),
            benchmark_final=float(df["benchmark_equity"].iloc[-1]),
        )

    def _extract_trades(self, df: pd.DataFrame, price_col: str) -> list[Trade]:
        """Extract individual trades from signal changes."""
        trades = []
        current_trade = None

        for i in range(1, len(df)):
            prev_pos = df["position"].iloc[i - 1]
            curr_pos = df["position"].iloc[i]

            if prev_pos != curr_pos:
                # Close existing trade
                if current_trade is not None:
                    current_trade.exit_date = df.index[i]
                    current_trade.exit_price = df[price_col].iloc[i]
                    current_trade.pnl = (
                        current_trade.direction
                        * (current_trade.exit_price - current_trade.entry_price)
                        * current_trade.shares
                    )
                    current_trade.return_pct = (
                        current_trade.direction
                        * (current_trade.exit_price / current_trade.entry_price - 1)
                    )
                    trades.append(current_trade)
                    current_trade = None

                # Open new trade
                if curr_pos != Signal.FLAT:
                    shares = self.initial_capital / df[price_col].iloc[i]
                    current_trade = Trade(
                        entry_date=df.index[i],
                        exit_date=None,
                        direction=int(curr_pos),
                        entry_price=df[price_col].iloc[i],
                        exit_price=None,
                        shares=shares,
                    )

        return trades

    def _extract_trades_pairs(self, df: pd.DataFrame) -> list[Trade]:
        """Extract trades for pairs strategies using spread price."""
        trades = []
        current_trade = None

        for i in range(1, len(df)):
            prev_pos = df["position"].iloc[i - 1]
            curr_pos = df["position"].iloc[i]

            if prev_pos != curr_pos:
                if current_trade is not None:
                    current_trade.exit_date = df.index[i]
                    current_trade.exit_price = df["ratio"].iloc[i]
                    current_trade.pnl = (
                        current_trade.direction
                        * (current_trade.exit_price - current_trade.entry_price)
                        * current_trade.shares
                    )
                    current_trade.return_pct = (
                        current_trade.direction
                        * (current_trade.exit_price / current_trade.entry_price - 1)
                    )
                    trades.append(current_trade)
                    current_trade = None

                if curr_pos != Signal.FLAT:
                    current_trade = Trade(
                        entry_date=df.index[i],
                        exit_date=None,
                        direction=int(curr_pos),
                        entry_price=df["ratio"].iloc[i],
                        exit_price=None,
                        shares=self.initial_capital / df["close_a"].iloc[i],
                    )

        return trades
