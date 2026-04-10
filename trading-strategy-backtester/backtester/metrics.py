"""
Performance Metrics for Strategy Evaluation

Computes standard quantitative finance performance metrics that
institutional investors and quant firms use to evaluate strategies:

  - Sharpe Ratio: risk-adjusted return (excess return / volatility)
  - Sortino Ratio: like Sharpe but only penalizes downside volatility
  - Maximum Drawdown: largest peak-to-trough decline
  - Calmar Ratio: annualized return / max drawdown
  - Win Rate: percentage of profitable trades
  - Profit Factor: gross profits / gross losses
  - Information Ratio: alpha relative to tracking error vs benchmark
"""

import numpy as np
import pandas as pd
from typing import Optional

TRADING_DAYS = 252


class PerformanceMetrics:
    """Static methods for computing strategy performance metrics."""

    @staticmethod
    def annualized_return(returns: pd.Series) -> float:
        total_return = (1 + returns).prod()
        n_years = len(returns) / TRADING_DAYS
        if n_years <= 0 or total_return <= 0:
            return 0.0
        return float(total_return ** (1 / n_years) - 1)

    @staticmethod
    def annualized_volatility(returns: pd.Series) -> float:
        return float(returns.std() * np.sqrt(TRADING_DAYS))

    @staticmethod
    def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.04) -> float:
        """Annualized Sharpe ratio. Uses daily risk-free rate conversion."""
        excess = returns - risk_free_rate / TRADING_DAYS
        vol = returns.std()
        if vol == 0:
            return 0.0
        return float(excess.mean() / vol * np.sqrt(TRADING_DAYS))

    @staticmethod
    def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.04) -> float:
        """Like Sharpe, but uses only downside deviation."""
        excess = returns - risk_free_rate / TRADING_DAYS
        downside = returns[returns < 0].std()
        if downside == 0 or np.isnan(downside):
            return 0.0
        return float(excess.mean() / downside * np.sqrt(TRADING_DAYS))

    @staticmethod
    def max_drawdown(returns: pd.Series) -> float:
        """Maximum peak-to-trough drawdown."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max
        return float(drawdown.min())

    @staticmethod
    def drawdown_series(returns: pd.Series) -> pd.Series:
        """Full drawdown time series."""
        cumulative = (1 + returns).cumprod()
        running_max = cumulative.cummax()
        return (cumulative - running_max) / running_max

    @staticmethod
    def calmar_ratio(returns: pd.Series) -> float:
        """Annualized return / |max drawdown|."""
        mdd = PerformanceMetrics.max_drawdown(returns)
        ann_ret = PerformanceMetrics.annualized_return(returns)
        if mdd == 0:
            return 0.0
        return float(ann_ret / abs(mdd))

    @staticmethod
    def information_ratio(strategy_returns: pd.Series,
                          benchmark_returns: pd.Series) -> float:
        """Alpha / tracking error vs benchmark."""
        active = strategy_returns - benchmark_returns
        tracking_error = active.std()
        if tracking_error == 0:
            return 0.0
        return float(active.mean() / tracking_error * np.sqrt(TRADING_DAYS))

    @staticmethod
    def win_rate(trades: list) -> float:
        """Percentage of trades that were profitable."""
        if not trades:
            return 0.0
        closed = [t for t in trades if t.pnl is not None]
        if not closed:
            return 0.0
        winners = sum(1 for t in closed if t.pnl > 0)
        return float(winners / len(closed))

    @staticmethod
    def profit_factor(trades: list) -> float:
        """Gross profits / gross losses."""
        closed = [t for t in trades if t.pnl is not None]
        gross_profit = sum(t.pnl for t in closed if t.pnl > 0)
        gross_loss = abs(sum(t.pnl for t in closed if t.pnl < 0))
        if gross_loss == 0:
            return float("inf") if gross_profit > 0 else 0.0
        return float(gross_profit / gross_loss)

    @staticmethod
    def avg_trade_return(trades: list) -> float:
        """Average return per trade."""
        closed = [t for t in trades if t.return_pct is not None]
        if not closed:
            return 0.0
        return float(np.mean([t.return_pct for t in closed]))

    @staticmethod
    def max_consecutive_losses(trades: list) -> int:
        """Longest streak of consecutive losing trades."""
        closed = [t for t in trades if t.pnl is not None]
        max_streak = 0
        current = 0
        for t in closed:
            if t.pnl < 0:
                current += 1
                max_streak = max(max_streak, current)
            else:
                current = 0
        return max_streak

    @staticmethod
    def compute_all(strategy_returns: pd.Series,
                    benchmark_returns: pd.Series,
                    trades: list,
                    risk_free_rate: float = 0.04) -> dict:
        """Compute all performance metrics and return as a dictionary."""
        pm = PerformanceMetrics
        return {
            "total_return": float((1 + strategy_returns).prod() - 1),
            "benchmark_return": float((1 + benchmark_returns).prod() - 1),
            "annualized_return": pm.annualized_return(strategy_returns),
            "annualized_volatility": pm.annualized_volatility(strategy_returns),
            "sharpe_ratio": pm.sharpe_ratio(strategy_returns, risk_free_rate),
            "sortino_ratio": pm.sortino_ratio(strategy_returns, risk_free_rate),
            "max_drawdown": pm.max_drawdown(strategy_returns),
            "calmar_ratio": pm.calmar_ratio(strategy_returns),
            "information_ratio": pm.information_ratio(strategy_returns, benchmark_returns),
            "total_trades": len([t for t in trades if t.pnl is not None]),
            "win_rate": pm.win_rate(trades),
            "profit_factor": pm.profit_factor(trades),
            "avg_trade_return": pm.avg_trade_return(trades),
            "max_consecutive_losses": pm.max_consecutive_losses(trades),
        }
