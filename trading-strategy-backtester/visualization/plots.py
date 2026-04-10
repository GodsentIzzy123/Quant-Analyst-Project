"""
Backtesting Visualization Suite

Generates publication-quality plots for strategy analysis:
  - Equity curve (strategy vs benchmark)
  - Drawdown chart
  - Signal overlay on price chart
  - Rolling Sharpe ratio
  - Trade distribution
  - Monthly returns heatmap
  - Strategy comparison dashboard
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker
from backtester.engine import BacktestResult
from backtester.metrics import PerformanceMetrics


def _set_style():
    plt.rcParams.update({
        "figure.figsize": (12, 6),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


class BacktestVisualizer:
    """Generate analysis plots from backtest results."""

    @staticmethod
    def plot_equity_curve(result: BacktestResult, save_path: str = None):
        """Strategy equity vs buy-and-hold benchmark."""
        _set_style()
        fig, ax = plt.subplots(figsize=(14, 6))

        df = result.data
        ax.plot(df.index, df["strategy_equity"], label=result.strategy_name,
                linewidth=2, color="#2196F3")
        ax.plot(df.index, df["benchmark_equity"], label="Buy & Hold",
                linewidth=1.5, color="gray", alpha=0.7)

        ax.fill_between(df.index, df["strategy_equity"], df["benchmark_equity"],
                        where=df["strategy_equity"] >= df["benchmark_equity"],
                        alpha=0.1, color="green")
        ax.fill_between(df.index, df["strategy_equity"], df["benchmark_equity"],
                        where=df["strategy_equity"] < df["benchmark_equity"],
                        alpha=0.1, color="red")

        ax.set_title(f"Equity Curve — {result.strategy_name}")
        ax.set_ylabel("Portfolio Value ($)")
        ax.set_xlabel("Date")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
        ax.legend(loc="upper left")

        final_strat = result.final_value
        final_bench = result.benchmark_final
        ax.annotate(f"${final_strat:,.0f}", xy=(df.index[-1], final_strat),
                    fontsize=10, color="#2196F3", fontweight="bold",
                    xytext=(10, 0), textcoords="offset points")

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_drawdown(result: BacktestResult, save_path: str = None):
        """Drawdown chart showing underwater periods."""
        _set_style()
        fig, ax = plt.subplots(figsize=(14, 4))

        dd = PerformanceMetrics.drawdown_series(result.data["strategy_returns"])
        ax.fill_between(dd.index, dd.values, 0, color="#F44336", alpha=0.4)
        ax.plot(dd.index, dd.values, color="#F44336", linewidth=0.8)

        mdd = result.metrics["max_drawdown"]
        ax.axhline(y=mdd, color="darkred", linestyle="--", linewidth=1,
                    label=f"Max Drawdown: {mdd:.1%}")

        ax.set_title(f"Drawdown — {result.strategy_name}")
        ax.set_ylabel("Drawdown")
        ax.set_xlabel("Date")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=0))
        ax.legend()

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_signals(result: BacktestResult, price_col: str = "close",
                     save_path: str = None):
        """Price chart with buy/sell signal overlays."""
        _set_style()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                        gridspec_kw={"height_ratios": [3, 1]},
                                        sharex=True)

        df = result.data
        ax1.plot(df.index, df[price_col], color="black", linewidth=1, label="Price")

        if "sma" in df.columns:
            ax1.plot(df.index, df["sma"], color="blue", linewidth=1, alpha=0.7, label="SMA")
        if "upper_band" in df.columns:
            ax1.plot(df.index, df["upper_band"], color="red", linewidth=0.8,
                     linestyle="--", alpha=0.6, label="Upper Band")
            ax1.plot(df.index, df["lower_band"], color="green", linewidth=0.8,
                     linestyle="--", alpha=0.6, label="Lower Band")
            ax1.fill_between(df.index, df["upper_band"], df["lower_band"],
                             alpha=0.05, color="blue")
        if "fast_ma" in df.columns:
            ax1.plot(df.index, df["fast_ma"], color="orange", linewidth=1.2,
                     label="Fast MA")
            ax1.plot(df.index, df["slow_ma"], color="purple", linewidth=1.2,
                     label="Slow MA")

        # Mark signal changes
        signal_changes = df["signal"].diff().fillna(0)
        buys = df[signal_changes > 0]
        sells = df[signal_changes < 0]

        ax1.scatter(buys.index, buys[price_col], marker="^", color="green",
                    s=80, zorder=5, label="Buy", alpha=0.8)
        ax1.scatter(sells.index, sells[price_col], marker="v", color="red",
                    s=80, zorder=5, label="Sell", alpha=0.8)

        ax1.set_title(f"Trading Signals — {result.strategy_name}")
        ax1.set_ylabel("Price ($)")
        ax1.legend(loc="upper left", fontsize=9, ncol=2)

        # Position subplot
        ax2.fill_between(df.index, df["signal"], 0,
                         where=df["signal"] > 0, alpha=0.4, color="green", label="Long")
        ax2.fill_between(df.index, df["signal"], 0,
                         where=df["signal"] < 0, alpha=0.4, color="red", label="Short")
        ax2.set_ylabel("Position")
        ax2.set_xlabel("Date")
        ax2.set_ylim(-1.5, 1.5)
        ax2.legend(loc="upper left")

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_pairs_signals(result: BacktestResult, save_path: str = None):
        """Pairs trading: Z-score with entry/exit bands and signals."""
        _set_style()
        fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True,
                                  gridspec_kw={"height_ratios": [2, 2, 1]})

        df = result.data

        # Normalized prices
        ax = axes[0]
        norm_a = df["close_a"] / df["close_a"].iloc[0] * 100
        norm_b = df["close_b"] / df["close_b"].iloc[0] * 100
        ax.plot(df.index, norm_a, label="Asset A", linewidth=1.5)
        ax.plot(df.index, norm_b, label="Asset B", linewidth=1.5)
        ax.set_title(f"Pairs Trading — {result.strategy_name}")
        ax.set_ylabel("Normalized Price")
        ax.legend()

        # Z-score with bands
        ax = axes[1]
        if "z_score" in df.columns:
            ax.plot(df.index, df["z_score"], color="black", linewidth=1)
            ax.axhline(y=2.0, color="red", linestyle="--", alpha=0.6, label="Entry ±2σ")
            ax.axhline(y=-2.0, color="red", linestyle="--", alpha=0.6)
            ax.axhline(y=0.5, color="green", linestyle=":", alpha=0.6, label="Exit ±0.5σ")
            ax.axhline(y=-0.5, color="green", linestyle=":", alpha=0.6)
            ax.axhline(y=0, color="gray", linewidth=0.5)
            ax.fill_between(df.index, -0.5, 0.5, alpha=0.05, color="green")
        ax.set_ylabel("Z-Score")
        ax.legend()

        # Position
        ax = axes[2]
        ax.fill_between(df.index, df["signal"], 0,
                         where=df["signal"] > 0, alpha=0.4, color="green", label="Long spread")
        ax.fill_between(df.index, df["signal"], 0,
                         where=df["signal"] < 0, alpha=0.4, color="red", label="Short spread")
        ax.set_ylabel("Position")
        ax.set_xlabel("Date")
        ax.legend()

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_monthly_returns(result: BacktestResult, save_path: str = None):
        """Monthly returns heatmap."""
        _set_style()
        df = result.data.copy()
        df["year"] = df.index.year
        df["month"] = df.index.month

        monthly = df.groupby(["year", "month"])["strategy_returns"].apply(
            lambda x: (1 + x).prod() - 1
        ).unstack()
        monthly.columns = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                           "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][:len(monthly.columns)]

        fig, ax = plt.subplots(figsize=(14, max(4, len(monthly) * 0.6 + 1)))
        im = ax.imshow(monthly.values, cmap="RdYlGn", aspect="auto",
                        vmin=-0.1, vmax=0.1)

        ax.set_xticks(range(len(monthly.columns)))
        ax.set_xticklabels(monthly.columns)
        ax.set_yticks(range(len(monthly.index)))
        ax.set_yticklabels(monthly.index)

        for i in range(len(monthly.index)):
            for j in range(len(monthly.columns)):
                val = monthly.iloc[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.1%}", ha="center", va="center",
                            fontsize=9, color="black" if abs(val) < 0.05 else "white")

        ax.set_title(f"Monthly Returns — {result.strategy_name}")
        fig.colorbar(im, ax=ax, label="Return", format=mticker.PercentFormatter(xmax=1))

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_rolling_sharpe(result: BacktestResult, window: int = 63,
                            save_path: str = None):
        """Rolling Sharpe ratio over time (default 63-day ≈ quarterly)."""
        _set_style()
        fig, ax = plt.subplots(figsize=(14, 4))

        returns = result.data["strategy_returns"]
        rolling_mean = returns.rolling(window).mean() * 252
        rolling_std = returns.rolling(window).std() * np.sqrt(252)
        rolling_sharpe = rolling_mean / rolling_std

        ax.plot(rolling_sharpe.index, rolling_sharpe, color="#2196F3", linewidth=1.5)
        ax.axhline(y=0, color="black", linewidth=0.5)
        ax.axhline(y=1, color="green", linestyle="--", alpha=0.5, label="Sharpe = 1")
        ax.axhline(y=-1, color="red", linestyle="--", alpha=0.5, label="Sharpe = -1")
        ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0,
                        where=rolling_sharpe > 0, alpha=0.1, color="green")
        ax.fill_between(rolling_sharpe.index, rolling_sharpe, 0,
                        where=rolling_sharpe < 0, alpha=0.1, color="red")

        ax.set_title(f"Rolling {window}-Day Sharpe Ratio — {result.strategy_name}")
        ax.set_ylabel("Sharpe Ratio")
        ax.set_xlabel("Date")
        ax.legend()

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_trade_distribution(result: BacktestResult, save_path: str = None):
        """Histogram of individual trade returns."""
        _set_style()
        closed_trades = [t for t in result.trades if t.return_pct is not None]
        if not closed_trades:
            return

        returns = [t.return_pct for t in closed_trades]
        wins = [r for r in returns if r > 0]
        losses = [r for r in returns if r <= 0]

        fig, ax = plt.subplots(figsize=(10, 5))
        bins = np.linspace(min(returns) - 0.01, max(returns) + 0.01, 30)

        ax.hist(wins, bins=bins, color="green", alpha=0.6, label=f"Wins ({len(wins)})")
        ax.hist(losses, bins=bins, color="red", alpha=0.6, label=f"Losses ({len(losses)})")
        ax.axvline(x=np.mean(returns), color="blue", linestyle="--",
                   label=f"Avg: {np.mean(returns):.2%}")
        ax.axvline(x=0, color="black", linewidth=0.5)

        ax.set_title(f"Trade Return Distribution — {result.strategy_name}")
        ax.set_xlabel("Return per Trade")
        ax.set_ylabel("Count")
        ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1, decimals=1))
        ax.legend()

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_strategy_comparison(results: list[BacktestResult],
                                 save_path: str = None):
        """Compare multiple strategies on key metrics."""
        _set_style()
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        names = [r.strategy_name for r in results]
        x = np.arange(len(names))

        # Total Return
        ax = axes[0]
        returns = [r.metrics["total_return"] for r in results]
        colors = ["green" if r > 0 else "red" for r in returns]
        bars = ax.bar(x, returns, color=colors, alpha=0.7)
        ax.bar_label(bars, fmt="{:.1%}", padding=3)
        ax.set_title("Total Return")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
        ax.axhline(y=0, color="black", linewidth=0.5)

        # Sharpe Ratio
        ax = axes[1]
        sharpes = [r.metrics["sharpe_ratio"] for r in results]
        colors = ["#2196F3" if s > 0 else "#FF9800" for s in sharpes]
        bars = ax.bar(x, sharpes, color=colors, alpha=0.7)
        ax.bar_label(bars, fmt="{:.2f}", padding=3)
        ax.set_title("Sharpe Ratio")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.axhline(y=0, color="black", linewidth=0.5)

        # Max Drawdown
        ax = axes[2]
        mdd = [abs(r.metrics["max_drawdown"]) for r in results]
        bars = ax.bar(x, mdd, color="#F44336", alpha=0.7)
        ax.bar_label(bars, fmt="{:.1%}", padding=3)
        ax.set_title("Max Drawdown")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))

        plt.suptitle("Strategy Comparison", fontsize=16, y=1.02)
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    @staticmethod
    def plot_metrics_table(result: BacktestResult, save_path: str = None):
        """Render key metrics as a styled table figure."""
        _set_style()
        m = result.metrics

        rows = [
            ["Total Return", f"{m['total_return']:.2%}"],
            ["Benchmark Return", f"{m['benchmark_return']:.2%}"],
            ["Annualized Return", f"{m['annualized_return']:.2%}"],
            ["Annualized Volatility", f"{m['annualized_volatility']:.2%}"],
            ["Sharpe Ratio", f"{m['sharpe_ratio']:.2f}"],
            ["Sortino Ratio", f"{m['sortino_ratio']:.2f}"],
            ["Max Drawdown", f"{m['max_drawdown']:.2%}"],
            ["Calmar Ratio", f"{m['calmar_ratio']:.2f}"],
            ["Win Rate", f"{m['win_rate']:.1%}"],
            ["Profit Factor", f"{m['profit_factor']:.2f}"],
            ["Total Trades", f"{m['total_trades']}"],
            ["Avg Trade Return", f"{m['avg_trade_return']:.2%}"],
        ]

        fig, ax = plt.subplots(figsize=(6, 5))
        ax.axis("off")

        table = ax.table(
            cellText=rows,
            colLabels=["Metric", "Value"],
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        table.scale(1.2, 1.5)

        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#2196F3")
                cell.set_text_props(color="white", fontweight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#f5f5f5")

        ax.set_title(f"Performance Summary — {result.strategy_name}",
                     pad=20, fontsize=14)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
