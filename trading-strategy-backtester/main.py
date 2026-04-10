#!/usr/bin/env python3
"""
Trading Strategy Backtester — Demo Script

Runs four trading strategies on historical (or synthetic) data,
backtests each one, prints performance metrics, and generates
visualization plots.

Usage:
    python main.py                    # use synthetic data (no internet needed)
    python main.py --live             # fetch real data from Yahoo Finance
    python main.py --save-plots       # save plots as PNG to docs/
    python main.py --live --save-plots # live data + save plots
"""

import argparse
import sys
import os

from strategies import (
    BollingerBandStrategy,
    PairsTradingStrategy,
    MovingAverageCrossover,
    MeanReversionStrategy,
)
from backtester import BacktestEngine, DataLoader
from visualization import BacktestVisualizer as viz


SEPARATOR = "=" * 65


def print_header(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def print_metrics(result):
    """Print a formatted metrics table."""
    m = result.metrics
    print(f"\n  {'Metric':<28} {'Value':>12}")
    print(f"  {'-' * 40}")
    print(f"  {'Total Return':<28} {m['total_return']:>11.2%}")
    print(f"  {'Benchmark Return':<28} {m['benchmark_return']:>11.2%}")
    print(f"  {'Annualized Return':<28} {m['annualized_return']:>11.2%}")
    print(f"  {'Annualized Volatility':<28} {m['annualized_volatility']:>11.2%}")
    print(f"  {'Sharpe Ratio':<28} {m['sharpe_ratio']:>11.2f}")
    print(f"  {'Sortino Ratio':<28} {m['sortino_ratio']:>11.2f}")
    print(f"  {'Max Drawdown':<28} {m['max_drawdown']:>11.2%}")
    print(f"  {'Calmar Ratio':<28} {m['calmar_ratio']:>11.2f}")
    print(f"  {'Information Ratio':<28} {m['information_ratio']:>11.2f}")
    print(f"  {'Win Rate':<28} {m['win_rate']:>11.1%}")
    print(f"  {'Profit Factor':<28} {m['profit_factor']:>11.2f}")
    print(f"  {'Total Trades':<28} {m['total_trades']:>11}")
    print(f"  {'Avg Trade Return':<28} {m['avg_trade_return']:>11.2%}")
    print(f"  {'Max Consec. Losses':<28} {m['max_consecutive_losses']:>11}")
    print(f"\n  Portfolio: ${result.initial_capital:,.0f} → ${result.final_value:,.0f}")
    print(f"  Benchmark: ${result.initial_capital:,.0f} → ${result.benchmark_final:,.0f}")


def main():
    parser = argparse.ArgumentParser(description="Trading Strategy Backtester")
    parser.add_argument("--live", action="store_true",
                        help="Fetch real market data from Yahoo Finance")
    parser.add_argument("--save-plots", action="store_true",
                        help="Save plots to docs/")
    args = parser.parse_args()

    save = args.save_plots
    if save:
        os.makedirs("docs", exist_ok=True)
    prefix = "docs/" if save else None

    engine = BacktestEngine(initial_capital=100_000, commission_pct=0.001)

    # Load data
    if args.live:
        print("\n  Fetching live market data from Yahoo Finance...")
        data_single = DataLoader.from_yfinance("SPY", "2018-01-01", "2024-12-31")
        data_pair = DataLoader.from_yfinance_pair("XOM", "CVX", "2018-01-01", "2024-12-31")
        asset_label = "SPY (2018-2024)"
        pair_label = "XOM vs CVX (2018-2024)"
    else:
        print("\n  Using synthetic data (run with --live for real market data)")
        data_single = DataLoader.generate_synthetic(n_days=1500, seed=42)
        data_pair = DataLoader.generate_synthetic_pair(n_days=1500, seed=42)
        asset_label = "Synthetic Asset (1500 days)"
        pair_label = "Synthetic Correlated Pair"

    results = []

    # --- Strategy 1: Bollinger Bands ---
    print_header(f"STRATEGY 1: BOLLINGER BANDS — {asset_label}")
    bb = BollingerBandStrategy(window=20, num_std=2.0)
    result_bb = engine.run(bb, data_single)
    print_metrics(result_bb)
    results.append(result_bb)

    if save:
        viz.plot_equity_curve(result_bb, f"{prefix}bb_equity.png")
        viz.plot_signals(result_bb, save_path=f"{prefix}bb_signals.png")
        viz.plot_drawdown(result_bb, f"{prefix}bb_drawdown.png")
        viz.plot_trade_distribution(result_bb, f"{prefix}bb_trades.png")
        viz.plot_monthly_returns(result_bb, f"{prefix}bb_monthly.png")
        print("\n  Plots saved to docs/")

    # --- Strategy 2: Moving Average Crossover ---
    print_header(f"STRATEGY 2: MA CROSSOVER (50/200) — {asset_label}")
    ma = MovingAverageCrossover(fast_window=50, slow_window=200)
    result_ma = engine.run(ma, data_single)
    print_metrics(result_ma)
    results.append(result_ma)

    if save:
        viz.plot_equity_curve(result_ma, f"{prefix}ma_equity.png")
        viz.plot_signals(result_ma, save_path=f"{prefix}ma_signals.png")
        viz.plot_drawdown(result_ma, f"{prefix}ma_drawdown.png")
        viz.plot_rolling_sharpe(result_ma, save_path=f"{prefix}ma_rolling_sharpe.png")
        print("\n  Plots saved to docs/")

    # --- Strategy 3: Mean Reversion ---
    print_header(f"STRATEGY 3: MEAN REVERSION (Z-SCORE) — {asset_label}")
    mr = MeanReversionStrategy(window=60, entry_z=2.0, exit_z=0.5)
    result_mr = engine.run(mr, data_single)
    print_metrics(result_mr)
    results.append(result_mr)

    if save:
        viz.plot_equity_curve(result_mr, f"{prefix}mr_equity.png")
        viz.plot_signals(result_mr, save_path=f"{prefix}mr_signals.png")
        viz.plot_metrics_table(result_mr, f"{prefix}mr_metrics.png")
        print("\n  Plots saved to docs/")

    # --- Strategy 4: Pairs Trading ---
    print_header(f"STRATEGY 4: PAIRS TRADING — {pair_label}")
    pt = PairsTradingStrategy(window=60, entry_z=2.0, exit_z=0.5)
    result_pt = engine.run_pairs(pt, data_pair)
    print_metrics(result_pt)
    results.append(result_pt)

    if save:
        viz.plot_equity_curve(result_pt, f"{prefix}pt_equity.png")
        viz.plot_pairs_signals(result_pt, save_path=f"{prefix}pt_signals.png")
        viz.plot_drawdown(result_pt, f"{prefix}pt_drawdown.png")
        print("\n  Plots saved to docs/")

    # --- Comparison ---
    if save:
        viz.plot_strategy_comparison(results, f"{prefix}comparison.png")

    print_header("STRATEGY COMPARISON SUMMARY")
    print(f"\n  {'Strategy':<35} {'Return':>10} {'Sharpe':>8} {'MaxDD':>10} {'Trades':>8}")
    print(f"  {'-' * 71}")
    for r in results:
        m = r.metrics
        print(f"  {r.strategy_name:<35} {m['total_return']:>9.2%} "
              f"{m['sharpe_ratio']:>7.2f} {m['max_drawdown']:>9.2%} "
              f"{m['total_trades']:>7}")

    print(f"\n  {'Buy & Hold':<35} {results[0].metrics['benchmark_return']:>9.2%}")
    print()


if __name__ == "__main__":
    main()
