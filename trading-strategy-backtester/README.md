# Trading Strategy Backtester

A Python framework for implementing, backtesting, and evaluating quantitative trading strategies on historical market data. Includes four strategies — **Bollinger Bands**, **Moving Average Crossover**, **Mean Reversion**, and **Pairs Trading** — with a full backtesting engine, performance analytics, and visualization suite.

Built to demonstrate systematic strategy development, backtesting methodology, and quantitative performance evaluation.

---

## Table of Contents

- [Overview](#overview)
- [Strategy Comparison](#strategy-comparison)
- [Strategies Implemented](#strategies-implemented)
  - [Bollinger Bands](#1-bollinger-band-strategy)
  - [Moving Average Crossover](#2-moving-average-crossover)
  - [Mean Reversion](#3-mean-reversion-z-score)
  - [Pairs Trading](#4-sector-based-pairs-trading)
- [Backtesting Engine](#backtesting-engine)
- [Performance Metrics](#performance-metrics)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Concepts](#key-concepts)
- [Testing](#testing)

---

## Overview

Quantitative trading relies on systematic, data-driven strategies rather than discretion. This project implements a complete backtesting pipeline:

1. **Define a strategy** — rules for when to buy, sell, or stay flat
2. **Run it on historical data** — simulate execution with realistic transaction costs
3. **Evaluate performance** — compute risk-adjusted metrics (Sharpe, Sortino, drawdown)
4. **Compare strategies** — identify which approaches work in which market conditions

The framework supports both single-asset strategies and multi-asset statistical arbitrage (pairs trading).

---

## Strategy Comparison

All four strategies backtested side-by-side on synthetic market data:

![Strategy Comparison](docs/comparison.png)

| Strategy | Total Return | Sharpe | Max Drawdown | Trades |
|----------|-------------|--------|-------------|--------|
| Bollinger Bands | -3.1% | -0.09 | -45.4% | 54 |
| MA Crossover (50/200) | -42.8% | -0.29 | -66.0% | 11 |
| **Mean Reversion (Z-score)** | **+103.4%** | **0.49** | **-19.0%** | **28** |
| Pairs Trading | -27.8% | -1.43 | -31.9% | 25 |
| Buy & Hold (benchmark) | +13.5% | — | — | — |

*Results are from synthetic data. Run with `--live` to test on real market data from Yahoo Finance.*

---

## Strategies Implemented

### 1. Bollinger Band Strategy

A **mean-reversion** strategy that trades when price breaks outside the Bollinger Bands (SMA ± 2σ), expecting a rebound back to the mean.

**Trading rules:**
- **Buy** when price drops below the lower band (oversold)
- **Short** when price rises above the upper band (overbought)
- **Exit** when price returns to the SMA (mean)

![Bollinger Band Signals](docs/bb_signals.png)

The chart shows the price (black) with Bollinger Bands (red/green dashed), buy signals (green triangles), sell signals (red triangles), and the position tracker below.

### 2. Moving Average Crossover

A **trend-following** strategy using the classic Golden Cross / Death Cross setup with fast (50-day) and slow (200-day) moving averages.

**Trading rules:**
- **Buy** (Golden Cross) when the fast MA crosses above the slow MA
- **Short** (Death Cross) when the fast MA crosses below the slow MA

![MA Crossover Signals](docs/ma_signals.png)

The rolling Sharpe ratio shows how the strategy's risk-adjusted performance varies over time:

![Rolling Sharpe](docs/ma_rolling_sharpe.png)

### 3. Mean Reversion (Z-Score)

A **statistical** strategy that buys when the Z-score of price (relative to its 60-day rolling mean) drops below -2σ and shorts when it exceeds +2σ, exiting when price reverts to within ±0.5σ.

This was the best-performing strategy, turning $100K into $203K — a **103% return** vs. 13.5% for buy-and-hold:

![Mean Reversion Equity Curve](docs/mr_equity.png)

![Mean Reversion Metrics](docs/mr_metrics.png)

### 4. Sector-Based Pairs Trading

A **market-neutral** statistical arbitrage strategy that trades the spread between two correlated assets. When the spread's Z-score exceeds ±2σ, the strategy bets on convergence.

![Pairs Trading Signals](docs/pt_signals.png)

The three-panel view shows: (1) normalized prices of both assets, (2) the Z-score of their ratio with entry/exit bands, and (3) the resulting positions.

---

## Backtesting Engine

The engine simulates strategy execution with realistic market friction:

- **Transaction costs**: configurable commission (default 0.1% / 10 bps per trade)
- **Slippage**: models execution price impact (default 0.05% / 5 bps)
- **Position tracking**: full long/short/flat position management
- **Equity curve**: tracks portfolio value over time
- **Benchmark**: compares against buy-and-hold
- **Trade log**: records every entry/exit with P&L

### Drawdown Analysis

Drawdown charts show underwater periods — how deep and how long the strategy is below its peak:

![Bollinger Drawdown](docs/bb_drawdown.png)

### Monthly Returns Heatmap

Visualizes return patterns across months and years, making seasonal effects and losing streaks visible at a glance:

![Monthly Returns](docs/bb_monthly.png)

### Trade Distribution

Histogram of individual trade returns showing the win/loss distribution:

![Trade Distribution](docs/bb_trades.png)

---

## Performance Metrics

The backtester computes 14 institutional-grade performance metrics:

| Metric | What It Measures |
|--------|-----------------|
| **Sharpe Ratio** | Risk-adjusted return (excess return / volatility) |
| **Sortino Ratio** | Like Sharpe but only penalizes downside risk |
| **Max Drawdown** | Largest peak-to-trough portfolio decline |
| **Calmar Ratio** | Annual return / max drawdown |
| **Information Ratio** | Alpha relative to tracking error vs benchmark |
| **Win Rate** | Percentage of profitable trades |
| **Profit Factor** | Gross profits / gross losses |
| **Annualized Return** | Compounded annual growth rate |
| **Annualized Volatility** | Standard deviation of returns, annualized |
| **Total Trades** | Number of round-trip trades executed |
| **Avg Trade Return** | Mean return per trade |
| **Max Consecutive Losses** | Longest losing streak |

---

## Installation

```bash
# Clone the repository
git clone https://github.com/GodsentIzzy123/Quant-Analyst-Project.git
cd Quant-Analyst-Project/trading-strategy-backtester

# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, NumPy, Pandas, Matplotlib, yfinance, pytest

---

## Usage

### Run the backtester

```bash
python main.py                      # synthetic data (no internet needed)
python main.py --live               # real market data from Yahoo Finance
python main.py --save-plots         # save all visualization PNGs
python main.py --live --save-plots  # real data + save plots
```

### Use as a library

```python
from strategies import BollingerBandStrategy, PairsTradingStrategy
from backtester import BacktestEngine, DataLoader

# Load data
data = DataLoader.from_yfinance("AAPL", "2020-01-01", "2024-12-31")

# Define strategy
strategy = BollingerBandStrategy(window=20, num_std=2.0)

# Backtest
engine = BacktestEngine(initial_capital=100_000, commission_pct=0.001)
result = engine.run(strategy, data)

# Analyze
print(f"Total Return: {result.metrics['total_return']:.2%}")
print(f"Sharpe Ratio: {result.metrics['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {result.metrics['max_drawdown']:.2%}")
print(f"Win Rate:     {result.metrics['win_rate']:.1%}")

# Visualize
from visualization import BacktestVisualizer as viz
viz.plot_equity_curve(result, save_path="equity.png")
viz.plot_signals(result, save_path="signals.png")
```

### Pairs trading

```python
from strategies import PairsTradingStrategy
from backtester import BacktestEngine, DataLoader

# Fetch correlated pair (same sector)
data = DataLoader.from_yfinance_pair("XOM", "CVX", "2020-01-01", "2024-12-31")

strategy = PairsTradingStrategy(window=60, entry_z=2.0, exit_z=0.5)
engine = BacktestEngine(initial_capital=100_000)
result = engine.run_pairs(strategy, data)

print(f"Hedge Ratio: {strategy.compute_hedge_ratio(data):.4f}")
```

---

## Project Structure

```
trading-strategy-backtester/
├── strategies/
│   ├── base.py               # Abstract Strategy class and Signal enum
│   ├── bollinger_bands.py    # Bollinger Band mean-reversion strategy
│   ├── moving_average.py     # MA crossover trend-following strategy
│   ├── mean_reversion.py     # Z-score mean reversion strategy
│   └── pairs_trading.py      # Statistical arbitrage pairs strategy
├── backtester/
│   ├── engine.py             # Core backtesting engine with trade simulation
│   ├── metrics.py            # 14 performance metrics (Sharpe, Sortino, etc.)
│   └── data_loader.py        # Yahoo Finance fetcher + synthetic data generator
├── visualization/
│   └── plots.py              # 8 plot types (equity, signals, drawdown, etc.)
├── tests/
│   └── test_backtester.py    # 28 unit tests
├── docs/                     # Generated visualization PNGs
├── main.py                   # Demo: runs all 4 strategies and compares
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Key Concepts

### Mean Reversion vs. Trend Following

These are the two fundamental approaches in quantitative trading:

- **Mean reversion** (Bollinger, Z-score, Pairs) assumes prices oscillate around a fair value and will "snap back" after deviating. Profits in range-bound markets; loses in trending markets.
- **Trend following** (MA Crossover) assumes price momentum persists — an uptrend will continue. Profits in trending markets; loses in choppy markets.

The backtester lets you test which regime fits a given asset and time period.

### Statistical Arbitrage (Pairs Trading)

Pairs trading is **market-neutral**: you're long one asset and short another in the same sector. Your P&L comes from the *spread* converging, not from the market direction. This is a core strategy at many quant hedge funds (e.g., Renaissance Technologies, D.E. Shaw).

### Transaction Costs Matter

A strategy that looks great with zero costs can be unprofitable after commissions and slippage. The engine models both:
- **Commission**: 0.1% per trade (10 basis points)
- **Slippage**: 0.05% (5 basis points) — the price moves against you when you execute

### Sharpe Ratio: The Industry Standard

The Sharpe ratio (excess return / volatility) is the single most important metric in quantitative finance. General benchmarks:
- **< 0**: Strategy loses money on a risk-adjusted basis
- **0.5 – 1.0**: Acceptable
- **1.0 – 2.0**: Good
- **> 2.0**: Excellent (rare in live trading)

### Drawdown: The Risk You Feel

Max drawdown measures the worst peak-to-trough decline. A -50% drawdown means your portfolio halved from its peak — it takes a +100% return just to break even. This is often more important than total return for real capital allocation.

---

## Testing

```bash
pytest tests/ -v
```

Tests verify:
- All strategies produce valid signals (+1, 0, -1 only)
- Bollinger Bands are correctly calculated (upper > SMA > lower)
- Moving average windows are validated
- Z-scores have reasonable distribution
- Backtest engine produces positive equity
- Transaction costs reduce returns vs. frictionless execution
- Sharpe ratio is positive for consistently positive returns
- Max drawdown is zero for monotonically increasing portfolios
- Win rate is bounded between 0% and 100%
- Synthetic data is deterministic with fixed seed
- Pairs correlation is meaningfully positive

---

## License

MIT
