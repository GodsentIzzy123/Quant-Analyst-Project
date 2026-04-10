# Quant Analyst Project

Portfolio repository for quantitative finance work: **option pricing** and **strategy backtesting**.

## Projects

| Folder | Description |
|--------|-------------|
| [`option-pricing-models/`](option-pricing-models/) | Black-Scholes, Monte Carlo, and Binomial option pricing with Greeks and visualizations |
| [`trading-strategy-backtester/`](trading-strategy-backtester/) | Four strategies (Bollinger, MA crossover, mean reversion, pairs trading) with a full backtest engine |

Each subfolder has its own `README.md`, `requirements.txt`, and tests.

## Quick start

```bash
# Option pricing
cd option-pricing-models
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py --no-plots
pytest tests/ -v

# Trading backtester
cd ../trading-strategy-backtester
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python main.py
pytest tests/ -v
```

## Repository

https://github.com/GodsentIzzy123/Quant-Analyst-Project
