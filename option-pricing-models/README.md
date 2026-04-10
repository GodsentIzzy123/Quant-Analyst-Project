# Option Pricing Models

A Python library implementing three classical option pricing approaches — **Black-Scholes**, **Monte Carlo simulation**, and **Binomial tree** — with full Greeks calculation, implied volatility solving, and visualization tools.

Built as a quantitative finance toolkit to price European and American options and analyze their risk sensitivities.

---

## Table of Contents

- [Overview](#overview)
- [Models Implemented](#models-implemented)
  - [Black-Scholes](#1-black-scholes-analytical-model)
  - [Monte Carlo](#2-monte-carlo-simulation)
  - [Binomial Tree](#3-binomial-tree-cox-ross-rubinstein)
- [Option Greeks](#option-greeks)
- [Visualizations](#visualizations)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Key Concepts](#key-concepts)
- [Testing](#testing)

---

## Overview

Options are financial derivatives that give the holder the right (but not the obligation) to buy or sell an underlying asset at a predetermined strike price before or at expiration. Pricing these contracts accurately is central to quantitative trading and risk management.

This project implements the three most widely-used pricing frameworks, compares their outputs, and verifies correctness through put-call parity and cross-model convergence.

**Sample output for an at-the-money option (S=100, K=100, T=1yr, r=5%, σ=20%):**

| Model | Call Price | Put Price |
|-------|-----------|-----------|
| Black-Scholes | $10.4506 | $5.5735 |
| Monte Carlo (200K sims) | ~$10.45 | ~$5.57 |
| Binomial (500 steps) | $10.4506 | $5.5735 |

All three models converge on the same price for European options, validating correctness.

---

## Models Implemented

### 1. Black-Scholes Analytical Model

The Black-Scholes model (1973) gives a **closed-form solution** for European option prices:

```
C = S·N(d₁) - K·e^(-rT)·N(d₂)
P = K·e^(-rT)·N(-d₂) - S·N(-d₁)

where:
  d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)
  d₂ = d₁ - σ√T
```

**Features:**
- Instant analytical pricing for European calls and puts
- Full Greeks suite (Delta, Gamma, Theta, Vega, Rho)
- Implied volatility solver via Newton-Raphson iteration
- Put-call parity verification

**Assumptions:** Log-normal price distribution, constant volatility and risk-free rate, no dividends, continuous trading.

### 2. Monte Carlo Simulation

Monte Carlo pricing generates thousands of random price paths using **Geometric Brownian Motion** (GBM) and averages the discounted payoffs:

```
S(t+dt) = S(t) · exp[(r - σ²/2)dt + σ√dt · Z]
```

where Z ~ N(0,1) are random standard normal draws.

**Features:**
- Configurable number of simulations and time steps
- **Antithetic variates** for variance reduction (cuts standard error ~30-40%)
- European option pricing with 95% confidence intervals
- **Asian option** pricing (path-dependent, no closed-form solution)
- Convergence analysis showing the Law of Large Numbers in action

**Why Monte Carlo?** It handles exotic, path-dependent options (Asian, barrier, lookback) where closed-form solutions don't exist.

### 3. Binomial Tree (Cox-Ross-Rubinstein)

The CRR binomial model discretizes time into N steps where the price moves up by factor `u` or down by factor `d`:

```
u = exp(σ√Δt)
d = 1/u
p = (exp(rΔt) - d) / (u - d)    # risk-neutral probability
```

Option values are computed by **backward induction** from terminal payoffs.

**Features:**
- European option pricing (converges to Black-Scholes as N → ∞)
- **American option pricing** with early exercise detection
- Early exercise premium calculation
- Convergence analysis vs. Black-Scholes

**Why Binomial?** It's the standard method for pricing **American options**, which allow early exercise — something Black-Scholes cannot handle directly.

---

## Option Greeks

Greeks measure how an option's price changes with respect to underlying parameters. Essential for hedging and risk management.

| Greek | Symbol | Measures | Interpretation |
|-------|--------|----------|----------------|
| Delta | Δ | ∂V/∂S | Price change per $1 move in underlying |
| Gamma | Γ | ∂²V/∂S² | Rate of change of Delta |
| Theta | Θ | ∂V/∂t | Daily time decay |
| Vega | ν | ∂V/∂σ | Price change per 1% volatility move |
| Rho | ρ | ∂V/∂r | Price change per 1% rate move |

**Dual computation approach:**
1. **Analytical** — Closed-form Black-Scholes expressions (exact, fast)
2. **Numerical** — Central finite differences (model-agnostic, works with any pricing function)

---

## Visualizations

### Model Comparison

All three models converge on the same European option price — this bar chart makes it immediately obvious:

![Model Comparison](docs/model_comparison.png)

### Monte Carlo Simulated Price Paths

50 randomly simulated asset price trajectories under Geometric Brownian Motion. Paths ending above the red strike line produce a call payoff; those below expire worthless:

![Monte Carlo Paths](docs/mc_paths.png)

### Monte Carlo Convergence

As the number of simulations increases, the Monte Carlo estimate (blue) converges to the exact Black-Scholes price (red). Error bars shrink at rate O(1/√N):

![MC Convergence](docs/mc_convergence.png)

### Binomial Tree Convergence

The Binomial tree oscillates around and converges to the Black-Scholes price as the number of steps increases:

![Binomial Convergence](docs/binomial_convergence.png)

### Option Greeks vs. Spot Price

How Delta, Gamma, Theta, and Vega change as the underlying price moves. The dashed line marks the at-the-money strike:

![Greeks](docs/greeks.png)

### Payoff Diagrams

Profit and loss at expiration for a long call and long put, showing the asymmetric risk profile of options:

![Payoff](docs/payoff.png)

### Implied Volatility Surface

A 3D surface showing how implied volatility varies across strike prices and maturities — the characteristic "smile" shape observed in real markets:

![Volatility Surface](docs/vol_surface.png)

---

## Installation

```bash
# Clone the repository
git clone https://github.com/GodsentIzzy123/Quant-Analyst-Project.git
cd Quant-Analyst-Project/option-pricing-models

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.10+, NumPy, SciPy, Matplotlib, pytest

---

## Usage

### Run the full demo

```bash
python main.py              # interactive (shows plots)
python main.py --no-plots   # terminal output only
python main.py --save-plots # save plots as PNG to output/
```

### Use as a library

```python
from option_pricing import BlackScholes, MonteCarlo, BinomialTree, Greeks

# Parameters
S = 100       # Spot price
K = 105       # Strike price
T = 0.5       # 6 months to expiration
r = 0.05      # 5% risk-free rate
sigma = 0.25  # 25% volatility

# Black-Scholes
bs = BlackScholes(S, K, T, r, sigma)
print(f"BS Call: ${bs.call_price():.4f}")
print(f"BS Put:  ${bs.put_price():.4f}")

# Monte Carlo
mc = MonteCarlo(S, K, T, r, sigma, num_simulations=100_000, seed=42)
call = mc.price_european_call()
print(f"MC Call: ${call.price:.4f} (±{call.std_error:.4f})")

# Asian option (path-dependent — MC only)
asian = mc.price_asian_call()
print(f"Asian Call: ${asian.price:.4f}")

# Binomial Tree — American options
bt = BinomialTree(S, K, T, r, sigma, num_steps=500)
amer_put = bt.price_american("put")
print(f"American Put: ${amer_put.price:.4f}")
print(f"Early Exercise Premium: ${bt.early_exercise_premium('put'):.4f}")

# Implied Volatility
market_price = 8.50
iv = bs.implied_volatility(market_price, "call")
print(f"Implied Vol: {iv:.2%}")

# Greeks
g = Greeks(S, K, T, r, sigma)
print(g.all_greeks("call"))
```

---

## Project Structure

```
option-pricing-models/
├── option_pricing/
│   ├── __init__.py           # Package exports
│   ├── black_scholes.py      # Black-Scholes analytical model
│   ├── monte_carlo.py        # Monte Carlo simulation engine
│   ├── binomial.py           # Binomial tree (CRR) model
│   ├── greeks.py             # Analytical & numerical Greeks
│   └── visualization.py      # Plotting utilities
├── tests/
│   └── test_pricing.py       # 29 unit tests
├── docs/                     # Visualization PNGs (shown in README)
├── main.py                   # Demo script
├── requirements.txt          # Dependencies
├── .gitignore
└── README.md
```

---

## Key Concepts

### Put-Call Parity
For European options: **C - P = S - K·e^(-rT)**. This fundamental relationship is verified in both the demo and tests.

### Risk-Neutral Pricing
All models price under the **risk-neutral measure** — the expected growth rate of the asset is replaced by the risk-free rate `r`. This is not a forecast; it's a mathematical framework for consistent pricing.

### Variance Reduction (Monte Carlo)
**Antithetic variates**: for each random path with draws Z, we also simulate a path with -Z. Since the paths are negatively correlated, the average has lower variance, reducing standard error by ~30-40% at no extra simulation cost.

### Early Exercise (Binomial)
American puts carry a premium over European puts because the holder can exercise early when the stock falls deep below the strike. The binomial model captures this by comparing continuation value vs. immediate exercise at each node.

### Convergence
- Monte Carlo: price converges at rate O(1/√N) — quadrupling simulations halves the error
- Binomial: price converges at rate O(1/N) — doubling steps halves the error

---

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --tb=short
```

Tests verify:
- Put-call parity holds to machine precision
- Monte Carlo converges within confidence interval of Black-Scholes
- Binomial tree converges to Black-Scholes as steps increase
- American put ≥ European put (early exercise premium)
- American call = European call (no dividends)
- Greeks match between analytical and numerical methods
- Implied volatility solver recovers input volatility
- Input validation and edge cases

---

## License

MIT
