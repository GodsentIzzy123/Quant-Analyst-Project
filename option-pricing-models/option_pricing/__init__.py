"""
Option Pricing Models Library

Implements three classical option pricing approaches:
- Black-Scholes analytical solution
- Monte Carlo simulation
- Binomial tree model

Also provides Greeks calculations and visualization utilities.
"""

from option_pricing.black_scholes import BlackScholes
from option_pricing.monte_carlo import MonteCarlo
from option_pricing.binomial import BinomialTree
from option_pricing.greeks import Greeks

__all__ = ["BlackScholes", "MonteCarlo", "BinomialTree", "Greeks"]
__version__ = "1.0.0"
