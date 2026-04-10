"""
Black-Scholes Option Pricing Model

The Black-Scholes model (1973) provides a closed-form analytical solution for
pricing European-style options. It assumes:
  - Log-normal distribution of underlying asset prices
  - Constant volatility and risk-free rate
  - No dividends during the option's life
  - Efficient markets with no arbitrage opportunities
  - Continuous trading is possible

The model prices European calls and puts using the formulas:
  C = S * N(d1) - K * e^(-rT) * N(d2)
  P = K * e^(-rT) * N(-d2) - S * N(-d1)

where:
  d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)
  d2 = d1 - σ√T
"""

import numpy as np
from scipy.stats import norm
from dataclasses import dataclass


@dataclass
class OptionParams:
    """Parameters for option pricing."""
    S: float      # Current stock price
    K: float      # Strike price
    T: float      # Time to expiration (years)
    r: float      # Risk-free interest rate (annualized)
    sigma: float  # Volatility (annualized)


class BlackScholes:
    """
    Black-Scholes analytical option pricing model.

    Computes theoretical prices for European call and put options
    along with the intermediate d1 and d2 values used in the formula.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        self.params = OptionParams(S=S, K=K, T=T, r=r, sigma=sigma)
        self._validate()

    def _validate(self):
        p = self.params
        if p.S <= 0:
            raise ValueError(f"Stock price must be positive, got {p.S}")
        if p.K <= 0:
            raise ValueError(f"Strike price must be positive, got {p.K}")
        if p.T <= 0:
            raise ValueError(f"Time to expiration must be positive, got {p.T}")
        if p.sigma <= 0:
            raise ValueError(f"Volatility must be positive, got {p.sigma}")

    @property
    def d1(self) -> float:
        p = self.params
        return (np.log(p.S / p.K) + (p.r + 0.5 * p.sigma ** 2) * p.T) / (
            p.sigma * np.sqrt(p.T)
        )

    @property
    def d2(self) -> float:
        return self.d1 - self.params.sigma * np.sqrt(self.params.T)

    def call_price(self) -> float:
        """Calculate European call option price."""
        p = self.params
        return p.S * norm.cdf(self.d1) - p.K * np.exp(-p.r * p.T) * norm.cdf(self.d2)

    def put_price(self) -> float:
        """Calculate European put option price."""
        p = self.params
        return p.K * np.exp(-p.r * p.T) * norm.cdf(-self.d2) - p.S * norm.cdf(-self.d1)

    def call_delta(self) -> float:
        return norm.cdf(self.d1)

    def put_delta(self) -> float:
        return norm.cdf(self.d1) - 1

    def gamma(self) -> float:
        p = self.params
        return norm.pdf(self.d1) / (p.S * p.sigma * np.sqrt(p.T))

    def vega(self) -> float:
        p = self.params
        return p.S * norm.pdf(self.d1) * np.sqrt(p.T) / 100  # per 1% change

    def call_theta(self) -> float:
        """Daily theta (price decay per calendar day)."""
        p = self.params
        term1 = -(p.S * norm.pdf(self.d1) * p.sigma) / (2 * np.sqrt(p.T))
        term2 = -p.r * p.K * np.exp(-p.r * p.T) * norm.cdf(self.d2)
        return (term1 + term2) / 365

    def put_theta(self) -> float:
        """Daily theta (price decay per calendar day)."""
        p = self.params
        term1 = -(p.S * norm.pdf(self.d1) * p.sigma) / (2 * np.sqrt(p.T))
        term2 = p.r * p.K * np.exp(-p.r * p.T) * norm.cdf(-self.d2)
        return (term1 + term2) / 365

    def call_rho(self) -> float:
        p = self.params
        return p.K * p.T * np.exp(-p.r * p.T) * norm.cdf(self.d2) / 100

    def put_rho(self) -> float:
        p = self.params
        return -p.K * p.T * np.exp(-p.r * p.T) * norm.cdf(-self.d2) / 100

    def implied_volatility(self, market_price: float, option_type: str = "call",
                           tol: float = 1e-8, max_iter: int = 200) -> float:
        """
        Compute implied volatility via Newton-Raphson iteration.

        Given an observed market price, find the volatility σ that makes the
        Black-Scholes price equal to the market price.
        """
        sigma = 0.3  # initial guess
        p = self.params

        for _ in range(max_iter):
            bs = BlackScholes(p.S, p.K, p.T, p.r, sigma)
            price = bs.call_price() if option_type == "call" else bs.put_price()
            vega = p.S * norm.pdf(bs.d1) * np.sqrt(p.T)

            if abs(vega) < 1e-12:
                break

            sigma -= (price - market_price) / vega

            if abs(price - market_price) < tol:
                return sigma

        return sigma

    def summary(self, option_type: str = "both") -> dict:
        """Return a summary dictionary of prices and Greeks."""
        result = {"model": "Black-Scholes", "parameters": self.params.__dict__}

        if option_type in ("call", "both"):
            result["call"] = {
                "price": round(self.call_price(), 4),
                "delta": round(self.call_delta(), 4),
                "gamma": round(self.gamma(), 4),
                "theta": round(self.call_theta(), 4),
                "vega": round(self.vega(), 4),
                "rho": round(self.call_rho(), 4),
            }
        if option_type in ("put", "both"):
            result["put"] = {
                "price": round(self.put_price(), 4),
                "delta": round(self.put_delta(), 4),
                "gamma": round(self.gamma(), 4),
                "theta": round(self.put_theta(), 4),
                "vega": round(self.vega(), 4),
                "rho": round(self.put_rho(), 4),
            }

        return result
