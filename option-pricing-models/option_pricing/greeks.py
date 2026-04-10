"""
Option Greeks — Sensitivity Measures

Greeks measure how an option's price changes with respect to various
underlying parameters. They are essential for risk management and
hedging in quantitative trading.

  Delta (Δ)  — sensitivity to underlying price
  Gamma (Γ)  — rate of change of delta (second-order price sensitivity)
  Theta (Θ)  — sensitivity to time decay
  Vega  (ν)  — sensitivity to volatility
  Rho   (ρ)  — sensitivity to interest rate

This module provides both:
  1. Analytical Greeks via Black-Scholes closed-form expressions
  2. Numerical Greeks via finite differences (model-agnostic)
"""

import numpy as np
from scipy.stats import norm
from typing import Callable, Optional


class Greeks:
    """
    Compute option Greeks analytically (Black-Scholes) and numerically.

    Numerical Greeks use central finite differences, making them
    applicable to any pricing model (Monte Carlo, Binomial, etc.).
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma

    def _d1(self) -> float:
        return (np.log(self.S / self.K) + (self.r + 0.5 * self.sigma ** 2) * self.T) / (
            self.sigma * np.sqrt(self.T)
        )

    def _d2(self) -> float:
        return self._d1() - self.sigma * np.sqrt(self.T)

    # --- Analytical Greeks (Black-Scholes) ---

    def delta(self, option_type: str = "call") -> float:
        d1 = self._d1()
        if option_type == "call":
            return norm.cdf(d1)
        return norm.cdf(d1) - 1

    def gamma(self) -> float:
        return norm.pdf(self._d1()) / (self.S * self.sigma * np.sqrt(self.T))

    def theta(self, option_type: str = "call") -> float:
        """Annualized theta; divide by 365 for daily."""
        d1, d2 = self._d1(), self._d2()
        term1 = -(self.S * norm.pdf(d1) * self.sigma) / (2 * np.sqrt(self.T))
        if option_type == "call":
            term2 = -self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(d2)
        else:
            term2 = self.r * self.K * np.exp(-self.r * self.T) * norm.cdf(-d2)
        return term1 + term2

    def vega(self) -> float:
        """Per 1% move in volatility."""
        return self.S * norm.pdf(self._d1()) * np.sqrt(self.T) / 100

    def rho(self, option_type: str = "call") -> float:
        """Per 1% move in interest rate."""
        d2 = self._d2()
        if option_type == "call":
            return self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(d2) / 100
        return -self.K * self.T * np.exp(-self.r * self.T) * norm.cdf(-d2) / 100

    # --- Numerical Greeks (finite differences) ---

    @staticmethod
    def numerical_delta(pricing_fn: Callable, S: float, dS: float = 0.01,
                        **kwargs) -> float:
        """Central difference: ∂V/∂S ≈ [V(S+h) - V(S-h)] / 2h"""
        return (pricing_fn(S=S + dS, **kwargs) - pricing_fn(S=S - dS, **kwargs)) / (2 * dS)

    @staticmethod
    def numerical_gamma(pricing_fn: Callable, S: float, dS: float = 0.01,
                        **kwargs) -> float:
        """Central difference: ∂²V/∂S² ≈ [V(S+h) - 2V(S) + V(S-h)] / h²"""
        v_up = pricing_fn(S=S + dS, **kwargs)
        v_mid = pricing_fn(S=S, **kwargs)
        v_down = pricing_fn(S=S - dS, **kwargs)
        return (v_up - 2 * v_mid + v_down) / (dS ** 2)

    @staticmethod
    def numerical_vega(pricing_fn: Callable, sigma: float, dsigma: float = 0.001,
                       **kwargs) -> float:
        """Central difference: ∂V/∂σ ≈ [V(σ+h) - V(σ-h)] / 2h"""
        return (pricing_fn(sigma=sigma + dsigma, **kwargs)
                - pricing_fn(sigma=sigma - dsigma, **kwargs)) / (2 * dsigma)

    @staticmethod
    def numerical_theta(pricing_fn: Callable, T: float, dT: float = 1 / 365,
                        **kwargs) -> float:
        """Forward difference: ∂V/∂T (note: theta is -∂V/∂T)."""
        if T - dT <= 0:
            dT = T / 2
        return -(pricing_fn(T=T, **kwargs) - pricing_fn(T=T - dT, **kwargs)) / dT

    @staticmethod
    def numerical_rho(pricing_fn: Callable, r: float, dr: float = 0.0001,
                      **kwargs) -> float:
        """Central difference: ∂V/∂r."""
        return (pricing_fn(r=r + dr, **kwargs) - pricing_fn(r=r - dr, **kwargs)) / (2 * dr)

    def all_greeks(self, option_type: str = "call") -> dict:
        """Return all analytical Greeks as a dictionary."""
        return {
            "delta": round(self.delta(option_type), 6),
            "gamma": round(self.gamma(), 6),
            "theta_annual": round(self.theta(option_type), 6),
            "theta_daily": round(self.theta(option_type) / 365, 6),
            "vega": round(self.vega(), 6),
            "rho": round(self.rho(option_type), 6),
        }
