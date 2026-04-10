"""
Monte Carlo Option Pricing Model

Monte Carlo simulation prices options by:
  1. Simulating many random price paths for the underlying asset using
     Geometric Brownian Motion (GBM):  dS = μS dt + σS dW
  2. Computing the payoff at expiration for each path
  3. Averaging all payoffs and discounting back to present value

By the Law of Large Numbers, the average converges to the true expected
payoff as the number of simulations increases.

This implementation includes:
  - Standard Monte Carlo with GBM
  - Antithetic variates for variance reduction
  - European and Asian option pricing
  - Confidence interval estimation
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MonteCarloResult:
    """Container for Monte Carlo simulation results."""
    price: float
    std_error: float
    confidence_interval_95: tuple[float, float]
    num_simulations: int
    paths: Optional[np.ndarray] = field(default=None, repr=False)


class MonteCarlo:
    """
    Monte Carlo option pricing engine.

    Simulates asset price paths under risk-neutral measure using GBM
    and computes option prices via discounted expected payoffs.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float,
                 num_simulations: int = 100_000, num_steps: int = 252,
                 seed: Optional[int] = None):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.num_simulations = num_simulations
        self.num_steps = num_steps
        self.rng = np.random.default_rng(seed)
        self._validate()

    def _validate(self):
        if self.S <= 0:
            raise ValueError(f"Stock price must be positive, got {self.S}")
        if self.K <= 0:
            raise ValueError(f"Strike price must be positive, got {self.K}")
        if self.T <= 0:
            raise ValueError(f"Time to expiration must be positive, got {self.T}")
        if self.sigma <= 0:
            raise ValueError(f"Volatility must be positive, got {self.sigma}")
        if self.num_simulations < 1:
            raise ValueError("Need at least 1 simulation")

    def _generate_paths(self, antithetic: bool = True) -> np.ndarray:
        """
        Generate GBM price paths using the exact solution:
          S(t+dt) = S(t) * exp((r - σ²/2)dt + σ√dt * Z)

        With antithetic variates, each random draw Z also produces a
        path with -Z, cutting variance roughly in half.
        """
        dt = self.T / self.num_steps
        drift = (self.r - 0.5 * self.sigma ** 2) * dt
        diffusion = self.sigma * np.sqrt(dt)

        if antithetic:
            half = self.num_simulations // 2
            Z = self.rng.standard_normal((half, self.num_steps))
            Z = np.concatenate([Z, -Z], axis=0)  # antithetic pairs
        else:
            Z = self.rng.standard_normal((self.num_simulations, self.num_steps))

        log_returns = drift + diffusion * Z
        log_paths = np.cumsum(log_returns, axis=1)
        log_paths = np.concatenate(
            [np.zeros((log_paths.shape[0], 1)), log_paths], axis=1
        )

        return self.S * np.exp(log_paths)

    def _compute_price(self, payoffs: np.ndarray) -> MonteCarloResult:
        """Discount payoffs and compute statistics."""
        discounted = np.exp(-self.r * self.T) * payoffs
        price = np.mean(discounted)
        std_error = np.std(discounted, ddof=1) / np.sqrt(len(discounted))
        ci_lower = price - 1.96 * std_error
        ci_upper = price + 1.96 * std_error
        return MonteCarloResult(
            price=float(price),
            std_error=float(std_error),
            confidence_interval_95=(float(ci_lower), float(ci_upper)),
            num_simulations=len(discounted),
        )

    def price_european_call(self, antithetic: bool = True,
                            return_paths: bool = False) -> MonteCarloResult:
        """Price a European call option: payoff = max(S_T - K, 0)."""
        paths = self._generate_paths(antithetic)
        terminal_prices = paths[:, -1]
        payoffs = np.maximum(terminal_prices - self.K, 0)
        result = self._compute_price(payoffs)
        if return_paths:
            result.paths = paths
        return result

    def price_european_put(self, antithetic: bool = True,
                           return_paths: bool = False) -> MonteCarloResult:
        """Price a European put option: payoff = max(K - S_T, 0)."""
        paths = self._generate_paths(antithetic)
        terminal_prices = paths[:, -1]
        payoffs = np.maximum(self.K - terminal_prices, 0)
        result = self._compute_price(payoffs)
        if return_paths:
            result.paths = paths
        return result

    def price_asian_call(self, antithetic: bool = True) -> MonteCarloResult:
        """
        Price an Asian call option (arithmetic average).
        Payoff = max(avg(S) - K, 0) where avg is taken over the path.
        Asian options are path-dependent and have no closed-form solution,
        making Monte Carlo the standard pricing approach.
        """
        paths = self._generate_paths(antithetic)
        avg_prices = np.mean(paths[:, 1:], axis=1)
        payoffs = np.maximum(avg_prices - self.K, 0)
        return self._compute_price(payoffs)

    def price_asian_put(self, antithetic: bool = True) -> MonteCarloResult:
        """Price an Asian put option (arithmetic average)."""
        paths = self._generate_paths(antithetic)
        avg_prices = np.mean(paths[:, 1:], axis=1)
        payoffs = np.maximum(self.K - avg_prices, 0)
        return self._compute_price(payoffs)

    def convergence_analysis(self, option_type: str = "call",
                             sim_counts: Optional[list[int]] = None) -> list[MonteCarloResult]:
        """
        Run pricing at increasing simulation counts to demonstrate
        convergence via the Law of Large Numbers.
        """
        if sim_counts is None:
            sim_counts = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000]

        results = []
        for n in sim_counts:
            mc = MonteCarlo(self.S, self.K, self.T, self.r, self.sigma,
                            num_simulations=n, num_steps=self.num_steps)
            if option_type == "call":
                results.append(mc.price_european_call())
            else:
                results.append(mc.price_european_put())
        return results

    def summary(self, option_type: str = "both") -> dict:
        """Return summary with prices for requested option types."""
        result = {
            "model": "Monte Carlo",
            "parameters": {
                "S": self.S, "K": self.K, "T": self.T,
                "r": self.r, "sigma": self.sigma,
                "num_simulations": self.num_simulations,
                "num_steps": self.num_steps,
            },
        }
        if option_type in ("call", "both"):
            mc_call = self.price_european_call()
            result["call"] = {
                "price": round(mc_call.price, 4),
                "std_error": round(mc_call.std_error, 4),
                "95%_CI": (round(mc_call.confidence_interval_95[0], 4),
                           round(mc_call.confidence_interval_95[1], 4)),
            }
        if option_type in ("put", "both"):
            mc_put = self.price_european_put()
            result["put"] = {
                "price": round(mc_put.price, 4),
                "std_error": round(mc_put.std_error, 4),
                "95%_CI": (round(mc_put.confidence_interval_95[0], 4),
                           round(mc_put.confidence_interval_95[1], 4)),
            }
        return result
