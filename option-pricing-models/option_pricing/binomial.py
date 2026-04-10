"""
Binomial Tree Option Pricing Model (Cox-Ross-Rubinstein)

The Binomial model discretizes time into N steps. At each step the asset
price can move up by factor u or down by factor d, forming a recombining
tree. Option values are computed by backward induction from the terminal
payoffs.

CRR parameterization:
  u = exp(σ√Δt)
  d = 1/u = exp(-σ√Δt)
  p = (exp(rΔt) - d) / (u - d)    (risk-neutral probability)

Key advantage over Black-Scholes: the Binomial model can price American
options (early exercise) by checking at each node whether immediate
exercise exceeds the continuation value.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class BinomialResult:
    """Container for Binomial tree results."""
    price: float
    u: float            # up factor
    d: float            # down factor
    p: float            # risk-neutral probability
    num_steps: int
    asset_tree: Optional[np.ndarray] = None
    option_tree: Optional[np.ndarray] = None


class BinomialTree:
    """
    Cox-Ross-Rubinstein Binomial tree for European and American options.

    Builds a recombining price tree and values the option by backward
    induction under the risk-neutral measure.
    """

    def __init__(self, S: float, K: float, T: float, r: float, sigma: float,
                 num_steps: int = 200):
        self.S = S
        self.K = K
        self.T = T
        self.r = r
        self.sigma = sigma
        self.num_steps = num_steps
        self._validate()

        self.dt = T / num_steps
        self.u = np.exp(sigma * np.sqrt(self.dt))
        self.d = 1.0 / self.u
        self.p = (np.exp(r * self.dt) - self.d) / (self.u - self.d)

    def _validate(self):
        if self.S <= 0:
            raise ValueError(f"Stock price must be positive, got {self.S}")
        if self.K <= 0:
            raise ValueError(f"Strike price must be positive, got {self.K}")
        if self.T <= 0:
            raise ValueError(f"Time to expiration must be positive, got {self.T}")
        if self.sigma <= 0:
            raise ValueError(f"Volatility must be positive, got {self.sigma}")
        if self.num_steps < 1:
            raise ValueError("Need at least 1 step")

    def _build_asset_tree(self) -> np.ndarray:
        """
        Build the asset price tree as a 2D array.
        tree[i][j] = S * u^j * d^(i-j) at step i with j up-moves.
        """
        n = self.num_steps
        tree = np.zeros((n + 1, n + 1))

        for i in range(n + 1):
            for j in range(i + 1):
                tree[j, i] = self.S * (self.u ** j) * (self.d ** (i - j))

        return tree

    def price_european(self, option_type: str = "call",
                       return_trees: bool = False) -> BinomialResult:
        """Price a European option using backward induction."""
        n = self.num_steps
        asset_tree = self._build_asset_tree()
        option_tree = np.zeros_like(asset_tree)
        discount = np.exp(-self.r * self.dt)

        if option_type == "call":
            option_tree[:n + 1, n] = np.maximum(asset_tree[:n + 1, n] - self.K, 0)
        else:
            option_tree[:n + 1, n] = np.maximum(self.K - asset_tree[:n + 1, n], 0)

        for i in range(n - 1, -1, -1):
            for j in range(i + 1):
                option_tree[j, i] = discount * (
                    self.p * option_tree[j + 1, i + 1]
                    + (1 - self.p) * option_tree[j, i + 1]
                )

        result = BinomialResult(
            price=float(option_tree[0, 0]),
            u=self.u, d=self.d, p=self.p,
            num_steps=self.num_steps,
        )
        if return_trees:
            result.asset_tree = asset_tree
            result.option_tree = option_tree
        return result

    def price_american(self, option_type: str = "call",
                       return_trees: bool = False) -> BinomialResult:
        """
        Price an American option.
        At each node, compare the continuation value with immediate exercise
        and take the maximum — this captures the early exercise premium.
        """
        n = self.num_steps
        asset_tree = self._build_asset_tree()
        option_tree = np.zeros_like(asset_tree)
        discount = np.exp(-self.r * self.dt)

        if option_type == "call":
            option_tree[:n + 1, n] = np.maximum(asset_tree[:n + 1, n] - self.K, 0)
        else:
            option_tree[:n + 1, n] = np.maximum(self.K - asset_tree[:n + 1, n], 0)

        for i in range(n - 1, -1, -1):
            for j in range(i + 1):
                continuation = discount * (
                    self.p * option_tree[j + 1, i + 1]
                    + (1 - self.p) * option_tree[j, i + 1]
                )
                if option_type == "call":
                    exercise = asset_tree[j, i] - self.K
                else:
                    exercise = self.K - asset_tree[j, i]

                option_tree[j, i] = max(continuation, exercise)

        result = BinomialResult(
            price=float(option_tree[0, 0]),
            u=self.u, d=self.d, p=self.p,
            num_steps=self.num_steps,
        )
        if return_trees:
            result.asset_tree = asset_tree
            result.option_tree = option_tree
        return result

    def convergence_to_bs(self, step_counts: Optional[list[int]] = None,
                          option_type: str = "call") -> list[BinomialResult]:
        """
        Show how the Binomial price converges to the Black-Scholes price
        as the number of steps increases.
        """
        if step_counts is None:
            step_counts = [10, 25, 50, 100, 200, 500, 1000]

        results = []
        for n in step_counts:
            bt = BinomialTree(self.S, self.K, self.T, self.r, self.sigma, num_steps=n)
            results.append(bt.price_european(option_type))
        return results

    def early_exercise_premium(self, option_type: str = "put") -> float:
        """Compute the early exercise premium: American price - European price."""
        eur = self.price_european(option_type).price
        amer = self.price_american(option_type).price
        return amer - eur

    def summary(self, option_type: str = "both") -> dict:
        """Return summary with European and American prices."""
        result = {
            "model": "Binomial Tree (CRR)",
            "parameters": {
                "S": self.S, "K": self.K, "T": self.T,
                "r": self.r, "sigma": self.sigma,
                "num_steps": self.num_steps,
            },
            "tree_params": {
                "u": round(self.u, 6),
                "d": round(self.d, 6),
                "p": round(self.p, 6),
            },
        }
        for otype in (["call", "put"] if option_type == "both" else [option_type]):
            eur = self.price_european(otype)
            amer = self.price_american(otype)
            result[otype] = {
                "european_price": round(eur.price, 4),
                "american_price": round(amer.price, 4),
                "early_exercise_premium": round(amer.price - eur.price, 4),
            }
        return result
