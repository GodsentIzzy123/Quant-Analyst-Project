"""
Visualization utilities for option pricing analysis.

Generates publication-quality plots for:
  - Model comparison (BS vs MC vs Binomial)
  - Monte Carlo path simulation and convergence
  - Binomial tree convergence to Black-Scholes
  - Greeks surfaces across strike and volatility
  - Payoff diagrams
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from option_pricing.black_scholes import BlackScholes
from option_pricing.monte_carlo import MonteCarlo
from option_pricing.binomial import BinomialTree
from option_pricing.greeks import Greeks


def set_plot_style():
    """Apply a clean, professional plotting style."""
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def plot_monte_carlo_paths(S: float, K: float, T: float, r: float, sigma: float,
                           num_paths: int = 50, num_steps: int = 252,
                           save_path: str = None):
    """Visualize simulated GBM price paths with strike price overlay."""
    set_plot_style()
    mc = MonteCarlo(S, K, T, r, sigma, num_simulations=num_paths, num_steps=num_steps)
    result = mc.price_european_call(return_paths=True)
    paths = result.paths

    fig, ax = plt.subplots()
    t = np.linspace(0, T, num_steps + 1)

    for i in range(paths.shape[0]):
        ax.plot(t, paths[i], alpha=0.4, linewidth=0.8)

    ax.axhline(y=K, color="red", linestyle="--", linewidth=1.5, label=f"Strike = ${K}")
    ax.axhline(y=S, color="black", linestyle=":", linewidth=1.0, label=f"Spot = ${S}")
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Asset Price ($)")
    ax.set_title(f"Monte Carlo Simulated Price Paths ({num_paths} paths)")
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_monte_carlo_convergence(S: float, K: float, T: float, r: float, sigma: float,
                                 save_path: str = None):
    """Show Monte Carlo price convergence as simulation count increases."""
    set_plot_style()
    mc = MonteCarlo(S, K, T, r, sigma)
    sim_counts = [100, 500, 1_000, 5_000, 10_000, 50_000, 100_000, 500_000]
    results = mc.convergence_analysis("call", sim_counts)

    bs = BlackScholes(S, K, T, r, sigma)
    bs_price = bs.call_price()

    prices = [r.price for r in results]
    errors = [r.std_error for r in results]

    fig, ax = plt.subplots()
    ax.errorbar(sim_counts, prices, yerr=[1.96 * e for e in errors],
                fmt="o-", capsize=4, label="MC Estimate ± 95% CI", color="#2196F3")
    ax.axhline(y=bs_price, color="red", linestyle="--", linewidth=1.5,
               label=f"Black-Scholes = ${bs_price:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of Simulations")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Monte Carlo Convergence to Black-Scholes Price")
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_binomial_convergence(S: float, K: float, T: float, r: float, sigma: float,
                              save_path: str = None):
    """Show Binomial tree convergence to Black-Scholes as steps increase."""
    set_plot_style()
    step_counts = list(range(5, 305, 5))
    bt = BinomialTree(S, K, T, r, sigma)
    prices = [BinomialTree(S, K, T, r, sigma, n).price_european("call").price
              for n in step_counts]

    bs = BlackScholes(S, K, T, r, sigma)
    bs_price = bs.call_price()

    fig, ax = plt.subplots()
    ax.plot(step_counts, prices, "o-", markersize=2, label="Binomial", color="#4CAF50")
    ax.axhline(y=bs_price, color="red", linestyle="--", linewidth=1.5,
               label=f"Black-Scholes = ${bs_price:.4f}")
    ax.set_xlabel("Number of Steps")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Binomial Tree Convergence to Black-Scholes")
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_model_comparison(S: float, K: float, T: float, r: float, sigma: float,
                          save_path: str = None):
    """Bar chart comparing call/put prices across all three models."""
    set_plot_style()
    bs = BlackScholes(S, K, T, r, sigma)
    mc = MonteCarlo(S, K, T, r, sigma, num_simulations=200_000)
    bt = BinomialTree(S, K, T, r, sigma, num_steps=500)

    models = ["Black-Scholes", "Monte Carlo", "Binomial"]
    call_prices = [bs.call_price(), mc.price_european_call().price,
                   bt.price_european("call").price]
    put_prices = [bs.put_price(), mc.price_european_put().price,
                  bt.price_european("put").price]

    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots()
    bars1 = ax.bar(x - width / 2, call_prices, width, label="Call", color="#2196F3")
    bars2 = ax.bar(x + width / 2, put_prices, width, label="Put", color="#FF9800")

    ax.bar_label(bars1, fmt="${:.2f}", padding=3)
    ax.bar_label(bars2, fmt="${:.2f}", padding=3)

    ax.set_xlabel("Pricing Model")
    ax.set_ylabel("Option Price ($)")
    ax.set_title("Option Price Comparison Across Models")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_greeks_vs_spot(K: float, T: float, r: float, sigma: float,
                        spot_range: tuple = (50, 150), save_path: str = None):
    """Plot all Greeks as a function of the underlying price."""
    set_plot_style()
    spots = np.linspace(spot_range[0], spot_range[1], 200)

    deltas, gammas, thetas, vegas = [], [], [], []
    for s in spots:
        g = Greeks(s, K, T, r, sigma)
        deltas.append(g.delta("call"))
        gammas.append(g.gamma())
        thetas.append(g.theta("call") / 365)
        vegas.append(g.vega())

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(spots, deltas, color="#2196F3", linewidth=2)
    axes[0, 0].set_title("Delta")
    axes[0, 0].axvline(x=K, color="gray", linestyle="--", alpha=0.5)
    axes[0, 0].set_ylabel("Δ")

    axes[0, 1].plot(spots, gammas, color="#4CAF50", linewidth=2)
    axes[0, 1].set_title("Gamma")
    axes[0, 1].axvline(x=K, color="gray", linestyle="--", alpha=0.5)
    axes[0, 1].set_ylabel("Γ")

    axes[1, 0].plot(spots, thetas, color="#F44336", linewidth=2)
    axes[1, 0].set_title("Theta (daily)")
    axes[1, 0].axvline(x=K, color="gray", linestyle="--", alpha=0.5)
    axes[1, 0].set_ylabel("Θ")

    axes[1, 1].plot(spots, vegas, color="#9C27B0", linewidth=2)
    axes[1, 1].set_title("Vega (per 1% σ)")
    axes[1, 1].axvline(x=K, color="gray", linestyle="--", alpha=0.5)
    axes[1, 1].set_ylabel("ν")

    for ax in axes.flat:
        ax.set_xlabel("Spot Price ($)")

    fig.suptitle(f"Option Greeks vs Spot Price (K=${K}, σ={sigma:.0%}, T={T}y)",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_payoff_diagram(S: float, K: float, T: float, r: float, sigma: float,
                        save_path: str = None):
    """Plot option payoff and profit/loss at expiration."""
    set_plot_style()
    bs = BlackScholes(S, K, T, r, sigma)
    call_premium = bs.call_price()
    put_premium = bs.put_price()

    prices = np.linspace(K * 0.5, K * 1.5, 300)
    call_payoff = np.maximum(prices - K, 0)
    put_payoff = np.maximum(K - prices, 0)
    call_pnl = call_payoff - call_premium
    put_pnl = put_payoff - put_premium

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(prices, call_payoff, label="Payoff", color="#2196F3", linewidth=2)
    ax1.plot(prices, call_pnl, label="P&L", color="#2196F3", linestyle="--", linewidth=2)
    ax1.axhline(y=0, color="black", linewidth=0.5)
    ax1.fill_between(prices, call_pnl, 0, where=call_pnl > 0, alpha=0.1, color="green")
    ax1.fill_between(prices, call_pnl, 0, where=call_pnl < 0, alpha=0.1, color="red")
    ax1.set_title(f"Long Call (K=${K}, Premium=${call_premium:.2f})")
    ax1.set_xlabel("Stock Price at Expiry ($)")
    ax1.set_ylabel("Profit / Loss ($)")
    ax1.legend()

    ax2.plot(prices, put_payoff, label="Payoff", color="#FF9800", linewidth=2)
    ax2.plot(prices, put_pnl, label="P&L", color="#FF9800", linestyle="--", linewidth=2)
    ax2.axhline(y=0, color="black", linewidth=0.5)
    ax2.fill_between(prices, put_pnl, 0, where=put_pnl > 0, alpha=0.1, color="green")
    ax2.fill_between(prices, put_pnl, 0, where=put_pnl < 0, alpha=0.1, color="red")
    ax2.set_title(f"Long Put (K=${K}, Premium=${put_premium:.2f})")
    ax2.set_xlabel("Stock Price at Expiry ($)")
    ax2.set_ylabel("Profit / Loss ($)")
    ax2.legend()

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_volatility_surface(S: float, r: float, save_path: str = None):
    """Plot a 3D implied volatility surface across strikes and maturities."""
    set_plot_style()
    strikes = np.linspace(S * 0.7, S * 1.3, 30)
    maturities = np.linspace(0.05, 2.0, 30)
    K_grid, T_grid = np.meshgrid(strikes, maturities)

    # Synthetic vol smile: higher vol for OTM options, lower for ATM
    moneyness = np.log(K_grid / S)
    vol_surface = 0.20 + 0.10 * moneyness ** 2 + 0.02 / np.sqrt(T_grid)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(K_grid, T_grid, vol_surface,
                           cmap="viridis", alpha=0.8, edgecolor="none")
    ax.set_xlabel("Strike Price ($)")
    ax.set_ylabel("Time to Maturity (years)")
    ax.set_zlabel("Implied Volatility")
    ax.set_title("Implied Volatility Surface")
    fig.colorbar(surf, shrink=0.5, aspect=10, label="IV")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
