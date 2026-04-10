#!/usr/bin/env python3
"""
Option Pricing Models — Demo Script

Demonstrates all three pricing models (Black-Scholes, Monte Carlo, Binomial)
with a common set of parameters, compares their outputs, and generates
visualizations.

Usage:
    python main.py                  # run full demo
    python main.py --no-plots       # skip visualizations
    python main.py --save-plots     # save plots as PNG files
"""

import argparse
import json
import sys
import time

from option_pricing.black_scholes import BlackScholes
from option_pricing.monte_carlo import MonteCarlo
from option_pricing.binomial import BinomialTree
from option_pricing.greeks import Greeks


SEPARATOR = "=" * 65


def print_header(title: str):
    print(f"\n{SEPARATOR}")
    print(f"  {title}")
    print(SEPARATOR)


def run_black_scholes(S, K, T, r, sigma):
    print_header("BLACK-SCHOLES MODEL")
    bs = BlackScholes(S, K, T, r, sigma)

    print(f"\n  Parameters:")
    print(f"    Spot Price (S)     = ${S:.2f}")
    print(f"    Strike Price (K)   = ${K:.2f}")
    print(f"    Time to Exp (T)    = {T} years")
    print(f"    Risk-Free Rate (r) = {r:.2%}")
    print(f"    Volatility (σ)     = {sigma:.2%}")

    print(f"\n  Intermediate Values:")
    print(f"    d1 = {bs.d1:.6f}")
    print(f"    d2 = {bs.d2:.6f}")

    print(f"\n  Option Prices:")
    print(f"    Call = ${bs.call_price():.4f}")
    print(f"    Put  = ${bs.put_price():.4f}")

    parity_lhs = bs.call_price() - bs.put_price()
    parity_rhs = S - K * __import__("numpy").exp(-r * T)
    print(f"\n  Put-Call Parity Check:")
    print(f"    C - P         = ${parity_lhs:.4f}")
    print(f"    S - K*e^(-rT) = ${parity_rhs:.4f}")
    print(f"    Difference    = ${abs(parity_lhs - parity_rhs):.10f}")

    print(f"\n  Greeks (Call):")
    for name, value in bs.summary("call")["call"].items():
        if name != "price":
            print(f"    {name.capitalize():8s} = {value:.6f}")

    print(f"\n  Greeks (Put):")
    for name, value in bs.summary("put")["put"].items():
        if name != "price":
            print(f"    {name.capitalize():8s} = {value:.6f}")

    # Implied volatility round-trip test
    market_price = bs.call_price()
    iv = bs.implied_volatility(market_price, "call")
    print(f"\n  Implied Volatility Round-Trip:")
    print(f"    Input σ     = {sigma:.6f}")
    print(f"    Recovered σ = {iv:.6f}")

    return bs


def run_monte_carlo(S, K, T, r, sigma, bs_call, bs_put):
    print_header("MONTE CARLO SIMULATION")
    mc = MonteCarlo(S, K, T, r, sigma, num_simulations=200_000, num_steps=252, seed=42)

    print(f"\n  Simulation Setup:")
    print(f"    Paths      = {mc.num_simulations:,}")
    print(f"    Time Steps = {mc.num_steps}")
    print(f"    Variance Reduction: Antithetic Variates")

    t0 = time.time()
    call_result = mc.price_european_call()
    put_result = mc.price_european_put()
    elapsed = time.time() - t0

    print(f"\n  European Call:")
    print(f"    MC Price  = ${call_result.price:.4f}")
    print(f"    BS Price  = ${bs_call:.4f}")
    print(f"    Std Error = ${call_result.std_error:.4f}")
    print(f"    95% CI    = (${call_result.confidence_interval_95[0]:.4f}, "
          f"${call_result.confidence_interval_95[1]:.4f})")

    print(f"\n  European Put:")
    print(f"    MC Price  = ${put_result.price:.4f}")
    print(f"    BS Price  = ${bs_put:.4f}")
    print(f"    Std Error = ${put_result.std_error:.4f}")
    print(f"    95% CI    = (${put_result.confidence_interval_95[0]:.4f}, "
          f"${put_result.confidence_interval_95[1]:.4f})")

    asian_call = mc.price_asian_call()
    asian_put = mc.price_asian_put()
    print(f"\n  Asian Options (no closed-form — MC only):")
    print(f"    Asian Call = ${asian_call.price:.4f} (±${asian_call.std_error:.4f})")
    print(f"    Asian Put  = ${asian_put.price:.4f} (±${asian_put.std_error:.4f})")

    print(f"\n  Computation Time: {elapsed:.3f}s")

    return mc


def run_binomial(S, K, T, r, sigma, bs_call, bs_put):
    print_header("BINOMIAL TREE MODEL (CRR)")
    bt = BinomialTree(S, K, T, r, sigma, num_steps=500)

    print(f"\n  Tree Parameters:")
    print(f"    Steps    = {bt.num_steps}")
    print(f"    u (up)   = {bt.u:.6f}")
    print(f"    d (down) = {bt.d:.6f}")
    print(f"    p (prob) = {bt.p:.6f}")

    t0 = time.time()
    eur_call = bt.price_european("call")
    eur_put = bt.price_european("put")
    amer_call = bt.price_american("call")
    amer_put = bt.price_american("put")
    elapsed = time.time() - t0

    print(f"\n  European Options:")
    print(f"    Call = ${eur_call.price:.4f}  (BS: ${bs_call:.4f})")
    print(f"    Put  = ${eur_put.price:.4f}  (BS: ${bs_put:.4f})")

    print(f"\n  American Options:")
    print(f"    Call = ${amer_call.price:.4f}")
    print(f"    Put  = ${amer_put.price:.4f}")

    print(f"\n  Early Exercise Premium:")
    print(f"    Call = ${amer_call.price - eur_call.price:.4f}")
    print(f"    Put  = ${amer_put.price - eur_put.price:.4f}")

    print(f"\n  Computation Time: {elapsed:.3f}s")

    return bt


def run_greeks_comparison(S, K, T, r, sigma):
    print_header("GREEKS COMPARISON: ANALYTICAL vs NUMERICAL")
    g = Greeks(S, K, T, r, sigma)

    def bs_call_price(S=S, K=K, T=T, r=r, sigma=sigma):
        return BlackScholes(S, K, T, r, sigma).call_price()

    analytical = g.all_greeks("call")
    numerical = {
        "delta": Greeks.numerical_delta(bs_call_price, S),
        "gamma": Greeks.numerical_gamma(bs_call_price, S),
        "theta_daily": Greeks.numerical_theta(bs_call_price, T) / 365,
        "vega": Greeks.numerical_vega(bs_call_price, sigma) / 100,     # per 1% σ move
        "rho": Greeks.numerical_rho(bs_call_price, r) / 100,           # per 1% r move
    }

    print(f"\n  {'Greek':<16} {'Analytical':>12} {'Numerical':>12} {'Diff':>12}")
    print(f"  {'-'*52}")
    for key in ["delta", "gamma", "theta_daily", "vega", "rho"]:
        a = analytical.get(key, 0)
        n = numerical.get(key, 0)
        print(f"  {key:<16} {a:>12.6f} {n:>12.6f} {abs(a-n):>12.8f}")


def run_visualizations(S, K, T, r, sigma, save: bool = False):
    print_header("GENERATING VISUALIZATIONS")
    from option_pricing.visualization import (
        plot_monte_carlo_paths,
        plot_monte_carlo_convergence,
        plot_binomial_convergence,
        plot_model_comparison,
        plot_greeks_vs_spot,
        plot_payoff_diagram,
        plot_volatility_surface,
    )

    prefix = "output/" if save else None

    if save:
        import os
        os.makedirs("output", exist_ok=True)

    plots = [
        ("Monte Carlo Paths", lambda: plot_monte_carlo_paths(
            S, K, T, r, sigma, save_path=f"{prefix}mc_paths.png" if save else None)),
        ("MC Convergence", lambda: plot_monte_carlo_convergence(
            S, K, T, r, sigma, save_path=f"{prefix}mc_convergence.png" if save else None)),
        ("Binomial Convergence", lambda: plot_binomial_convergence(
            S, K, T, r, sigma, save_path=f"{prefix}binomial_convergence.png" if save else None)),
        ("Model Comparison", lambda: plot_model_comparison(
            S, K, T, r, sigma, save_path=f"{prefix}model_comparison.png" if save else None)),
        ("Greeks vs Spot", lambda: plot_greeks_vs_spot(
            K, T, r, sigma, save_path=f"{prefix}greeks.png" if save else None)),
        ("Payoff Diagram", lambda: plot_payoff_diagram(
            S, K, T, r, sigma, save_path=f"{prefix}payoff.png" if save else None)),
        ("Volatility Surface", lambda: plot_volatility_surface(
            S, r, save_path=f"{prefix}vol_surface.png" if save else None)),
    ]

    for name, fn in plots:
        print(f"  Generating: {name}...")
        fn()
        if save:
            print(f"    Saved to output/")


def main():
    parser = argparse.ArgumentParser(description="Option Pricing Models Demo")
    parser.add_argument("--no-plots", action="store_true", help="Skip visualizations")
    parser.add_argument("--save-plots", action="store_true", help="Save plots to output/")
    args = parser.parse_args()

    # -------------------------------------------------------------------------
    # Common parameters — a typical at-the-money option scenario
    # -------------------------------------------------------------------------
    S = 100.0       # Current stock price
    K = 100.0       # Strike price (ATM)
    T = 1.0         # 1 year to expiration
    r = 0.05        # 5% risk-free rate
    sigma = 0.20    # 20% annual volatility

    print("\n" + SEPARATOR)
    print("  OPTION PRICING MODELS — COMPREHENSIVE DEMONSTRATION")
    print(SEPARATOR)

    bs = run_black_scholes(S, K, T, r, sigma)
    run_monte_carlo(S, K, T, r, sigma, bs.call_price(), bs.put_price())
    run_binomial(S, K, T, r, sigma, bs.call_price(), bs.put_price())
    run_greeks_comparison(S, K, T, r, sigma)

    if not args.no_plots:
        run_visualizations(S, K, T, r, sigma, save=args.save_plots)

    print_header("SUMMARY")
    print("\n  All three models converge on the same European option prices,")
    print("  validating correctness. Key differences:")
    print("    - Black-Scholes: Instant analytical solution, European only")
    print("    - Monte Carlo:   Handles exotic payoffs (e.g., Asian), flexible")
    print("    - Binomial:      Prices American options with early exercise\n")


if __name__ == "__main__":
    main()
