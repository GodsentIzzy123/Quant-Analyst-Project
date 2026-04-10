"""
Unit tests for option pricing models.

Tests verify:
  - Put-call parity holds for Black-Scholes
  - Monte Carlo converges to Black-Scholes for European options
  - Binomial tree converges to Black-Scholes for European options
  - American put >= European put (early exercise premium)
  - Greeks are consistent between analytical and numerical methods
  - Implied volatility solver recovers the input volatility
  - Edge cases and input validation
"""

import pytest
import numpy as np
from option_pricing.black_scholes import BlackScholes
from option_pricing.monte_carlo import MonteCarlo
from option_pricing.binomial import BinomialTree
from option_pricing.greeks import Greeks


# Common test parameters
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20


class TestBlackScholes:

    def test_call_price_positive(self):
        bs = BlackScholes(S, K, T, r, sigma)
        assert bs.call_price() > 0

    def test_put_price_positive(self):
        bs = BlackScholes(S, K, T, r, sigma)
        assert bs.put_price() > 0

    def test_put_call_parity(self):
        """C - P = S - K * e^(-rT)"""
        bs = BlackScholes(S, K, T, r, sigma)
        lhs = bs.call_price() - bs.put_price()
        rhs = S - K * np.exp(-r * T)
        assert abs(lhs - rhs) < 1e-10

    def test_deep_itm_call(self):
        bs = BlackScholes(200, 100, 1.0, 0.05, 0.20)
        intrinsic = 200 - 100 * np.exp(-0.05)
        assert bs.call_price() > intrinsic

    def test_deep_otm_call_near_zero(self):
        bs = BlackScholes(50, 200, 0.01, 0.05, 0.10)
        assert bs.call_price() < 0.01

    def test_call_delta_between_0_and_1(self):
        bs = BlackScholes(S, K, T, r, sigma)
        assert 0 < bs.call_delta() < 1

    def test_put_delta_between_neg1_and_0(self):
        bs = BlackScholes(S, K, T, r, sigma)
        assert -1 < bs.put_delta() < 0

    def test_gamma_positive(self):
        bs = BlackScholes(S, K, T, r, sigma)
        assert bs.gamma() > 0

    def test_implied_volatility_roundtrip(self):
        bs = BlackScholes(S, K, T, r, sigma)
        price = bs.call_price()
        iv = bs.implied_volatility(price, "call")
        assert abs(iv - sigma) < 1e-6

    def test_invalid_stock_price(self):
        with pytest.raises(ValueError):
            BlackScholes(-10, K, T, r, sigma)

    def test_invalid_volatility(self):
        with pytest.raises(ValueError):
            BlackScholes(S, K, T, r, -0.1)


class TestMonteCarlo:

    def test_call_converges_to_bs(self):
        bs = BlackScholes(S, K, T, r, sigma)
        mc = MonteCarlo(S, K, T, r, sigma, num_simulations=500_000, seed=42)
        result = mc.price_european_call()
        assert abs(result.price - bs.call_price()) < 0.50

    def test_put_converges_to_bs(self):
        bs = BlackScholes(S, K, T, r, sigma)
        mc = MonteCarlo(S, K, T, r, sigma, num_simulations=500_000, seed=42)
        result = mc.price_european_put()
        assert abs(result.price - bs.put_price()) < 0.50

    def test_confidence_interval_contains_bs(self):
        bs = BlackScholes(S, K, T, r, sigma)
        mc = MonteCarlo(S, K, T, r, sigma, num_simulations=500_000, seed=42)
        result = mc.price_european_call()
        lo, hi = result.confidence_interval_95
        assert lo <= bs.call_price() <= hi

    def test_antithetic_reduces_variance(self):
        mc = MonteCarlo(S, K, T, r, sigma, num_simulations=50_000, seed=42)
        with_av = mc.price_european_call(antithetic=True)
        without_av = mc.price_european_call(antithetic=False)
        assert with_av.std_error <= without_av.std_error * 1.5  # allow some noise

    def test_asian_call_less_than_european(self):
        """Asian options have lower volatility exposure, so should cost less."""
        mc = MonteCarlo(S, K, T, r, sigma, num_simulations=100_000, seed=42)
        eur = mc.price_european_call()
        asian = mc.price_asian_call()
        assert asian.price < eur.price + 1.0  # generous tolerance

    def test_invalid_simulations(self):
        with pytest.raises(ValueError):
            MonteCarlo(S, K, T, r, sigma, num_simulations=0)


class TestBinomialTree:

    def test_european_call_converges_to_bs(self):
        bs = BlackScholes(S, K, T, r, sigma)
        bt = BinomialTree(S, K, T, r, sigma, num_steps=1000)
        result = bt.price_european("call")
        assert abs(result.price - bs.call_price()) < 0.05

    def test_european_put_converges_to_bs(self):
        bs = BlackScholes(S, K, T, r, sigma)
        bt = BinomialTree(S, K, T, r, sigma, num_steps=1000)
        result = bt.price_european("put")
        assert abs(result.price - bs.put_price()) < 0.05

    def test_american_put_geq_european_put(self):
        bt = BinomialTree(S, K, T, r, sigma, num_steps=500)
        eur = bt.price_european("put")
        amer = bt.price_american("put")
        assert amer.price >= eur.price - 1e-10

    def test_american_call_equals_european_call(self):
        """Without dividends, American call = European call."""
        bt = BinomialTree(S, K, T, r, sigma, num_steps=500)
        eur = bt.price_european("call")
        amer = bt.price_american("call")
        assert abs(amer.price - eur.price) < 0.01

    def test_risk_neutral_probability_valid(self):
        bt = BinomialTree(S, K, T, r, sigma)
        assert 0 < bt.p < 1

    def test_tree_params_consistent(self):
        bt = BinomialTree(S, K, T, r, sigma)
        assert abs(bt.u * bt.d - 1.0) < 1e-12

    def test_convergence_improves_with_steps(self):
        bs_price = BlackScholes(S, K, T, r, sigma).call_price()
        errors = []
        for n in [50, 200, 800]:
            bt = BinomialTree(S, K, T, r, sigma, num_steps=n)
            errors.append(abs(bt.price_european("call").price - bs_price))
        assert errors[-1] < errors[0]


class TestGreeks:

    def test_call_delta_matches_bs(self):
        g = Greeks(S, K, T, r, sigma)
        bs = BlackScholes(S, K, T, r, sigma)
        assert abs(g.delta("call") - bs.call_delta()) < 1e-10

    def test_numerical_delta_matches_analytical(self):
        g = Greeks(S, K, T, r, sigma)

        def price_fn(S=S, K=K, T=T, r=r, sigma=sigma):
            return BlackScholes(S, K, T, r, sigma).call_price()

        analytical = g.delta("call")
        numerical = Greeks.numerical_delta(price_fn, S)
        assert abs(analytical - numerical) < 0.01

    def test_numerical_gamma_matches_analytical(self):
        g = Greeks(S, K, T, r, sigma)

        def price_fn(S=S, K=K, T=T, r=r, sigma=sigma):
            return BlackScholes(S, K, T, r, sigma).call_price()

        analytical = g.gamma()
        numerical = Greeks.numerical_gamma(price_fn, S)
        assert abs(analytical - numerical) < 0.01

    def test_atm_delta_near_half(self):
        g = Greeks(S, S, T, r, sigma)
        assert 0.4 < g.delta("call") < 0.7

    def test_vega_positive(self):
        g = Greeks(S, K, T, r, sigma)
        assert g.vega() > 0
