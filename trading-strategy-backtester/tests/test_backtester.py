"""
Unit tests for the trading strategy backtester.

Tests verify:
  - Strategies produce valid signals (+1, 0, -1)
  - Backtesting engine computes correct equity curves
  - Performance metrics are mathematically sound
  - Synthetic data generators produce valid data
  - Edge cases are handled gracefully
"""

import pytest
import numpy as np
import pandas as pd
from strategies import (
    BollingerBandStrategy,
    PairsTradingStrategy,
    MovingAverageCrossover,
    MeanReversionStrategy,
)
from strategies.base import Signal
from backtester import BacktestEngine, DataLoader, PerformanceMetrics


@pytest.fixture
def synthetic_data():
    return DataLoader.generate_synthetic(n_days=500, seed=42)


@pytest.fixture
def synthetic_pair():
    return DataLoader.generate_synthetic_pair(n_days=500, seed=42)


@pytest.fixture
def engine():
    return BacktestEngine(initial_capital=100_000, commission_pct=0.001)


class TestDataLoader:

    def test_synthetic_data_shape(self, synthetic_data):
        assert len(synthetic_data) == 500
        assert "close" in synthetic_data.columns
        assert "open" in synthetic_data.columns
        assert "high" in synthetic_data.columns
        assert "low" in synthetic_data.columns
        assert "volume" in synthetic_data.columns

    def test_synthetic_data_positive_prices(self, synthetic_data):
        assert (synthetic_data["close"] > 0).all()
        assert (synthetic_data["high"] >= synthetic_data["low"]).all()

    def test_synthetic_pair_shape(self, synthetic_pair):
        assert len(synthetic_pair) == 500
        assert "close_a" in synthetic_pair.columns
        assert "close_b" in synthetic_pair.columns

    def test_synthetic_pair_correlation(self, synthetic_pair):
        corr = synthetic_pair["close_a"].pct_change().corr(
            synthetic_pair["close_b"].pct_change()
        )
        assert corr > 0.5  # should be meaningfully correlated

    def test_deterministic_seed(self):
        d1 = DataLoader.generate_synthetic(n_days=100, seed=123)
        d2 = DataLoader.generate_synthetic(n_days=100, seed=123)
        pd.testing.assert_frame_equal(d1, d2)


class TestBollingerBands:

    def test_signals_are_valid(self, synthetic_data):
        bb = BollingerBandStrategy(window=20, num_std=2.0)
        result = bb.generate_signals(synthetic_data)
        assert set(result["signal"].unique()).issubset({-1, 0, 1})

    def test_bands_created(self, synthetic_data):
        bb = BollingerBandStrategy()
        result = bb.generate_signals(synthetic_data)
        assert "upper_band" in result.columns
        assert "lower_band" in result.columns
        assert "sma" in result.columns

    def test_upper_above_lower(self, synthetic_data):
        bb = BollingerBandStrategy()
        result = bb.generate_signals(synthetic_data).dropna()
        assert (result["upper_band"] > result["lower_band"]).all()

    def test_sma_between_bands(self, synthetic_data):
        bb = BollingerBandStrategy()
        result = bb.generate_signals(synthetic_data).dropna()
        assert (result["sma"] <= result["upper_band"]).all()
        assert (result["sma"] >= result["lower_band"]).all()


class TestMovingAverageCrossover:

    def test_signals_are_valid(self, synthetic_data):
        ma = MovingAverageCrossover(fast_window=20, slow_window=50)
        result = ma.generate_signals(synthetic_data)
        assert set(result["signal"].unique()).issubset({-1, 0, 1})

    def test_fast_slow_created(self, synthetic_data):
        ma = MovingAverageCrossover(fast_window=20, slow_window=50)
        result = ma.generate_signals(synthetic_data)
        assert "fast_ma" in result.columns
        assert "slow_ma" in result.columns

    def test_invalid_windows(self):
        with pytest.raises(ValueError):
            MovingAverageCrossover(fast_window=200, slow_window=50)

    def test_ema_mode(self, synthetic_data):
        ma = MovingAverageCrossover(fast_window=20, slow_window=50, ma_type="ema")
        result = ma.generate_signals(synthetic_data)
        assert "fast_ma" in result.columns


class TestMeanReversion:

    def test_signals_are_valid(self, synthetic_data):
        mr = MeanReversionStrategy(window=30, entry_z=2.0, exit_z=0.5)
        result = mr.generate_signals(synthetic_data)
        assert set(result["signal"].unique()).issubset({-1, 0, 1})

    def test_z_score_created(self, synthetic_data):
        mr = MeanReversionStrategy()
        result = mr.generate_signals(synthetic_data)
        assert "z_score" in result.columns
        assert "rolling_mean" in result.columns

    def test_z_score_distribution(self, synthetic_data):
        mr = MeanReversionStrategy(window=60)
        result = mr.generate_signals(synthetic_data).dropna()
        assert result["z_score"].std() > 0.5  # should have reasonable spread


class TestPairsTrading:

    def test_signals_are_valid(self, synthetic_pair):
        pt = PairsTradingStrategy(window=30, entry_z=2.0, exit_z=0.5)
        result = pt.generate_signals(synthetic_pair)
        assert set(result["signal"].unique()).issubset({-1, 0, 1})

    def test_z_score_created(self, synthetic_pair):
        pt = PairsTradingStrategy()
        result = pt.generate_signals(synthetic_pair)
        assert "z_score" in result.columns
        assert "ratio" in result.columns


class TestBacktestEngine:

    def test_equity_starts_at_initial(self, engine, synthetic_data):
        bb = BollingerBandStrategy()
        result = engine.run(bb, synthetic_data)
        assert abs(result.data["strategy_equity"].iloc[0] - 100_000) < 1000

    def test_result_has_metrics(self, engine, synthetic_data):
        bb = BollingerBandStrategy()
        result = engine.run(bb, synthetic_data)
        assert "sharpe_ratio" in result.metrics
        assert "max_drawdown" in result.metrics
        assert "total_return" in result.metrics
        assert "win_rate" in result.metrics

    def test_no_negative_equity(self, engine, synthetic_data):
        bb = BollingerBandStrategy()
        result = engine.run(bb, synthetic_data)
        assert (result.data["strategy_equity"] > 0).all()

    def test_pairs_backtest(self, engine, synthetic_pair):
        pt = PairsTradingStrategy()
        result = engine.run_pairs(pt, synthetic_pair)
        assert "strategy_equity" in result.data.columns
        assert result.final_value > 0

    def test_commission_reduces_returns(self, synthetic_data):
        bb = BollingerBandStrategy()
        engine_no_cost = BacktestEngine(commission_pct=0, slippage_pct=0)
        engine_with_cost = BacktestEngine(commission_pct=0.01, slippage_pct=0.005)

        result_free = engine_no_cost.run(bb, synthetic_data)
        result_costly = engine_with_cost.run(bb, synthetic_data)

        assert result_free.final_value >= result_costly.final_value


class TestPerformanceMetrics:

    def test_sharpe_positive_for_good_returns(self):
        returns = pd.Series(np.random.normal(0.001, 0.01, 252))
        sharpe = PerformanceMetrics.sharpe_ratio(returns, risk_free_rate=0.0)
        assert sharpe > 0

    def test_max_drawdown_negative(self):
        returns = pd.Series([-0.01, -0.02, -0.03, 0.01, 0.02])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd < 0

    def test_max_drawdown_zero_for_all_positive(self):
        returns = pd.Series([0.01, 0.02, 0.01, 0.03])
        mdd = PerformanceMetrics.max_drawdown(returns)
        assert mdd == 0.0

    def test_win_rate_bounds(self):
        from backtester.engine import Trade
        trades = [
            Trade(None, None, 1, 100, 110, 10, pnl=100, return_pct=0.1),
            Trade(None, None, 1, 100, 90, 10, pnl=-100, return_pct=-0.1),
        ]
        wr = PerformanceMetrics.win_rate(trades)
        assert 0.0 <= wr <= 1.0
        assert wr == 0.5

    def test_annualized_return(self):
        daily_ret = 0.0004  # ~10% annual
        returns = pd.Series([daily_ret] * 252)
        ann = PerformanceMetrics.annualized_return(returns)
        assert 0.05 < ann < 0.15
