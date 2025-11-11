"""
Tests for technical analysis
"""

import pytest
import pandas as pd
import numpy as np
from src.analysis.technical import TechnicalAnalyzer


class TestTechnicalAnalyzer:
    """Test technical analysis functions"""

    @pytest.fixture
    def sample_prices(self):
        """Create sample price data"""
        np.random.seed(42)
        prices = pd.Series(100 + np.cumsum(np.random.randn(100) * 2))
        return prices

    @pytest.fixture
    def sample_ohlcv(self):
        """Create sample OHLCV dataframe"""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=100)

        close_prices = 100 + np.cumsum(np.random.randn(100) * 2)

        df = pd.DataFrame({
            'open': close_prices - np.random.rand(100),
            'high': close_prices + np.random.rand(100) * 2,
            'low': close_prices - np.random.rand(100) * 2,
            'close': close_prices,
            'volume': np.random.randint(1000000, 10000000, 100)
        }, index=dates)

        return df

    def test_sma(self, sample_prices):
        """Test Simple Moving Average"""
        sma = TechnicalAnalyzer.sma(sample_prices, period=20)

        assert len(sma) == len(sample_prices)
        assert not sma.isna().all()
        # First 19 values should be NaN
        assert sma.isna().sum() == 19

    def test_ema(self, sample_prices):
        """Test Exponential Moving Average"""
        ema = TechnicalAnalyzer.ema(sample_prices, period=20)

        assert len(ema) == len(sample_prices)
        assert not ema.isna().all()

    def test_rsi(self, sample_prices):
        """Test RSI calculation"""
        rsi = TechnicalAnalyzer.rsi(sample_prices, period=14)

        assert len(rsi) == len(sample_prices)
        # RSI should be between 0 and 100
        valid_rsi = rsi.dropna()
        assert (valid_rsi >= 0).all()
        assert (valid_rsi <= 100).all()

    def test_macd(self, sample_prices):
        """Test MACD calculation"""
        macd, signal, hist = TechnicalAnalyzer.macd(sample_prices)

        assert len(macd) == len(sample_prices)
        assert len(signal) == len(sample_prices)
        assert len(hist) == len(sample_prices)

        # Histogram should be MACD - Signal
        valid_idx = ~(macd.isna() | signal.isna())
        np.testing.assert_array_almost_equal(
            hist[valid_idx],
            macd[valid_idx] - signal[valid_idx]
        )

    def test_bollinger_bands(self, sample_prices):
        """Test Bollinger Bands"""
        upper, middle, lower = TechnicalAnalyzer.bollinger_bands(sample_prices, period=20)

        assert len(upper) == len(sample_prices)
        assert len(middle) == len(sample_prices)
        assert len(lower) == len(sample_prices)

        # Upper should be above middle, middle above lower
        valid_idx = ~upper.isna()
        assert (upper[valid_idx] >= middle[valid_idx]).all()
        assert (middle[valid_idx] >= lower[valid_idx]).all()

    def test_atr(self, sample_ohlcv):
        """Test Average True Range"""
        atr = TechnicalAnalyzer.atr(sample_ohlcv, period=14)

        assert len(atr) == len(sample_ohlcv)
        # ATR should be positive
        valid_atr = atr.dropna()
        assert (valid_atr >= 0).all()

    def test_stochastic_oscillator(self, sample_ohlcv):
        """Test Stochastic Oscillator"""
        k, d = TechnicalAnalyzer.stochastic_oscillator(sample_ohlcv, period=14)

        assert len(k) == len(sample_ohlcv)
        assert len(d) == len(sample_ohlcv)

        # Values should be between 0 and 100
        valid_k = k.dropna()
        valid_d = d.dropna()

        assert (valid_k >= 0).all()
        assert (valid_k <= 100).all()
        assert (valid_d >= 0).all()
        assert (valid_d <= 100).all()

    def test_fibonacci_retracement(self):
        """Test Fibonacci retracement levels"""
        high = 150.0
        low = 100.0

        levels = TechnicalAnalyzer.fibonacci_retracement(high, low)

        assert levels['0.0%'] == high
        assert levels['100.0%'] == low
        assert levels['50.0%'] == 125.0

        # Check order
        assert levels['0.0%'] > levels['23.6%'] > levels['38.2%'] > levels['50.0%']

    def test_pivot_points(self, sample_ohlcv):
        """Test pivot point calculation"""
        pivots = TechnicalAnalyzer.pivot_points(sample_ohlcv)

        assert 'pivot' in pivots
        assert 'r1' in pivots and 'r2' in pivots and 'r3' in pivots
        assert 's1' in pivots and 's2' in pivots and 's3' in pivots

        # Resistance levels should be above pivot
        assert pivots['r1'] > pivots['pivot']
        assert pivots['r2'] > pivots['r1']
        assert pivots['r3'] > pivots['r2']

        # Support levels should be below pivot
        assert pivots['s1'] < pivots['pivot']
        assert pivots['s2'] < pivots['s1']
        assert pivots['s3'] < pivots['s2']

    def test_add_all_indicators(self, sample_ohlcv):
        """Test adding all indicators at once"""
        df_with_indicators = TechnicalAnalyzer.add_all_indicators(sample_ohlcv)

        # Check that indicator columns were added
        expected_indicators = [
            'sma_20', 'sma_50', 'sma_200', 'ema_12', 'ema_26',
            'rsi', 'macd', 'macd_signal', 'macd_hist',
            'bb_upper', 'bb_middle', 'bb_lower',
            'atr', 'stoch_k', 'stoch_d', 'obv', 'adx', 'vwap'
        ]

        for indicator in expected_indicators:
            assert indicator in df_with_indicators.columns

        # Original columns should still be present
        assert 'close' in df_with_indicators.columns
        assert 'open' in df_with_indicators.columns
