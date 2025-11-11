"""
Tests for statistical analysis
"""

import pytest
import pandas as pd
import numpy as np
from src.analysis.statistics import StatisticalAnalyzer


class TestStatisticalAnalyzer:
    """Test statistical analysis functions"""

    @pytest.fixture
    def sample_returns(self):
        """Create sample return data"""
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252) * 0.01)  # 1 year of daily returns
        return returns

    @pytest.fixture
    def sample_prices(self):
        """Create sample price data"""
        np.random.seed(42)
        returns = pd.Series(np.random.randn(252) * 0.01)
        prices = (1 + returns).cumprod() * 100
        prices.index = pd.date_range('2023-01-01', periods=252)
        return prices

    def test_basic_stats(self, sample_returns):
        """Test basic statistics calculation"""
        stats = StatisticalAnalyzer.basic_stats(sample_returns)

        assert 'mean' in stats
        assert 'median' in stats
        assert 'std' in stats
        assert 'variance' in stats
        assert 'min' in stats
        assert 'max' in stats
        assert 'skewness' in stats
        assert 'kurtosis' in stats

        # Basic sanity checks
        assert stats['variance'] == pytest.approx(stats['std'] ** 2)
        assert stats['min'] <= stats['median'] <= stats['max']

    def test_volatility(self, sample_returns):
        """Test volatility calculation"""
        vol_daily = StatisticalAnalyzer.volatility(sample_returns, annualize=False)
        vol_annual = StatisticalAnalyzer.volatility(sample_returns, annualize=True)

        assert vol_daily > 0
        assert vol_annual > vol_daily  # Annualized should be larger
        assert vol_annual == pytest.approx(vol_daily * np.sqrt(252))

    def test_sharpe_ratio(self, sample_returns):
        """Test Sharpe ratio calculation"""
        sharpe = StatisticalAnalyzer.sharpe_ratio(sample_returns, risk_free_rate=0.02)

        assert isinstance(sharpe, float)
        # Sharpe ratio can be positive or negative

    def test_sortino_ratio(self, sample_returns):
        """Test Sortino ratio calculation"""
        sortino = StatisticalAnalyzer.sortino_ratio(sample_returns, risk_free_rate=0.02)

        assert isinstance(sortino, float)

    def test_max_drawdown(self, sample_prices):
        """Test maximum drawdown calculation"""
        max_dd, peak_date, trough_date = StatisticalAnalyzer.max_drawdown(sample_prices)

        assert max_dd <= 0  # Drawdown should be negative or zero
        assert isinstance(peak_date, pd.Timestamp)
        assert isinstance(trough_date, pd.Timestamp)
        assert peak_date <= trough_date  # Peak should come before trough

    def test_value_at_risk(self, sample_returns):
        """Test VaR calculation"""
        var_hist = StatisticalAnalyzer.value_at_risk(
            sample_returns, 0.95, method='historical'
        )
        var_param = StatisticalAnalyzer.value_at_risk(
            sample_returns, 0.95, method='parametric'
        )

        assert var_hist >= 0  # VaR should be positive
        assert var_param >= 0

    def test_conditional_var(self, sample_returns):
        """Test CVaR calculation"""
        cvar = StatisticalAnalyzer.conditional_var(sample_returns, 0.95)

        assert cvar >= 0  # CVaR should be positive

        # CVaR should be >= VaR
        var = StatisticalAnalyzer.value_at_risk(sample_returns, 0.95)
        assert cvar >= var

    def test_beta(self, sample_returns):
        """Test beta calculation"""
        # Create correlated market returns
        np.random.seed(42)
        market_returns = pd.Series(np.random.randn(len(sample_returns)) * 0.01)

        beta = StatisticalAnalyzer.beta(sample_returns, market_returns)

        assert isinstance(beta, float)

    def test_alpha(self, sample_returns):
        """Test alpha calculation"""
        np.random.seed(42)
        market_returns = pd.Series(np.random.randn(len(sample_returns)) * 0.01)

        alpha = StatisticalAnalyzer.alpha(sample_returns, market_returns, risk_free_rate=0.02)

        assert isinstance(alpha, float)

    def test_correlation_matrix(self):
        """Test correlation matrix calculation"""
        np.random.seed(42)

        # Create multi-asset returns
        returns_df = pd.DataFrame({
            'Asset1': np.random.randn(100) * 0.01,
            'Asset2': np.random.randn(100) * 0.01,
            'Asset3': np.random.randn(100) * 0.01,
        })

        corr_matrix = StatisticalAnalyzer.correlation_matrix(returns_df)

        assert corr_matrix.shape == (3, 3)
        # Diagonal should be 1
        np.testing.assert_array_almost_equal(np.diag(corr_matrix), [1, 1, 1])
        # Should be symmetric
        np.testing.assert_array_almost_equal(corr_matrix, corr_matrix.T)

    def test_rolling_volatility(self, sample_returns):
        """Test rolling volatility calculation"""
        rolling_vol = StatisticalAnalyzer.rolling_volatility(
            sample_returns, window=30, annualize=True
        )

        assert len(rolling_vol) == len(sample_returns)
        assert rolling_vol.isna().sum() == 29  # First 29 values should be NaN

    def test_performance_summary(self, sample_prices):
        """Test performance summary generation"""
        summary = StatisticalAnalyzer.performance_summary(sample_prices)

        expected_keys = [
            'total_return', 'annualized_return', 'volatility',
            'sharpe_ratio', 'sortino_ratio', 'max_drawdown',
            'max_drawdown_peak', 'max_drawdown_trough',
            'var_95', 'cvar_95'
        ]

        for key in expected_keys:
            assert key in summary

        # Sanity checks
        assert isinstance(summary['total_return'], float)
        assert isinstance(summary['volatility'], float)
        assert summary['max_drawdown'] <= 0
