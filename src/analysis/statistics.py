"""
Statistical analysis tools for market data
"""

import pandas as pd
import numpy as np
from scipy import stats
from typing import Dict, Any, Optional, Tuple


class StatisticalAnalyzer:
    """Statistical analysis tools for market data"""

    @staticmethod
    def basic_stats(data: pd.Series) -> Dict[str, float]:
        """
        Calculate basic statistical measures

        Args:
            data: Price or returns data

        Returns:
            Dictionary of statistics
        """
        return {
            'mean': data.mean(),
            'median': data.median(),
            'std': data.std(),
            'variance': data.var(),
            'min': data.min(),
            'max': data.max(),
            'skewness': data.skew(),
            'kurtosis': data.kurtosis(),
        }

    @staticmethod
    def volatility(returns: pd.Series, annualize: bool = True, periods: int = 252) -> float:
        """
        Calculate volatility (standard deviation of returns)

        Args:
            returns: Return series
            annualize: Whether to annualize the volatility
            periods: Number of periods per year (252 for daily, 12 for monthly)

        Returns:
            Volatility value
        """
        vol = returns.std()

        if annualize:
            vol = vol * np.sqrt(periods)

        return vol

    @staticmethod
    def sharpe_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods: int = 252
    ) -> float:
        """
        Calculate Sharpe ratio

        Args:
            returns: Return series
            risk_free_rate: Risk-free rate (annualized)
            periods: Number of periods per year

        Returns:
            Sharpe ratio
        """
        excess_returns = returns - (risk_free_rate / periods)
        return np.sqrt(periods) * excess_returns.mean() / returns.std()

    @staticmethod
    def sortino_ratio(
        returns: pd.Series,
        risk_free_rate: float = 0.0,
        periods: int = 252
    ) -> float:
        """
        Calculate Sortino ratio (uses downside deviation)

        Args:
            returns: Return series
            risk_free_rate: Risk-free rate (annualized)
            periods: Number of periods per year

        Returns:
            Sortino ratio
        """
        excess_returns = returns - (risk_free_rate / periods)
        downside_returns = returns[returns < 0]

        if len(downside_returns) == 0:
            return np.inf

        downside_std = downside_returns.std()
        return np.sqrt(periods) * excess_returns.mean() / downside_std

    @staticmethod
    def max_drawdown(prices: pd.Series) -> Tuple[float, pd.Timestamp, pd.Timestamp]:
        """
        Calculate maximum drawdown

        Args:
            prices: Price series

        Returns:
            Tuple of (max drawdown, peak date, trough date)
        """
        cumulative = (1 + prices.pct_change()).cumprod()
        running_max = cumulative.cummax()
        drawdown = (cumulative - running_max) / running_max

        max_dd = drawdown.min()
        trough_date = drawdown.idxmin()

        # Find peak date (last peak before trough)
        peak_date = running_max[:trough_date].idxmax()

        return max_dd, peak_date, trough_date

    @staticmethod
    def value_at_risk(
        returns: pd.Series,
        confidence_level: float = 0.95,
        method: str = 'historical'
    ) -> float:
        """
        Calculate Value at Risk (VaR)

        Args:
            returns: Return series
            confidence_level: Confidence level (e.g., 0.95 for 95%)
            method: 'historical', 'parametric', or 'cornish_fisher'

        Returns:
            VaR value (positive number representing potential loss)
        """
        if method == 'historical':
            return -np.percentile(returns, (1 - confidence_level) * 100)

        elif method == 'parametric':
            mean = returns.mean()
            std = returns.std()
            z_score = stats.norm.ppf(1 - confidence_level)
            return -(mean + z_score * std)

        elif method == 'cornish_fisher':
            mean = returns.mean()
            std = returns.std()
            skew = returns.skew()
            kurt = returns.kurtosis()

            z = stats.norm.ppf(1 - confidence_level)
            z_cf = (z +
                    (z**2 - 1) * skew / 6 +
                    (z**3 - 3*z) * kurt / 24 -
                    (2*z**3 - 5*z) * skew**2 / 36)

            return -(mean + z_cf * std)

        else:
            raise ValueError(f"Unknown VaR method: {method}")

    @staticmethod
    def conditional_var(returns: pd.Series, confidence_level: float = 0.95) -> float:
        """
        Calculate Conditional Value at Risk (CVaR) / Expected Shortfall

        Args:
            returns: Return series
            confidence_level: Confidence level

        Returns:
            CVaR value
        """
        var = StatisticalAnalyzer.value_at_risk(returns, confidence_level)
        return -returns[returns <= -var].mean()

    @staticmethod
    def beta(returns: pd.Series, market_returns: pd.Series) -> float:
        """
        Calculate beta relative to market

        Args:
            returns: Asset return series
            market_returns: Market return series

        Returns:
            Beta value
        """
        covariance = returns.cov(market_returns)
        market_variance = market_returns.var()

        return covariance / market_variance

    @staticmethod
    def alpha(
        returns: pd.Series,
        market_returns: pd.Series,
        risk_free_rate: float = 0.0
    ) -> float:
        """
        Calculate Jensen's alpha

        Args:
            returns: Asset return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate

        Returns:
            Alpha value
        """
        beta = StatisticalAnalyzer.beta(returns, market_returns)
        asset_return = returns.mean()
        market_return = market_returns.mean()

        return asset_return - (risk_free_rate + beta * (market_return - risk_free_rate))

    @staticmethod
    def correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate correlation matrix for multiple assets

        Args:
            returns_df: DataFrame with returns for multiple assets

        Returns:
            Correlation matrix
        """
        return returns_df.corr()

    @staticmethod
    def rolling_volatility(
        returns: pd.Series,
        window: int = 30,
        annualize: bool = True,
        periods: int = 252
    ) -> pd.Series:
        """
        Calculate rolling volatility

        Args:
            returns: Return series
            window: Rolling window size
            annualize: Whether to annualize
            periods: Periods per year

        Returns:
            Rolling volatility series
        """
        rolling_vol = returns.rolling(window=window).std()

        if annualize:
            rolling_vol = rolling_vol * np.sqrt(periods)

        return rolling_vol

    @staticmethod
    def hurst_exponent(prices: pd.Series) -> float:
        """
        Calculate Hurst exponent (measure of long-term memory)
        H < 0.5: Mean-reverting
        H = 0.5: Random walk
        H > 0.5: Trending

        Args:
            prices: Price series

        Returns:
            Hurst exponent
        """
        lags = range(2, 100)
        tau = [np.std(np.subtract(prices[lag:], prices[:-lag])) for lag in lags]

        # Linear fit to log-log plot
        poly = np.polyfit(np.log(lags), np.log(tau), 1)

        return poly[0] * 2.0

    @staticmethod
    def autocorrelation(data: pd.Series, max_lag: int = 40) -> pd.Series:
        """
        Calculate autocorrelation function

        Args:
            data: Data series
            max_lag: Maximum lag to calculate

        Returns:
            Autocorrelation series
        """
        return pd.Series([data.autocorr(lag=i) for i in range(max_lag + 1)])

    @staticmethod
    def performance_summary(
        prices: pd.Series,
        market_prices: Optional[pd.Series] = None,
        risk_free_rate: float = 0.0,
        periods: int = 252
    ) -> Dict[str, Any]:
        """
        Generate comprehensive performance summary

        Args:
            prices: Price series
            market_prices: Market price series (optional, for beta/alpha)
            risk_free_rate: Risk-free rate
            periods: Periods per year

        Returns:
            Dictionary with performance metrics
        """
        returns = prices.pct_change().dropna()

        summary = {
            'total_return': (prices.iloc[-1] / prices.iloc[0] - 1) * 100,
            'annualized_return': ((prices.iloc[-1] / prices.iloc[0]) ** (periods / len(prices)) - 1) * 100,
            'volatility': StatisticalAnalyzer.volatility(returns, periods=periods) * 100,
            'sharpe_ratio': StatisticalAnalyzer.sharpe_ratio(returns, risk_free_rate, periods),
            'sortino_ratio': StatisticalAnalyzer.sortino_ratio(returns, risk_free_rate, periods),
        }

        max_dd, peak_date, trough_date = StatisticalAnalyzer.max_drawdown(prices)
        summary['max_drawdown'] = max_dd * 100
        summary['max_drawdown_peak'] = peak_date
        summary['max_drawdown_trough'] = trough_date

        summary['var_95'] = StatisticalAnalyzer.value_at_risk(returns, 0.95) * 100
        summary['cvar_95'] = StatisticalAnalyzer.conditional_var(returns, 0.95) * 100

        if market_prices is not None:
            market_returns = market_prices.pct_change().dropna()
            summary['beta'] = StatisticalAnalyzer.beta(returns, market_returns)
            summary['alpha'] = StatisticalAnalyzer.alpha(returns, market_returns, risk_free_rate) * 100

        return summary
