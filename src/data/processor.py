"""
Data processing utilities for market data
"""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Any
from datetime import datetime

from src.data.models import OHLCV, Quote, TimeInterval


class DataProcessor:
    """Utilities for processing market data"""

    @staticmethod
    def ohlcv_to_dataframe(ohlcv_list: List[OHLCV]) -> pd.DataFrame:
        """
        Convert list of OHLCV objects to pandas DataFrame

        Args:
            ohlcv_list: List of OHLCV objects

        Returns:
            DataFrame with OHLCV data indexed by timestamp
        """
        if not ohlcv_list:
            return pd.DataFrame()

        data = {
            'timestamp': [o.timestamp for o in ohlcv_list],
            'open': [o.open for o in ohlcv_list],
            'high': [o.high for o in ohlcv_list],
            'low': [o.low for o in ohlcv_list],
            'close': [o.close for o in ohlcv_list],
            'volume': [o.volume for o in ohlcv_list],
            'symbol': [o.symbol for o in ohlcv_list],
        }

        # Add optional fields if present
        if any(o.adjusted_close for o in ohlcv_list):
            data['adjusted_close'] = [o.adjusted_close for o in ohlcv_list]

        if any(o.vwap for o in ohlcv_list):
            data['vwap'] = [o.vwap for o in ohlcv_list]

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)

        return df

    @staticmethod
    def quotes_to_dataframe(quotes: List[Quote]) -> pd.DataFrame:
        """
        Convert list of Quote objects to pandas DataFrame

        Args:
            quotes: List of Quote objects

        Returns:
            DataFrame with quote data
        """
        if not quotes:
            return pd.DataFrame()

        data = {
            'timestamp': [q.timestamp for q in quotes],
            'symbol': [q.symbol for q in quotes],
            'price': [q.price for q in quotes],
            'bid': [q.bid for q in quotes],
            'ask': [q.ask for q in quotes],
            'volume': [q.volume for q in quotes],
            'change': [q.change for q in quotes],
            'change_percent': [q.change_percent for q in quotes],
        }

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)

        return df

    @staticmethod
    def calculate_returns(
        df: pd.DataFrame,
        price_column: str = 'close',
        method: str = 'simple'
    ) -> pd.Series:
        """
        Calculate returns from price data

        Args:
            df: DataFrame with price data
            price_column: Column name for prices
            method: 'simple' for arithmetic returns, 'log' for logarithmic returns

        Returns:
            Series of returns
        """
        prices = df[price_column]

        if method == 'log':
            returns = np.log(prices / prices.shift(1))
        else:
            returns = prices.pct_change()

        return returns

    @staticmethod
    def resample_ohlcv(
        df: pd.DataFrame,
        target_interval: str = 'D'
    ) -> pd.DataFrame:
        """
        Resample OHLCV data to a different time interval

        Args:
            df: DataFrame with OHLCV data
            target_interval: Target pandas frequency string (e.g., 'D', 'W', 'M', 'H')

        Returns:
            Resampled DataFrame
        """
        resampled = df.resample(target_interval).agg({
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum'
        })

        return resampled.dropna()

    @staticmethod
    def normalize_prices(df: pd.DataFrame, column: str = 'close') -> pd.Series:
        """
        Normalize prices to start at 100 (useful for comparison)

        Args:
            df: DataFrame with price data
            column: Column to normalize

        Returns:
            Normalized price series
        """
        prices = df[column]
        return (prices / prices.iloc[0]) * 100

    @staticmethod
    def fill_missing_data(
        df: pd.DataFrame,
        method: str = 'ffill',
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Fill missing data in DataFrame

        Args:
            df: DataFrame with potential missing values
            method: Fill method ('ffill', 'bfill', 'interpolate')
            limit: Maximum number of consecutive fills

        Returns:
            DataFrame with filled values
        """
        if method == 'interpolate':
            return df.interpolate(limit=limit)
        elif method == 'bfill':
            return df.bfill(limit=limit)
        else:
            return df.ffill(limit=limit)

    @staticmethod
    def detect_outliers(
        df: pd.DataFrame,
        column: str = 'close',
        method: str = 'zscore',
        threshold: float = 3.0
    ) -> pd.Series:
        """
        Detect outliers in price data

        Args:
            df: DataFrame with price data
            column: Column to check
            method: Detection method ('zscore', 'iqr')
            threshold: Threshold for outlier detection

        Returns:
            Boolean series indicating outliers
        """
        data = df[column]

        if method == 'iqr':
            q1 = data.quantile(0.25)
            q3 = data.quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - threshold * iqr
            upper_bound = q3 + threshold * iqr
            return (data < lower_bound) | (data > upper_bound)
        else:
            z_scores = np.abs((data - data.mean()) / data.std())
            return z_scores > threshold

    @staticmethod
    def merge_market_data(
        dataframes: Dict[str, pd.DataFrame],
        on: str = 'timestamp',
        how: str = 'outer'
    ) -> pd.DataFrame:
        """
        Merge multiple market data DataFrames

        Args:
            dataframes: Dictionary of symbol -> DataFrame
            on: Column to merge on
            how: Merge type ('outer', 'inner', 'left', 'right')

        Returns:
            Merged DataFrame with multi-level columns
        """
        result = None

        for symbol, df in dataframes.items():
            df_copy = df.copy()
            df_copy.columns = [f"{symbol}_{col}" for col in df_copy.columns]

            if result is None:
                result = df_copy
            else:
                result = result.join(df_copy, how=how)

        return result if result is not None else pd.DataFrame()
