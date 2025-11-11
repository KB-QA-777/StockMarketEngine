"""
Technical analysis indicators and tools
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple


class TechnicalAnalyzer:
    """Technical analysis indicators calculator"""

    @staticmethod
    def sma(data: pd.Series, period: int = 20) -> pd.Series:
        """
        Simple Moving Average

        Args:
            data: Price data series
            period: Period for calculation

        Returns:
            SMA series
        """
        return data.rolling(window=period).mean()

    @staticmethod
    def ema(data: pd.Series, period: int = 20) -> pd.Series:
        """
        Exponential Moving Average

        Args:
            data: Price data series
            period: Period for calculation

        Returns:
            EMA series
        """
        return data.ewm(span=period, adjust=False).mean()

    @staticmethod
    def rsi(data: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index

        Args:
            data: Price data series
            period: Period for calculation (typically 14)

        Returns:
            RSI series (0-100)
        """
        delta = data.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))

        return rsi

    @staticmethod
    def macd(
        data: pd.Series,
        fast_period: int = 12,
        slow_period: int = 26,
        signal_period: int = 9
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Moving Average Convergence Divergence

        Args:
            data: Price data series
            fast_period: Fast EMA period
            slow_period: Slow EMA period
            signal_period: Signal line EMA period

        Returns:
            Tuple of (MACD line, Signal line, Histogram)
        """
        fast_ema = TechnicalAnalyzer.ema(data, fast_period)
        slow_ema = TechnicalAnalyzer.ema(data, slow_period)

        macd_line = fast_ema - slow_ema
        signal_line = TechnicalAnalyzer.ema(macd_line, signal_period)
        histogram = macd_line - signal_line

        return macd_line, signal_line, histogram

    @staticmethod
    def bollinger_bands(
        data: pd.Series,
        period: int = 20,
        num_std: float = 2.0
    ) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """
        Bollinger Bands

        Args:
            data: Price data series
            period: Period for calculation
            num_std: Number of standard deviations

        Returns:
            Tuple of (Upper band, Middle band, Lower band)
        """
        middle_band = TechnicalAnalyzer.sma(data, period)
        std = data.rolling(window=period).std()

        upper_band = middle_band + (std * num_std)
        lower_band = middle_band - (std * num_std)

        return upper_band, middle_band, lower_band

    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range

        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            period: Period for calculation

        Returns:
            ATR series
        """
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())

        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()

        return atr

    @staticmethod
    def stochastic_oscillator(
        df: pd.DataFrame,
        period: int = 14,
        smooth_k: int = 3,
        smooth_d: int = 3
    ) -> Tuple[pd.Series, pd.Series]:
        """
        Stochastic Oscillator

        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            period: Lookback period
            smooth_k: %K smoothing period
            smooth_d: %D smoothing period

        Returns:
            Tuple of (%K, %D)
        """
        low_min = df['low'].rolling(window=period).min()
        high_max = df['high'].rolling(window=period).max()

        k = 100 * ((df['close'] - low_min) / (high_max - low_min))
        k = k.rolling(window=smooth_k).mean()
        d = k.rolling(window=smooth_d).mean()

        return k, d

    @staticmethod
    def obv(df: pd.DataFrame) -> pd.Series:
        """
        On-Balance Volume

        Args:
            df: DataFrame with 'close' and 'volume' columns

        Returns:
            OBV series
        """
        obv = pd.Series(index=df.index, dtype=float)
        obv.iloc[0] = df['volume'].iloc[0]

        for i in range(1, len(df)):
            if df['close'].iloc[i] > df['close'].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] + df['volume'].iloc[i]
            elif df['close'].iloc[i] < df['close'].iloc[i - 1]:
                obv.iloc[i] = obv.iloc[i - 1] - df['volume'].iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i - 1]

        return obv

    @staticmethod
    def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average Directional Index

        Args:
            df: DataFrame with 'high', 'low', 'close' columns
            period: Period for calculation

        Returns:
            ADX series
        """
        high = df['high']
        low = df['low']
        close = df['close']

        # Calculate +DM and -DM
        plus_dm = high.diff()
        minus_dm = -low.diff()

        plus_dm[plus_dm < 0] = 0
        minus_dm[minus_dm < 0] = 0

        # Calculate ATR
        atr = TechnicalAnalyzer.atr(df, period)

        # Calculate +DI and -DI
        plus_di = 100 * (plus_dm.rolling(window=period).mean() / atr)
        minus_di = 100 * (minus_dm.rolling(window=period).mean() / atr)

        # Calculate DX
        dx = 100 * abs(plus_di - minus_di) / (plus_di + minus_di)

        # Calculate ADX
        adx = dx.rolling(window=period).mean()

        return adx

    @staticmethod
    def vwap(df: pd.DataFrame) -> pd.Series:
        """
        Volume Weighted Average Price

        Args:
            df: DataFrame with 'high', 'low', 'close', 'volume' columns

        Returns:
            VWAP series
        """
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        vwap = (typical_price * df['volume']).cumsum() / df['volume'].cumsum()

        return vwap

    @staticmethod
    def fibonacci_retracement(high: float, low: float) -> dict:
        """
        Calculate Fibonacci retracement levels

        Args:
            high: High price
            low: Low price

        Returns:
            Dictionary of Fibonacci levels
        """
        diff = high - low

        levels = {
            '0.0%': high,
            '23.6%': high - 0.236 * diff,
            '38.2%': high - 0.382 * diff,
            '50.0%': high - 0.5 * diff,
            '61.8%': high - 0.618 * diff,
            '78.6%': high - 0.786 * diff,
            '100.0%': low,
        }

        return levels

    @staticmethod
    def pivot_points(df: pd.DataFrame) -> dict:
        """
        Calculate pivot points

        Args:
            df: DataFrame with 'high', 'low', 'close' columns

        Returns:
            Dictionary of pivot levels
        """
        high = df['high'].iloc[-1]
        low = df['low'].iloc[-1]
        close = df['close'].iloc[-1]

        pivot = (high + low + close) / 3

        r1 = 2 * pivot - low
        r2 = pivot + (high - low)
        r3 = high + 2 * (pivot - low)

        s1 = 2 * pivot - high
        s2 = pivot - (high - low)
        s3 = low - 2 * (high - pivot)

        return {
            'pivot': pivot,
            'r1': r1,
            'r2': r2,
            'r3': r3,
            's1': s1,
            's2': s2,
            's3': s3,
        }

    @staticmethod
    def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Add all common technical indicators to a DataFrame

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added indicator columns
        """
        result = df.copy()

        # Moving averages
        result['sma_20'] = TechnicalAnalyzer.sma(df['close'], 20)
        result['sma_50'] = TechnicalAnalyzer.sma(df['close'], 50)
        result['sma_200'] = TechnicalAnalyzer.sma(df['close'], 200)
        result['ema_12'] = TechnicalAnalyzer.ema(df['close'], 12)
        result['ema_26'] = TechnicalAnalyzer.ema(df['close'], 26)

        # RSI
        result['rsi'] = TechnicalAnalyzer.rsi(df['close'])

        # MACD
        macd, signal, hist = TechnicalAnalyzer.macd(df['close'])
        result['macd'] = macd
        result['macd_signal'] = signal
        result['macd_hist'] = hist

        # Bollinger Bands
        upper, middle, lower = TechnicalAnalyzer.bollinger_bands(df['close'])
        result['bb_upper'] = upper
        result['bb_middle'] = middle
        result['bb_lower'] = lower

        # ATR
        result['atr'] = TechnicalAnalyzer.atr(df)

        # Stochastic
        k, d = TechnicalAnalyzer.stochastic_oscillator(df)
        result['stoch_k'] = k
        result['stoch_d'] = d

        # OBV
        result['obv'] = TechnicalAnalyzer.obv(df)

        # ADX
        result['adx'] = TechnicalAnalyzer.adx(df)

        # VWAP
        result['vwap'] = TechnicalAnalyzer.vwap(df)

        return result
