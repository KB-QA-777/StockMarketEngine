"""
Base connector interface for market data providers
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime

from src.data.models import MarketData, Quote, OHLCV, Ticker, TimeInterval


class BaseConnector(ABC):
    """Abstract base class for market data connectors"""

    def __init__(self, api_key: Optional[str] = None, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the connector

        Args:
            api_key: API key for the data provider
            config: Additional configuration options
        """
        self.api_key = api_key
        self.config = config or {}
        self.rate_limit = self.config.get('rate_limit', 5)
        self.timeout = self.config.get('timeout', 30)

    @abstractmethod
    def get_quote(self, symbol: str) -> Optional[Quote]:
        """
        Get real-time quote for a symbol

        Args:
            symbol: Ticker symbol

        Returns:
            Quote object or None if not found
        """
        pass

    @abstractmethod
    def get_ohlcv(
        self,
        symbol: str,
        interval: TimeInterval = TimeInterval.ONE_DAY,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100
    ) -> List[OHLCV]:
        """
        Get historical OHLCV data

        Args:
            symbol: Ticker symbol
            interval: Time interval for data
            start_date: Start date for historical data
            end_date: End date for historical data
            limit: Maximum number of records to return

        Returns:
            List of OHLCV objects
        """
        pass

    @abstractmethod
    def get_ticker_info(self, symbol: str) -> Optional[Ticker]:
        """
        Get information about a ticker

        Args:
            symbol: Ticker symbol

        Returns:
            Ticker object or None if not found
        """
        pass

    @abstractmethod
    def search_symbols(self, query: str) -> List[Ticker]:
        """
        Search for symbols matching a query

        Args:
            query: Search query

        Returns:
            List of matching tickers
        """
        pass

    def get_market_data(
        self,
        symbol: str,
        include_quote: bool = True,
        include_ohlcv: bool = True,
        interval: TimeInterval = TimeInterval.ONE_DAY,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
    ) -> Optional[MarketData]:
        """
        Get comprehensive market data for a symbol

        Args:
            symbol: Ticker symbol
            include_quote: Whether to include real-time quote
            include_ohlcv: Whether to include historical OHLCV data
            interval: Time interval for OHLCV data
            start_date: Start date for historical data
            end_date: End date for historical data

        Returns:
            MarketData object or None if not found
        """
        ticker_info = self.get_ticker_info(symbol)
        if not ticker_info:
            return None

        market_data = MarketData(
            ticker=ticker_info,
            source=self.__class__.__name__,
            timestamp=datetime.now()
        )

        if include_quote:
            quote = self.get_quote(symbol)
            if quote:
                market_data.quotes.append(quote)

        if include_ohlcv:
            ohlcv_data = self.get_ohlcv(
                symbol,
                interval=interval,
                start_date=start_date,
                end_date=end_date
            )
            market_data.ohlcv = ohlcv_data

        return market_data

    def get_multiple_quotes(self, symbols: List[str]) -> Dict[str, Quote]:
        """
        Get quotes for multiple symbols

        Args:
            symbols: List of ticker symbols

        Returns:
            Dictionary mapping symbols to quotes
        """
        quotes = {}
        for symbol in symbols:
            quote = self.get_quote(symbol)
            if quote:
                quotes[symbol] = quote
        return quotes

    @abstractmethod
    def validate_connection(self) -> bool:
        """
        Validate the connection to the data provider

        Returns:
            True if connection is valid, False otherwise
        """
        pass

    def __repr__(self):
        return f"{self.__class__.__name__}(api_key={'***' if self.api_key else None})"
