"""
Alpha Vantage connector implementation
"""

import requests
from typing import List, Optional, Dict, Any
from datetime import datetime
import time
import logging

from src.data.models import Quote, OHLCV, Ticker, TimeInterval, MarketType
from src.connectors.base import BaseConnector

logger = logging.getLogger(__name__)


class AlphaVantageConnector(BaseConnector):
    """Connector for Alpha Vantage API"""

    BASE_URL = "https://www.alphavantage.co/query"

    def __init__(self, api_key: str, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Alpha Vantage connector

        Args:
            api_key: Alpha Vantage API key
            config: Configuration options
        """
        super().__init__(api_key=api_key, config=config)
        self._last_request_time = 0
        self._min_request_interval = 1.0 / self.rate_limit  # Rate limiting

        self._interval_mapping = {
            TimeInterval.ONE_MINUTE: "1min",
            TimeInterval.FIVE_MINUTES: "5min",
            TimeInterval.FIFTEEN_MINUTES: "15min",
            TimeInterval.THIRTY_MINUTES: "30min",
            TimeInterval.ONE_HOUR: "60min",
            TimeInterval.ONE_DAY: "daily",
            TimeInterval.ONE_WEEK: "weekly",
            TimeInterval.ONE_MONTH: "monthly",
        }

    def _rate_limit_wait(self):
        """Implement rate limiting"""
        current_time = time.time()
        time_since_last_request = current_time - self._last_request_time

        if time_since_last_request < self._min_request_interval:
            time.sleep(self._min_request_interval - time_since_last_request)

        self._last_request_time = time.time()

    def _make_request(self, params: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Make API request with rate limiting

        Args:
            params: Request parameters

        Returns:
            Response data or None if error
        """
        self._rate_limit_wait()

        params['apikey'] = self.api_key

        try:
            response = requests.get(
                self.BASE_URL,
                params=params,
                timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()

            # Check for API errors
            if 'Error Message' in data:
                logger.error(f"API Error: {data['Error Message']}")
                return None
            if 'Note' in data:
                logger.warning(f"API Note (rate limit?): {data['Note']}")
                return None

            return data

        except requests.exceptions.RequestException as e:
            logger.error(f"Request error: {str(e)}")
            return None

    def get_quote(self, symbol: str) -> Optional[Quote]:
        """
        Get real-time quote from Alpha Vantage

        Args:
            symbol: Ticker symbol

        Returns:
            Quote object or None if not found
        """
        params = {
            'function': 'GLOBAL_QUOTE',
            'symbol': symbol
        }

        data = self._make_request(params)
        if not data or 'Global Quote' not in data:
            return None

        quote_data = data['Global Quote']

        if not quote_data or '05. price' not in quote_data:
            return None

        return Quote(
            symbol=symbol,
            timestamp=datetime.now(),
            price=float(quote_data.get('05. price', 0)),
            volume=int(quote_data.get('06. volume', 0)),
            last_trade_time=datetime.strptime(
                quote_data.get('07. latest trading day', ''),
                '%Y-%m-%d'
            ) if quote_data.get('07. latest trading day') else None
        )

    def get_ohlcv(
        self,
        symbol: str,
        interval: TimeInterval = TimeInterval.ONE_DAY,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100
    ) -> List[OHLCV]:
        """
        Get historical OHLCV data from Alpha Vantage

        Args:
            symbol: Ticker symbol
            interval: Time interval for data
            start_date: Start date for historical data
            end_date: End date for historical data
            limit: Maximum number of records to return

        Returns:
            List of OHLCV objects
        """
        av_interval = self._interval_mapping.get(interval, "daily")

        # Determine function based on interval
        if interval in [TimeInterval.ONE_MINUTE, TimeInterval.FIVE_MINUTES,
                        TimeInterval.FIFTEEN_MINUTES, TimeInterval.THIRTY_MINUTES,
                        TimeInterval.ONE_HOUR]:
            function = 'TIME_SERIES_INTRADAY'
            params = {
                'function': function,
                'symbol': symbol,
                'interval': av_interval,
                'outputsize': 'full'
            }
        elif interval == TimeInterval.ONE_DAY:
            function = 'TIME_SERIES_DAILY'
            params = {
                'function': function,
                'symbol': symbol,
                'outputsize': 'full'
            }
        elif interval == TimeInterval.ONE_WEEK:
            function = 'TIME_SERIES_WEEKLY'
            params = {
                'function': function,
                'symbol': symbol
            }
        else:  # Monthly
            function = 'TIME_SERIES_MONTHLY'
            params = {
                'function': function,
                'symbol': symbol
            }

        data = self._make_request(params)
        if not data:
            return []

        # Find the time series key
        time_series_key = None
        for key in data.keys():
            if 'Time Series' in key:
                time_series_key = key
                break

        if not time_series_key or time_series_key not in data:
            logger.warning(f"No time series data found for {symbol}")
            return []

        time_series = data[time_series_key]
        ohlcv_list = []

        for timestamp_str, values in time_series.items():
            timestamp = datetime.strptime(
                timestamp_str,
                '%Y-%m-%d %H:%M:%S' if ' ' in timestamp_str else '%Y-%m-%d'
            )

            # Filter by date range
            if start_date and timestamp < start_date:
                continue
            if end_date and timestamp > end_date:
                continue

            ohlcv = OHLCV(
                symbol=symbol,
                timestamp=timestamp,
                open=float(values['1. open']),
                high=float(values['2. high']),
                low=float(values['3. low']),
                close=float(values['4. close']),
                volume=int(values['5. volume']),
                interval=interval
            )
            ohlcv_list.append(ohlcv)

        # Sort by timestamp and apply limit
        ohlcv_list.sort(key=lambda x: x.timestamp)
        if limit and len(ohlcv_list) > limit:
            ohlcv_list = ohlcv_list[-limit:]

        return ohlcv_list

    def get_ticker_info(self, symbol: str) -> Optional[Ticker]:
        """
        Get ticker information from Alpha Vantage

        Args:
            symbol: Ticker symbol

        Returns:
            Ticker object or None if not found
        """
        params = {
            'function': 'OVERVIEW',
            'symbol': symbol
        }

        data = self._make_request(params)
        if not data or 'Symbol' not in data:
            return None

        return Ticker(
            symbol=symbol,
            name=data.get('Name', symbol),
            market_type=MarketType.STOCK,
            exchange=data.get('Exchange', 'UNKNOWN'),
            currency=data.get('Currency', 'USD'),
            metadata={
                'sector': data.get('Sector'),
                'industry': data.get('Industry'),
                'market_cap': data.get('MarketCapitalization'),
                'description': data.get('Description'),
            }
        )

    def search_symbols(self, query: str) -> List[Ticker]:
        """
        Search for symbols matching a query

        Args:
            query: Search query

        Returns:
            List of matching tickers
        """
        params = {
            'function': 'SYMBOL_SEARCH',
            'keywords': query
        }

        data = self._make_request(params)
        if not data or 'bestMatches' not in data:
            return []

        tickers = []
        for match in data['bestMatches']:
            ticker = Ticker(
                symbol=match.get('1. symbol', ''),
                name=match.get('2. name', ''),
                market_type=MarketType.STOCK,
                exchange=match.get('4. region', 'UNKNOWN'),
                currency=match.get('8. currency', 'USD'),
                metadata={
                    'match_score': match.get('9. matchScore'),
                }
            )
            tickers.append(ticker)

        return tickers

    def validate_connection(self) -> bool:
        """
        Validate connection by making a simple API call

        Returns:
            True if connection is valid
        """
        if not self.api_key:
            return False

        try:
            quote = self.get_quote("AAPL")
            return quote is not None
        except Exception as e:
            logger.error(f"Connection validation failed: {str(e)}")
            return False
