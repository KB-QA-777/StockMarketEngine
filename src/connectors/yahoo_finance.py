"""
Yahoo Finance connector implementation
"""

import yfinance as yf
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import logging

from src.data.models import MarketData, Quote, OHLCV, Ticker, TimeInterval, MarketType
from src.connectors.base import BaseConnector

logger = logging.getLogger(__name__)


class YahooFinanceConnector(BaseConnector):
    """Connector for Yahoo Finance data (free, no API key required)"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize Yahoo Finance connector

        Args:
            config: Configuration options
        """
        super().__init__(api_key=None, config=config)
        self._interval_mapping = {
            TimeInterval.ONE_MINUTE: "1m",
            TimeInterval.FIVE_MINUTES: "5m",
            TimeInterval.FIFTEEN_MINUTES: "15m",
            TimeInterval.THIRTY_MINUTES: "30m",
            TimeInterval.ONE_HOUR: "1h",
            TimeInterval.ONE_DAY: "1d",
            TimeInterval.ONE_WEEK: "1wk",
            TimeInterval.ONE_MONTH: "1mo",
        }

    def get_quote(self, symbol: str) -> Optional[Quote]:
        """
        Get real-time quote from Yahoo Finance

        Args:
            symbol: Ticker symbol

        Returns:
            Quote object or None if not found
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            if not info or 'regularMarketPrice' not in info:
                logger.warning(f"No quote data found for {symbol}")
                return None

            return Quote(
                symbol=symbol,
                timestamp=datetime.now(),
                price=info.get('regularMarketPrice', 0.0),
                bid=info.get('bid'),
                ask=info.get('ask'),
                bid_size=info.get('bidSize'),
                ask_size=info.get('askSize'),
                volume=info.get('volume'),
                exchange=info.get('exchange')
            )

        except Exception as e:
            logger.error(f"Error fetching quote for {symbol}: {str(e)}")
            return None

    def get_ohlcv(
        self,
        symbol: str,
        interval: TimeInterval = TimeInterval.ONE_DAY,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 100
    ) -> List[OHLCV]:
        """
        Get historical OHLCV data from Yahoo Finance

        Args:
            symbol: Ticker symbol
            interval: Time interval for data
            start_date: Start date for historical data
            end_date: End date for historical data
            limit: Maximum number of records to return

        Returns:
            List of OHLCV objects
        """
        try:
            ticker = yf.Ticker(symbol)

            # Set default dates if not provided
            if not end_date:
                end_date = datetime.now()
            if not start_date:
                start_date = end_date - timedelta(days=365)

            # Get the yfinance interval
            yf_interval = self._interval_mapping.get(interval, "1d")

            # Fetch data
            df = ticker.history(
                start=start_date,
                end=end_date,
                interval=yf_interval
            )

            if df.empty:
                logger.warning(f"No OHLCV data found for {symbol}")
                return []

            # Convert to OHLCV objects
            ohlcv_list = []
            for timestamp, row in df.iterrows():
                ohlcv = OHLCV(
                    symbol=symbol,
                    timestamp=timestamp.to_pydatetime(),
                    open=float(row['Open']),
                    high=float(row['High']),
                    low=float(row['Low']),
                    close=float(row['Close']),
                    volume=int(row['Volume']),
                    interval=interval
                )
                ohlcv_list.append(ohlcv)

            # Apply limit
            if limit and len(ohlcv_list) > limit:
                ohlcv_list = ohlcv_list[-limit:]

            return ohlcv_list

        except Exception as e:
            logger.error(f"Error fetching OHLCV data for {symbol}: {str(e)}")
            return []

    def get_ticker_info(self, symbol: str) -> Optional[Ticker]:
        """
        Get ticker information from Yahoo Finance

        Args:
            symbol: Ticker symbol

        Returns:
            Ticker object or None if not found
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info

            if not info or 'symbol' not in info:
                logger.warning(f"No ticker info found for {symbol}")
                return None

            # Determine market type
            quote_type = info.get('quoteType', '').upper()
            market_type_mapping = {
                'EQUITY': MarketType.STOCK,
                'ETF': MarketType.STOCK,
                'CRYPTOCURRENCY': MarketType.CRYPTO,
                'CURRENCY': MarketType.FOREX,
                'FUTURE': MarketType.COMMODITY,
                'INDEX': MarketType.INDEX,
            }
            market_type = market_type_mapping.get(quote_type, MarketType.STOCK)

            return Ticker(
                symbol=symbol,
                name=info.get('longName', info.get('shortName', symbol)),
                market_type=market_type,
                exchange=info.get('exchange', 'UNKNOWN'),
                currency=info.get('currency', 'USD'),
                metadata={
                    'sector': info.get('sector'),
                    'industry': info.get('industry'),
                    'market_cap': info.get('marketCap'),
                    'quote_type': info.get('quoteType'),
                }
            )

        except Exception as e:
            logger.error(f"Error fetching ticker info for {symbol}: {str(e)}")
            return None

    def search_symbols(self, query: str) -> List[Ticker]:
        """
        Search for symbols (Yahoo Finance doesn't have built-in search,
        so this returns empty list - use external search APIs)

        Args:
            query: Search query

        Returns:
            Empty list (not supported by yfinance)
        """
        logger.warning("Symbol search not natively supported by Yahoo Finance")
        return []

    def validate_connection(self) -> bool:
        """
        Validate connection by fetching a known ticker

        Returns:
            True if connection is valid
        """
        try:
            quote = self.get_quote("AAPL")
            return quote is not None
        except Exception as e:
            logger.error(f"Connection validation failed: {str(e)}")
            return False

    def get_multiple_quotes(self, symbols: List[str]) -> Dict[str, Quote]:
        """
        Get quotes for multiple symbols efficiently

        Args:
            symbols: List of ticker symbols

        Returns:
            Dictionary mapping symbols to quotes
        """
        quotes = {}

        try:
            # Use yfinance's bulk download for efficiency
            tickers = yf.Tickers(' '.join(symbols))

            for symbol in symbols:
                try:
                    ticker = tickers.tickers[symbol]
                    info = ticker.info

                    if info and 'regularMarketPrice' in info:
                        quotes[symbol] = Quote(
                            symbol=symbol,
                            timestamp=datetime.now(),
                            price=info.get('regularMarketPrice', 0.0),
                            bid=info.get('bid'),
                            ask=info.get('ask'),
                            volume=info.get('volume'),
                            exchange=info.get('exchange')
                        )
                except Exception as e:
                    logger.warning(f"Error fetching quote for {symbol}: {str(e)}")
                    continue

        except Exception as e:
            logger.error(f"Error fetching multiple quotes: {str(e)}")

        return quotes
