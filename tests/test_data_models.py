"""
Tests for data models
"""

import pytest
from datetime import datetime
from src.data.models import (
    Quote, OHLCV, Ticker, MarketData, MarketType, TimeInterval
)


class TestQuote:
    """Test Quote model"""

    def test_quote_creation(self):
        """Test creating a quote"""
        quote = Quote(
            symbol="AAPL",
            timestamp=datetime.now(),
            price=150.0,
            bid=149.5,
            ask=150.5,
            volume=1000000
        )

        assert quote.symbol == "AAPL"
        assert quote.price == 150.0
        assert quote.bid == 149.5
        assert quote.ask == 150.5

    def test_quote_spread(self):
        """Test spread calculation"""
        quote = Quote(
            symbol="AAPL",
            timestamp=datetime.now(),
            price=150.0,
            bid=149.5,
            ask=150.5
        )

        spread = quote.spread()
        assert spread == 1.0

    def test_quote_mid_price(self):
        """Test mid price calculation"""
        quote = Quote(
            symbol="AAPL",
            timestamp=datetime.now(),
            price=150.0,
            bid=149.5,
            ask=150.5
        )

        mid_price = quote.mid_price()
        assert mid_price == 150.0


class TestOHLCV:
    """Test OHLCV model"""

    def test_ohlcv_creation(self):
        """Test creating OHLCV data"""
        ohlcv = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        assert ohlcv.symbol == "AAPL"
        assert ohlcv.open == 150.0
        assert ohlcv.high == 155.0
        assert ohlcv.low == 149.0
        assert ohlcv.close == 154.0

    def test_price_change(self):
        """Test price change calculation"""
        ohlcv = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        change = ohlcv.price_change()
        assert change == 4.0

    def test_price_change_percent(self):
        """Test price change percentage"""
        ohlcv = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        change_pct = ohlcv.price_change_percent()
        assert abs(change_pct - 2.6667) < 0.001

    def test_is_bullish(self):
        """Test bullish candle detection"""
        bullish = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=155.0,
            low=149.0,
            close=154.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        assert bullish.is_bullish() is True

        bearish = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=154.0,
            high=155.0,
            low=149.0,
            close=150.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        assert bearish.is_bullish() is False

    def test_typical_price(self):
        """Test typical price calculation"""
        ohlcv = OHLCV(
            symbol="AAPL",
            timestamp=datetime.now(),
            open=150.0,
            high=156.0,
            low=148.0,
            close=154.0,
            volume=10000000,
            interval=TimeInterval.ONE_DAY
        )

        typical = ohlcv.typical_price()
        assert abs(typical - 152.6667) < 0.001


class TestTicker:
    """Test Ticker model"""

    def test_ticker_creation(self):
        """Test creating a ticker"""
        ticker = Ticker(
            symbol="AAPL",
            name="Apple Inc.",
            market_type=MarketType.STOCK,
            exchange="NASDAQ",
            currency="USD"
        )

        assert ticker.symbol == "AAPL"
        assert ticker.name == "Apple Inc."
        assert ticker.market_type == MarketType.STOCK
        assert ticker.exchange == "NASDAQ"
        assert ticker.currency == "USD"


class TestMarketData:
    """Test MarketData model"""

    def test_market_data_creation(self):
        """Test creating market data"""
        ticker = Ticker(
            symbol="AAPL",
            name="Apple Inc.",
            market_type=MarketType.STOCK,
            exchange="NASDAQ"
        )

        market_data = MarketData(ticker=ticker, source="YahooFinance")

        assert market_data.ticker.symbol == "AAPL"
        assert market_data.source == "YahooFinance"
        assert len(market_data.quotes) == 0
        assert len(market_data.ohlcv) == 0

    def test_get_latest_quote(self):
        """Test getting latest quote"""
        ticker = Ticker(
            symbol="AAPL",
            name="Apple Inc.",
            market_type=MarketType.STOCK,
            exchange="NASDAQ"
        )

        market_data = MarketData(ticker=ticker)

        quote1 = Quote(
            symbol="AAPL",
            timestamp=datetime(2023, 1, 1, 10, 0),
            price=150.0
        )

        quote2 = Quote(
            symbol="AAPL",
            timestamp=datetime(2023, 1, 1, 11, 0),
            price=151.0
        )

        market_data.quotes.append(quote1)
        market_data.quotes.append(quote2)

        latest = market_data.get_latest_quote()
        assert latest.price == 151.0
