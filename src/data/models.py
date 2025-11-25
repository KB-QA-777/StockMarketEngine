"""
Data models for market data representation
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any


class TimeInterval(Enum):
    """Time intervals for market data"""
    ONE_MINUTE = "1m"
    FIVE_MINUTES = "5m"
    FIFTEEN_MINUTES = "15m"
    THIRTY_MINUTES = "30m"
    ONE_HOUR = "1h"
    FOUR_HOURS = "4h"
    ONE_DAY = "1d"
    ONE_WEEK = "1w"
    ONE_MONTH = "1M"


class MarketType(Enum):
    """Types of markets"""
    STOCK = "stock"
    CRYPTO = "crypto"
    FOREX = "forex"
    COMMODITY = "commodity"
    INDEX = "index"
    ETF = "etf"
    MUTUAL_FUND = "mutual_fund"


@dataclass
class Quote:
    """Real-time price quote"""
    symbol: str
    price: float
    timestamp: datetime
    bid: Optional[float] = None
    ask: Optional[float] = None
    bid_size: Optional[int] = None
    ask_size: Optional[int] = None
    volume: Optional[int] = None
    exchange: Optional[str] = None
    change: Optional[float] = None
    change_percent: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None
    day_open: Optional[float] = None
    prev_close: Optional[float] = None

    def spread(self) -> Optional[float]:
        """Calculate bid-ask spread"""
        if self.bid is not None and self.ask is not None:
            return self.ask - self.bid
        return None

    def mid_price(self) -> Optional[float]:
        """Calculate mid price between bid and ask"""
        if self.bid is not None and self.ask is not None:
            return (self.bid + self.ask) / 2
        return self.price


@dataclass
class OHLCV:
    """OHLCV (Open, High, Low, Close, Volume) candlestick data"""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    interval: TimeInterval = TimeInterval.ONE_DAY
    adjusted_close: Optional[float] = None
    vwap: Optional[float] = None
    trade_count: Optional[int] = None

    def price_change(self) -> float:
        """Calculate absolute price change"""
        return self.close - self.open

    def price_change_percent(self) -> float:
        """Calculate percentage price change"""
        if self.open != 0:
            return ((self.close - self.open) / self.open) * 100
        return 0.0

    def is_bullish(self) -> bool:
        """Check if candle is bullish (close > open)"""
        return self.close > self.open

    def is_bearish(self) -> bool:
        """Check if candle is bearish (close < open)"""
        return self.close < self.open

    def body_size(self) -> float:
        """Calculate candle body size"""
        return abs(self.close - self.open)

    def upper_shadow(self) -> float:
        """Calculate upper shadow/wick size"""
        return self.high - max(self.open, self.close)

    def lower_shadow(self) -> float:
        """Calculate lower shadow/wick size"""
        return min(self.open, self.close) - self.low

    def range(self) -> float:
        """Calculate total price range"""
        return self.high - self.low


@dataclass
class Ticker:
    """Ticker/Symbol information"""
    symbol: str
    name: str
    market_type: MarketType
    exchange: str
    currency: str = "USD"
    sector: Optional[str] = None
    industry: Optional[str] = None
    country: Optional[str] = None
    description: Optional[str] = None
    website: Optional[str] = None
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    fifty_two_week_high: Optional[float] = None
    fifty_two_week_low: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MarketData:
    """Container for comprehensive market data"""
    ticker: Ticker
    source: str
    timestamp: datetime
    quotes: List[Quote] = field(default_factory=list)
    ohlcv: List[OHLCV] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def latest_quote(self) -> Optional[Quote]:
        """Get the most recent quote"""
        if self.quotes:
            return max(self.quotes, key=lambda q: q.timestamp)
        return None

    def latest_ohlcv(self) -> Optional[OHLCV]:
        """Get the most recent OHLCV data"""
        if self.ohlcv:
            return max(self.ohlcv, key=lambda o: o.timestamp)
        return None
