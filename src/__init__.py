"""
Stock Market Engine - A comprehensive system for analyzing live market data

Features:
- Real-time and historical market data
- Technical analysis indicators
- Statistical analysis
- Market sentiment analysis (news, stocks, markets)
- Data storage and caching
"""

__version__ = "0.2.0"
__author__ = "Market Data Team"

# Core data models
from src.data.models import (
    MarketData,
    Quote,
    OHLCV,
    Ticker,
    TimeInterval,
    MarketType,
)
from src.data.processor import DataProcessor

# Connectors
from src.connectors.base import BaseConnector

# Analysis
from src.analysis.technical import TechnicalAnalyzer
from src.analysis.statistics import StatisticalAnalyzer

# Sentiment Analysis
from src.sentiment import (
    # Core classes
    SentimentAnalyzer,
    IndianMarketSentiment,
    GlobalMarketSentiment,
    NewsAggregator,
    # Models
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)

# Storage
from src.storage.database import DatabaseManager
from src.storage.cache import CacheManager

__all__ = [
    # Data models
    "MarketData",
    "Quote",
    "OHLCV",
    "Ticker",
    "TimeInterval",
    "MarketType",
    "DataProcessor",
    # Connectors
    "BaseConnector",
    # Analysis
    "TechnicalAnalyzer",
    "StatisticalAnalyzer",
    # Sentiment
    "SentimentAnalyzer",
    "IndianMarketSentiment",
    "GlobalMarketSentiment",
    "NewsAggregator",
    "NewsItem",
    "SentimentScore",
    "StockSentiment",
    "MarketSentiment",
    "SentimentSignal",
    "NewsCategory",
    "MarketRegion",
    # Storage
    "DatabaseManager",
    "CacheManager",
]
