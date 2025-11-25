"""
Sentiment Analysis Module for Market Data

This module provides comprehensive sentiment analysis capabilities:
- News scanning from multiple sources (international, business, announcements)
- Stock-specific sentiment indicators (bullish/bearish signals)
- Indian market overall sentiment (NSE, BSE)
- Global market sentiment and predictions
"""

from src.sentiment.models import (
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)
from src.sentiment.base import BaseSentimentAnalyzer, BaseNewsSource
from src.sentiment.news_sources import (
    NewsAggregator,
    NewsAPIConnector,
    RSSFeedConnector,
    GoogleNewsConnector,
)
from src.sentiment.analyzer import (
    SentimentAnalyzer,
    TextSentimentEngine,
    FinancialSentimentEngine,
)
from src.sentiment.market_sentiment import (
    MarketSentimentAnalyzer,
    IndianMarketSentiment,
    GlobalMarketSentiment,
)

__all__ = [
    # Models
    "NewsItem",
    "SentimentScore",
    "StockSentiment",
    "MarketSentiment",
    "SentimentSignal",
    "NewsCategory",
    "MarketRegion",
    # Base classes
    "BaseSentimentAnalyzer",
    "BaseNewsSource",
    # News sources
    "NewsAggregator",
    "NewsAPIConnector",
    "RSSFeedConnector",
    "GoogleNewsConnector",
    # Analyzers
    "SentimentAnalyzer",
    "TextSentimentEngine",
    "FinancialSentimentEngine",
    # Market sentiment
    "MarketSentimentAnalyzer",
    "IndianMarketSentiment",
    "GlobalMarketSentiment",
]
