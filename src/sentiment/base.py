"""
Base classes for sentiment analysis
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta

from src.sentiment.models import (
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    NewsCategory,
    MarketRegion,
)


class BaseNewsSource(ABC):
    """Abstract base class for news data sources"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize news source

        Args:
            api_key: API key for the news provider
            config: Additional configuration options
        """
        self.api_key = api_key
        self.config = config or {}
        self.rate_limit = self.config.get('rate_limit', 10)
        self.timeout = self.config.get('timeout', 30)
        self._last_request_time = None

    @abstractmethod
    def fetch_news(
        self,
        query: Optional[str] = None,
        symbols: Optional[List[str]] = None,
        category: Optional[NewsCategory] = None,
        region: Optional[MarketRegion] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: int = 50
    ) -> List[NewsItem]:
        """
        Fetch news articles

        Args:
            query: Search query
            symbols: List of stock symbols to filter
            category: News category filter
            region: Market region filter
            start_date: Start date for news
            end_date: End date for news
            limit: Maximum number of articles to return

        Returns:
            List of NewsItem objects
        """
        pass

    @abstractmethod
    def fetch_stock_news(
        self,
        symbol: str,
        days: int = 7,
        limit: int = 20
    ) -> List[NewsItem]:
        """
        Fetch news for a specific stock

        Args:
            symbol: Stock symbol
            days: Number of days to look back
            limit: Maximum articles to return

        Returns:
            List of NewsItem objects
        """
        pass

    @abstractmethod
    def fetch_market_news(
        self,
        region: MarketRegion = MarketRegion.GLOBAL,
        categories: Optional[List[NewsCategory]] = None,
        limit: int = 50
    ) -> List[NewsItem]:
        """
        Fetch general market news

        Args:
            region: Market region
            categories: List of news categories
            limit: Maximum articles to return

        Returns:
            List of NewsItem objects
        """
        pass

    def validate_connection(self) -> bool:
        """Validate connection to news source"""
        try:
            # Try to fetch a small number of news to test connection
            news = self.fetch_market_news(limit=1)
            return len(news) >= 0
        except Exception:
            return False

    def _rate_limit_wait(self):
        """Implement rate limiting"""
        if self._last_request_time:
            elapsed = (datetime.now() - self._last_request_time).total_seconds()
            if elapsed < (1 / self.rate_limit):
                import time
                time.sleep((1 / self.rate_limit) - elapsed)
        self._last_request_time = datetime.now()


class BaseSentimentAnalyzer(ABC):
    """Abstract base class for sentiment analyzers"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize sentiment analyzer

        Args:
            config: Configuration options
        """
        self.config = config or {}

    @abstractmethod
    def analyze_text(self, text: str) -> SentimentScore:
        """
        Analyze sentiment of text

        Args:
            text: Text to analyze

        Returns:
            SentimentScore object
        """
        pass

    @abstractmethod
    def analyze_news(self, news_item: NewsItem) -> SentimentScore:
        """
        Analyze sentiment of a news article

        Args:
            news_item: NewsItem to analyze

        Returns:
            SentimentScore object
        """
        pass

    def analyze_news_batch(self, news_items: List[NewsItem]) -> List[SentimentScore]:
        """
        Analyze sentiment of multiple news articles

        Args:
            news_items: List of NewsItem objects

        Returns:
            List of SentimentScore objects
        """
        return [self.analyze_news(item) for item in news_items]

    @abstractmethod
    def analyze_stock(
        self,
        symbol: str,
        news_items: Optional[List[NewsItem]] = None,
        include_technical: bool = False
    ) -> StockSentiment:
        """
        Comprehensive sentiment analysis for a stock

        Args:
            symbol: Stock symbol
            news_items: Optional list of news items (will fetch if not provided)
            include_technical: Whether to include technical analysis sentiment

        Returns:
            StockSentiment object
        """
        pass

    @abstractmethod
    def analyze_market(
        self,
        region: MarketRegion = MarketRegion.GLOBAL
    ) -> MarketSentiment:
        """
        Analyze overall market sentiment

        Args:
            region: Market region to analyze

        Returns:
            MarketSentiment object
        """
        pass

    def get_sentiment_trend(
        self,
        scores: List[SentimentScore],
        window: int = 5
    ) -> str:
        """
        Determine sentiment trend from historical scores

        Args:
            scores: List of historical sentiment scores
            window: Window size for trend calculation

        Returns:
            Trend string: 'improving', 'stable', 'deteriorating'
        """
        if len(scores) < 2:
            return "stable"

        recent_scores = [s.score for s in scores[-window:]]
        older_scores = [s.score for s in scores[:-window]] if len(scores) > window else recent_scores[:1]

        recent_avg = sum(recent_scores) / len(recent_scores)
        older_avg = sum(older_scores) / len(older_scores) if older_scores else recent_avg

        diff = recent_avg - older_avg

        if diff > 0.1:
            return "improving"
        elif diff < -0.1:
            return "deteriorating"
        else:
            return "stable"

    def aggregate_scores(
        self,
        scores: List[SentimentScore],
        weights: Optional[List[float]] = None
    ) -> SentimentScore:
        """
        Aggregate multiple sentiment scores

        Args:
            scores: List of sentiment scores
            weights: Optional weights for each score

        Returns:
            Aggregated SentimentScore
        """
        if not scores:
            return SentimentScore.from_score(0.0, confidence=0.0)

        if weights is None:
            weights = [1.0] * len(scores)

        total_weight = sum(weights)
        weighted_score = sum(s.score * w for s, w in zip(scores, weights)) / total_weight
        avg_confidence = sum(s.confidence * w for s, w in zip(scores, weights)) / total_weight

        # Aggregate keywords
        all_keywords = []
        for s in scores:
            all_keywords.extend(s.keywords_found)

        result = SentimentScore.from_score(weighted_score, avg_confidence, method="aggregated")
        result.keywords_found = list(set(all_keywords))

        return result
