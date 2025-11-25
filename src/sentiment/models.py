"""
Data models for sentiment analysis
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import List, Optional, Dict, Any


class SentimentSignal(Enum):
    """Sentiment signal levels"""
    VERY_BULLISH = "very_bullish"
    BULLISH = "bullish"
    SLIGHTLY_BULLISH = "slightly_bullish"
    NEUTRAL = "neutral"
    SLIGHTLY_BEARISH = "slightly_bearish"
    BEARISH = "bearish"
    VERY_BEARISH = "very_bearish"


class NewsCategory(Enum):
    """Categories of news"""
    EARNINGS = "earnings"
    MERGER_ACQUISITION = "merger_acquisition"
    PRODUCT_LAUNCH = "product_launch"
    MANAGEMENT_CHANGE = "management_change"
    REGULATORY = "regulatory"
    LEGAL = "legal"
    MARKET_UPDATE = "market_update"
    ECONOMIC = "economic"
    SECTOR_NEWS = "sector_news"
    ANALYST_RATING = "analyst_rating"
    DIVIDEND = "dividend"
    STOCK_SPLIT = "stock_split"
    IPO = "ipo"
    BANKRUPTCY = "bankruptcy"
    GENERAL = "general"
    INTERNATIONAL = "international"
    POLITICAL = "political"
    COMMODITY = "commodity"
    CURRENCY = "currency"
    CRYPTO = "crypto"


class MarketRegion(Enum):
    """Market regions"""
    INDIA = "india"
    USA = "usa"
    EUROPE = "europe"
    ASIA_PACIFIC = "asia_pacific"
    CHINA = "china"
    JAPAN = "japan"
    UK = "uk"
    GLOBAL = "global"
    EMERGING_MARKETS = "emerging_markets"


@dataclass
class NewsItem:
    """Represents a news article or announcement"""
    title: str
    source: str
    published_at: datetime
    url: Optional[str] = None
    content: Optional[str] = None
    summary: Optional[str] = None
    author: Optional[str] = None
    category: NewsCategory = NewsCategory.GENERAL
    symbols: List[str] = field(default_factory=list)
    region: MarketRegion = MarketRegion.GLOBAL
    language: str = "en"
    image_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.category, str):
            self.category = NewsCategory(self.category)
        if isinstance(self.region, str):
            self.region = MarketRegion(self.region)

    def get_text_for_analysis(self) -> str:
        """Get combined text for sentiment analysis"""
        parts = [self.title]
        if self.summary:
            parts.append(self.summary)
        if self.content:
            parts.append(self.content)
        return " ".join(parts)


@dataclass
class SentimentScore:
    """Sentiment score for a piece of text or news"""
    score: float  # -1.0 to 1.0 (bearish to bullish)
    confidence: float  # 0.0 to 1.0
    signal: SentimentSignal
    positive_score: float = 0.0
    negative_score: float = 0.0
    neutral_score: float = 0.0
    compound_score: float = 0.0
    analyzed_at: datetime = field(default_factory=datetime.now)
    method: str = "default"
    keywords_found: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_score(cls, score: float, confidence: float = 0.8, method: str = "default") -> "SentimentScore":
        """Create SentimentScore from a simple score value"""
        signal = cls._score_to_signal(score)
        return cls(
            score=score,
            confidence=confidence,
            signal=signal,
            compound_score=score,
            method=method
        )

    @staticmethod
    def _score_to_signal(score: float) -> SentimentSignal:
        """Convert numeric score to sentiment signal"""
        if score >= 0.6:
            return SentimentSignal.VERY_BULLISH
        elif score >= 0.3:
            return SentimentSignal.BULLISH
        elif score >= 0.1:
            return SentimentSignal.SLIGHTLY_BULLISH
        elif score > -0.1:
            return SentimentSignal.NEUTRAL
        elif score > -0.3:
            return SentimentSignal.SLIGHTLY_BEARISH
        elif score > -0.6:
            return SentimentSignal.BEARISH
        else:
            return SentimentSignal.VERY_BEARISH

    def is_bullish(self) -> bool:
        """Check if sentiment is bullish"""
        return self.score > 0.1

    def is_bearish(self) -> bool:
        """Check if sentiment is bearish"""
        return self.score < -0.1

    def is_neutral(self) -> bool:
        """Check if sentiment is neutral"""
        return -0.1 <= self.score <= 0.1

    def get_recommendation(self) -> str:
        """Get trading recommendation based on sentiment"""
        if self.signal == SentimentSignal.VERY_BULLISH:
            return "STRONG BUY"
        elif self.signal == SentimentSignal.BULLISH:
            return "BUY"
        elif self.signal == SentimentSignal.SLIGHTLY_BULLISH:
            return "WEAK BUY"
        elif self.signal == SentimentSignal.NEUTRAL:
            return "HOLD"
        elif self.signal == SentimentSignal.SLIGHTLY_BEARISH:
            return "WEAK SELL"
        elif self.signal == SentimentSignal.BEARISH:
            return "SELL"
        else:
            return "STRONG SELL"


@dataclass
class StockSentiment:
    """Comprehensive sentiment analysis for a specific stock"""
    symbol: str
    name: Optional[str] = None
    overall_score: float = 0.0
    overall_signal: SentimentSignal = SentimentSignal.NEUTRAL
    news_sentiment: Optional[SentimentScore] = None
    social_sentiment: Optional[SentimentScore] = None
    analyst_sentiment: Optional[SentimentScore] = None
    technical_sentiment: Optional[SentimentScore] = None
    news_items: List[NewsItem] = field(default_factory=list)
    positive_news_count: int = 0
    negative_news_count: int = 0
    neutral_news_count: int = 0
    major_events: List[str] = field(default_factory=list)
    key_factors: List[str] = field(default_factory=list)
    risk_level: str = "medium"
    recommendation: str = "HOLD"
    analyzed_at: datetime = field(default_factory=datetime.now)
    trend: str = "stable"  # improving, stable, deteriorating
    momentum: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def update_overall(self):
        """Update overall sentiment based on component sentiments"""
        scores = []
        weights = []

        if self.news_sentiment:
            scores.append(self.news_sentiment.score)
            weights.append(0.4)

        if self.analyst_sentiment:
            scores.append(self.analyst_sentiment.score)
            weights.append(0.3)

        if self.technical_sentiment:
            scores.append(self.technical_sentiment.score)
            weights.append(0.2)

        if self.social_sentiment:
            scores.append(self.social_sentiment.score)
            weights.append(0.1)

        if scores:
            total_weight = sum(weights)
            self.overall_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
            self.overall_signal = SentimentScore._score_to_signal(self.overall_score)
            self.recommendation = SentimentScore.from_score(self.overall_score).get_recommendation()

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of stock sentiment"""
        return {
            "symbol": self.symbol,
            "name": self.name,
            "overall_score": round(self.overall_score, 3),
            "signal": self.overall_signal.value,
            "recommendation": self.recommendation,
            "positive_news": self.positive_news_count,
            "negative_news": self.negative_news_count,
            "neutral_news": self.neutral_news_count,
            "total_news": len(self.news_items),
            "major_events": self.major_events[:5],
            "key_factors": self.key_factors[:5],
            "risk_level": self.risk_level,
            "trend": self.trend,
            "analyzed_at": self.analyzed_at.isoformat(),
        }


@dataclass
class MarketSentiment:
    """Market-wide sentiment analysis"""
    region: MarketRegion
    name: str
    overall_score: float = 0.0
    overall_signal: SentimentSignal = SentimentSignal.NEUTRAL
    fear_greed_index: float = 50.0  # 0-100 scale
    volatility_index: float = 0.0
    market_breadth: float = 0.0  # % of advancing stocks
    sector_sentiments: Dict[str, float] = field(default_factory=dict)
    top_gainers: List[Dict[str, Any]] = field(default_factory=list)
    top_losers: List[Dict[str, Any]] = field(default_factory=list)
    trending_stocks: List[str] = field(default_factory=list)
    key_news: List[NewsItem] = field(default_factory=list)
    economic_indicators: Dict[str, Any] = field(default_factory=dict)
    global_factors: List[str] = field(default_factory=list)
    outlook: str = "neutral"  # bullish, neutral, bearish
    prediction: str = ""
    confidence: float = 0.5
    analyzed_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_fear_greed_label(self) -> str:
        """Get label for fear/greed index"""
        if self.fear_greed_index >= 80:
            return "Extreme Greed"
        elif self.fear_greed_index >= 60:
            return "Greed"
        elif self.fear_greed_index >= 40:
            return "Neutral"
        elif self.fear_greed_index >= 20:
            return "Fear"
        else:
            return "Extreme Fear"

    def get_summary(self) -> Dict[str, Any]:
        """Get summary of market sentiment"""
        return {
            "region": self.region.value,
            "name": self.name,
            "overall_score": round(self.overall_score, 3),
            "signal": self.overall_signal.value,
            "fear_greed_index": round(self.fear_greed_index, 1),
            "fear_greed_label": self.get_fear_greed_label(),
            "volatility_index": round(self.volatility_index, 2),
            "market_breadth": f"{self.market_breadth:.1f}%",
            "outlook": self.outlook,
            "prediction": self.prediction,
            "confidence": f"{self.confidence * 100:.0f}%",
            "top_sectors": dict(list(self.sector_sentiments.items())[:5]),
            "key_news_count": len(self.key_news),
            "analyzed_at": self.analyzed_at.isoformat(),
        }


@dataclass
class GlobalSentimentOverview:
    """Global market sentiment overview"""
    overall_score: float = 0.0
    overall_signal: SentimentSignal = SentimentSignal.NEUTRAL
    regional_sentiments: Dict[MarketRegion, MarketSentiment] = field(default_factory=dict)
    global_fear_greed: float = 50.0
    major_indices: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    currency_trends: Dict[str, float] = field(default_factory=dict)
    commodity_trends: Dict[str, float] = field(default_factory=dict)
    geopolitical_risks: List[str] = field(default_factory=list)
    economic_calendar: List[Dict[str, Any]] = field(default_factory=list)
    market_correlations: Dict[str, float] = field(default_factory=dict)
    prediction: str = ""
    analyzed_at: datetime = field(default_factory=datetime.now)

    def get_summary(self) -> Dict[str, Any]:
        """Get global sentiment summary"""
        return {
            "overall_score": round(self.overall_score, 3),
            "signal": self.overall_signal.value,
            "global_fear_greed": round(self.global_fear_greed, 1),
            "regions_analyzed": list(self.regional_sentiments.keys()),
            "major_indices": self.major_indices,
            "geopolitical_risks": self.geopolitical_risks[:5],
            "prediction": self.prediction,
            "analyzed_at": self.analyzed_at.isoformat(),
        }
