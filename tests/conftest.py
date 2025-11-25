"""
Shared pytest fixtures for sentiment analysis testing
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, MagicMock, patch
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sentiment.models import (
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    GlobalSentimentOverview,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)


# ============================================================================
# Sample News Items Fixtures
# ============================================================================

@pytest.fixture
def sample_bullish_news():
    """Create a bullish news item"""
    return NewsItem(
        title="Reliance Industries surges 5% as Q3 profits beat expectations",
        source="Economic Times",
        published_at=datetime.now() - timedelta(hours=2),
        url="https://example.com/reliance-surge",
        content="Reliance Industries shares rallied strongly today after the company reported stellar quarterly results that exceeded analyst expectations. Revenue growth and profit margins improved significantly.",
        summary="RIL beats Q3 estimates, stock surges",
        author="Market Reporter",
        category=NewsCategory.EARNINGS,
        symbols=["RELIANCE"],
        region=MarketRegion.INDIA,
    )


@pytest.fixture
def sample_bearish_news():
    """Create a bearish news item"""
    return NewsItem(
        title="Market crashes as FII selling intensifies, Sensex plunges 1000 points",
        source="Moneycontrol",
        published_at=datetime.now() - timedelta(hours=1),
        url="https://example.com/market-crash",
        content="Indian stock markets witnessed a bloodbath today as foreign investors dumped shares amid global uncertainty. The selloff intensified fears of recession.",
        summary="Markets crash on FII selling",
        author="Market Analyst",
        category=NewsCategory.MARKET_UPDATE,
        symbols=[],
        region=MarketRegion.INDIA,
    )


@pytest.fixture
def sample_neutral_news():
    """Create a neutral news item"""
    return NewsItem(
        title="RBI maintains status quo on interest rates",
        source="Business Standard",
        published_at=datetime.now() - timedelta(hours=3),
        url="https://example.com/rbi-policy",
        content="The Reserve Bank of India kept the repo rate unchanged in its monetary policy meeting. The central bank maintained its stance on inflation.",
        summary="RBI holds rates steady",
        author="Policy Reporter",
        category=NewsCategory.ECONOMIC,
        symbols=[],
        region=MarketRegion.INDIA,
    )


@pytest.fixture
def sample_news_list(sample_bullish_news, sample_bearish_news, sample_neutral_news):
    """Create a list of mixed news items"""
    return [sample_bullish_news, sample_bearish_news, sample_neutral_news]


@pytest.fixture
def empty_news_item():
    """Create a minimal news item"""
    return NewsItem(
        title="",
        source="Unknown",
        published_at=datetime.now(),
    )


# ============================================================================
# Sample Sentiment Score Fixtures
# ============================================================================

@pytest.fixture
def bullish_sentiment_score():
    """Create a bullish sentiment score"""
    return SentimentScore(
        score=0.65,
        confidence=0.85,
        signal=SentimentSignal.BULLISH,
        positive_score=0.7,
        negative_score=0.1,
        neutral_score=0.2,
        compound_score=0.65,
        method="test",
        keywords_found=["surge", "beat", "rally"],
    )


@pytest.fixture
def bearish_sentiment_score():
    """Create a bearish sentiment score"""
    return SentimentScore(
        score=-0.55,
        confidence=0.80,
        signal=SentimentSignal.BEARISH,
        positive_score=0.1,
        negative_score=0.7,
        neutral_score=0.2,
        compound_score=-0.55,
        method="test",
        keywords_found=["crash", "selloff", "plunge"],
    )


@pytest.fixture
def neutral_sentiment_score():
    """Create a neutral sentiment score"""
    return SentimentScore(
        score=0.05,
        confidence=0.70,
        signal=SentimentSignal.NEUTRAL,
        positive_score=0.3,
        negative_score=0.25,
        neutral_score=0.45,
        compound_score=0.05,
        method="test",
        keywords_found=[],
    )


# ============================================================================
# Sample Stock Sentiment Fixtures
# ============================================================================

@pytest.fixture
def sample_stock_sentiment(bullish_sentiment_score):
    """Create a sample stock sentiment"""
    return StockSentiment(
        symbol="RELIANCE",
        name="Reliance Industries Ltd",
        overall_score=0.45,
        overall_signal=SentimentSignal.BULLISH,
        news_sentiment=bullish_sentiment_score,
        positive_news_count=5,
        negative_news_count=2,
        neutral_news_count=3,
        major_events=["Positive: Q3 earnings beat expectations"],
        key_factors=["earnings", "growth", "revenue"],
        risk_level="medium",
        recommendation="BUY",
        trend="improving",
        momentum=0.15,
    )


# ============================================================================
# Sample Market Sentiment Fixtures
# ============================================================================

@pytest.fixture
def sample_indian_market_sentiment():
    """Create a sample Indian market sentiment"""
    return MarketSentiment(
        region=MarketRegion.INDIA,
        name="Indian Stock Market (NSE/BSE)",
        overall_score=0.35,
        overall_signal=SentimentSignal.BULLISH,
        fear_greed_index=65.0,
        volatility_index=18.5,
        market_breadth=62.5,
        sector_sentiments={
            "Banking & Finance": 0.4,
            "IT & Technology": 0.3,
            "Auto": 0.2,
            "Pharma": -0.1,
        },
        outlook="bullish",
        prediction="Markets expected to trend higher",
        confidence=0.75,
        global_factors=["US Fed policy", "Crude oil prices"],
    )


@pytest.fixture
def sample_global_sentiment_overview(sample_indian_market_sentiment):
    """Create a sample global sentiment overview"""
    return GlobalSentimentOverview(
        overall_score=0.25,
        overall_signal=SentimentSignal.SLIGHTLY_BULLISH,
        regional_sentiments={MarketRegion.INDIA: sample_indian_market_sentiment},
        global_fear_greed=55.0,
        major_indices={
            "S&P 500": {"sentiment_score": 0.3, "signal": "bullish"},
            "NIFTY 50": {"sentiment_score": 0.35, "signal": "bullish"},
        },
        currency_trends={"USD": 0.1, "INR": -0.05},
        commodity_trends={"Crude Oil": -0.2, "Gold": 0.15},
        geopolitical_risks=["US-China tensions", "Middle East concerns"],
        prediction="Global markets showing cautious optimism",
    )


# ============================================================================
# Mock News Source Fixtures
# ============================================================================

@pytest.fixture
def mock_news_source(sample_news_list):
    """Create a mock news source"""
    mock = Mock()
    mock.fetch_news.return_value = sample_news_list
    mock.fetch_stock_news.return_value = sample_news_list[:1]
    mock.fetch_market_news.return_value = sample_news_list
    mock.fetch_indian_market_news.return_value = sample_news_list
    mock.fetch_global_market_news.return_value = sample_news_list
    mock.fetch_all_news.return_value = sample_news_list
    return mock


@pytest.fixture
def mock_empty_news_source():
    """Create a mock news source that returns empty results"""
    mock = Mock()
    mock.fetch_news.return_value = []
    mock.fetch_stock_news.return_value = []
    mock.fetch_market_news.return_value = []
    mock.fetch_indian_market_news.return_value = []
    mock.fetch_global_market_news.return_value = []
    mock.fetch_all_news.return_value = []
    return mock


# ============================================================================
# RSS Feed Mock Fixtures
# ============================================================================

@pytest.fixture
def mock_rss_feed_response():
    """Create a mock RSS feed response"""
    mock_feed = Mock()
    mock_feed.entries = [
        Mock(
            title="Stock market rallies on positive earnings",
            published_parsed=(2024, 1, 15, 10, 30, 0, 0, 0, 0),
            link="https://example.com/article1",
            summary="<p>Markets surge on strong corporate results</p>",
            description="Markets surge on strong corporate results",
            author="Reporter",
        ),
        Mock(
            title="Tech stocks decline amid rate concerns",
            published_parsed=(2024, 1, 15, 9, 0, 0, 0, 0, 0),
            link="https://example.com/article2",
            summary="<p>Technology sector faces selling pressure</p>",
            description="Technology sector faces selling pressure",
            author="Analyst",
        ),
    ]
    return mock_feed


# ============================================================================
# Sample Text Fixtures for Sentiment Testing
# ============================================================================

@pytest.fixture
def bullish_headlines():
    """Sample bullish headlines for testing - uses clear bullish keywords"""
    return [
        "Stock surges on strong earnings beat profit growth",
        "Company reports bullish revenue surge rally gains",
        "Analysts upgrade buy on strong positive outlook",
        "Markets rally surge as investors bullish on growth",
        "Breakthrough rally drives stock gains strong beat",
    ]


@pytest.fixture
def bearish_headlines():
    """Sample bearish headlines for testing"""
    return [
        "Stock crashes 15% on earnings miss",
        "Company faces bankruptcy concerns amid debt crisis",
        "Markets plunge as recession fears intensify",
        "Massive selloff triggered by fraud allegations",
        "Analysts downgrade stock citing weak outlook",
    ]


@pytest.fixture
def neutral_headlines():
    """Sample neutral headlines for testing"""
    return [
        "Company reports in-line quarterly results",
        "Stock trades flat in muted session",
        "Markets await Fed decision",
        "Sector consolidates after recent gains",
        "Trading volume remains average",
    ]


@pytest.fixture
def mixed_headlines(bullish_headlines, bearish_headlines, neutral_headlines):
    """Combine all headlines"""
    return bullish_headlines + bearish_headlines + neutral_headlines


# ============================================================================
# Database Mock Fixtures
# ============================================================================

@pytest.fixture
def mock_database():
    """Create a mock database manager"""
    mock = Mock()
    mock.save_news_article.return_value = 1
    mock.save_sentiment_score.return_value = True
    mock.save_stock_sentiment.return_value = True
    mock.save_market_sentiment.return_value = True
    mock.get_stock_sentiment_history.return_value = []
    mock.get_market_sentiment_history.return_value = []
    return mock


# ============================================================================
# Utility Fixtures
# ============================================================================

@pytest.fixture
def date_range():
    """Create a date range for testing"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=7)
    return start_date, end_date
