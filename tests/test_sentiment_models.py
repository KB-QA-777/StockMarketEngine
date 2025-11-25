"""
Unit tests for sentiment analysis data models
"""

import pytest
from datetime import datetime, timedelta
import sys
import os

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


class TestSentimentSignalEnum:
    """Test SentimentSignal enum"""

    def test_all_signals_defined(self):
        """Test all sentiment signals are defined"""
        expected_signals = [
            "VERY_BULLISH", "BULLISH", "SLIGHTLY_BULLISH",
            "NEUTRAL",
            "SLIGHTLY_BEARISH", "BEARISH", "VERY_BEARISH"
        ]
        actual_signals = [s.name for s in SentimentSignal]
        for signal in expected_signals:
            assert signal in actual_signals

    def test_signal_values(self):
        """Test sentiment signal values"""
        assert SentimentSignal.VERY_BULLISH.value == "very_bullish"
        assert SentimentSignal.NEUTRAL.value == "neutral"
        assert SentimentSignal.VERY_BEARISH.value == "very_bearish"


class TestNewsCategoryEnum:
    """Test NewsCategory enum"""

    def test_earnings_category(self):
        """Test EARNINGS category"""
        assert NewsCategory.EARNINGS.value == "earnings"

    def test_merger_acquisition_category(self):
        """Test MERGER_ACQUISITION category"""
        assert NewsCategory.MERGER_ACQUISITION.value == "merger_acquisition"

    def test_all_categories_have_values(self):
        """Test all categories have string values"""
        for category in NewsCategory:
            assert isinstance(category.value, str)
            assert len(category.value) > 0


class TestMarketRegionEnum:
    """Test MarketRegion enum"""

    def test_india_region(self):
        """Test INDIA region"""
        assert MarketRegion.INDIA.value == "india"

    def test_usa_region(self):
        """Test USA region"""
        assert MarketRegion.USA.value == "usa"

    def test_global_region(self):
        """Test GLOBAL region"""
        assert MarketRegion.GLOBAL.value == "global"


class TestNewsItem:
    """Test NewsItem dataclass"""

    def test_create_news_item(self, sample_bullish_news):
        """Test creating a news item"""
        assert sample_bullish_news.title is not None
        assert sample_bullish_news.source == "Economic Times"
        assert isinstance(sample_bullish_news.published_at, datetime)

    def test_news_item_category_conversion(self):
        """Test category string to enum conversion"""
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
            category="earnings"
        )
        assert news.category == NewsCategory.EARNINGS

    def test_news_item_region_conversion(self):
        """Test region string to enum conversion"""
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
            region="india"
        )
        assert news.region == MarketRegion.INDIA

    def test_get_text_for_analysis_with_all_fields(self, sample_bullish_news):
        """Test get_text_for_analysis with all fields"""
        text = sample_bullish_news.get_text_for_analysis()
        assert sample_bullish_news.title in text
        assert sample_bullish_news.summary in text
        assert sample_bullish_news.content in text

    def test_get_text_for_analysis_minimal(self):
        """Test get_text_for_analysis with minimal fields"""
        news = NewsItem(
            title="Test Title",
            source="Test",
            published_at=datetime.now(),
        )
        text = news.get_text_for_analysis()
        assert "Test Title" in text

    def test_news_item_default_values(self):
        """Test default values for optional fields"""
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
        )
        assert news.url is None
        assert news.content is None
        assert news.symbols == []
        assert news.language == "en"
        assert news.region == MarketRegion.GLOBAL

    def test_news_item_symbols_list(self):
        """Test symbols list handling"""
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
            symbols=["AAPL", "GOOGL", "MSFT"]
        )
        assert len(news.symbols) == 3
        assert "AAPL" in news.symbols


class TestSentimentScore:
    """Test SentimentScore dataclass"""

    def test_create_sentiment_score(self, bullish_sentiment_score):
        """Test creating a sentiment score"""
        assert bullish_sentiment_score.score == 0.65
        assert bullish_sentiment_score.confidence == 0.85
        assert bullish_sentiment_score.signal == SentimentSignal.BULLISH

    def test_from_score_very_bullish(self):
        """Test from_score with very bullish score"""
        score = SentimentScore.from_score(0.7, 0.9, "test")
        assert score.score == 0.7
        assert score.confidence == 0.9
        assert score.signal == SentimentSignal.VERY_BULLISH

    def test_from_score_bullish(self):
        """Test from_score with bullish score"""
        score = SentimentScore.from_score(0.4, 0.8, "test")
        assert score.signal == SentimentSignal.BULLISH

    def test_from_score_slightly_bullish(self):
        """Test from_score with slightly bullish score"""
        score = SentimentScore.from_score(0.15, 0.7, "test")
        assert score.signal == SentimentSignal.SLIGHTLY_BULLISH

    def test_from_score_neutral(self):
        """Test from_score with neutral score"""
        score = SentimentScore.from_score(0.0, 0.6, "test")
        assert score.signal == SentimentSignal.NEUTRAL

    def test_from_score_slightly_bearish(self):
        """Test from_score with slightly bearish score"""
        score = SentimentScore.from_score(-0.15, 0.7, "test")
        assert score.signal == SentimentSignal.SLIGHTLY_BEARISH

    def test_from_score_bearish(self):
        """Test from_score with bearish score"""
        score = SentimentScore.from_score(-0.4, 0.8, "test")
        assert score.signal == SentimentSignal.BEARISH

    def test_from_score_very_bearish(self):
        """Test from_score with very bearish score"""
        score = SentimentScore.from_score(-0.7, 0.9, "test")
        assert score.signal == SentimentSignal.VERY_BEARISH

    def test_is_bullish(self, bullish_sentiment_score, bearish_sentiment_score, neutral_sentiment_score):
        """Test is_bullish method"""
        assert bullish_sentiment_score.is_bullish() is True
        assert bearish_sentiment_score.is_bullish() is False
        assert neutral_sentiment_score.is_bullish() is False

    def test_is_bearish(self, bullish_sentiment_score, bearish_sentiment_score, neutral_sentiment_score):
        """Test is_bearish method"""
        assert bullish_sentiment_score.is_bearish() is False
        assert bearish_sentiment_score.is_bearish() is True
        assert neutral_sentiment_score.is_bearish() is False

    def test_is_neutral(self, bullish_sentiment_score, bearish_sentiment_score, neutral_sentiment_score):
        """Test is_neutral method"""
        assert bullish_sentiment_score.is_neutral() is False
        assert bearish_sentiment_score.is_neutral() is False
        assert neutral_sentiment_score.is_neutral() is True

    def test_get_recommendation_strong_buy(self):
        """Test get_recommendation for VERY_BULLISH"""
        score = SentimentScore.from_score(0.7, 0.9, "test")
        assert score.get_recommendation() == "STRONG BUY"

    def test_get_recommendation_buy(self):
        """Test get_recommendation for BULLISH"""
        score = SentimentScore.from_score(0.4, 0.8, "test")
        assert score.get_recommendation() == "BUY"

    def test_get_recommendation_hold(self):
        """Test get_recommendation for NEUTRAL"""
        score = SentimentScore.from_score(0.0, 0.6, "test")
        assert score.get_recommendation() == "HOLD"

    def test_get_recommendation_sell(self):
        """Test get_recommendation for BEARISH"""
        score = SentimentScore.from_score(-0.4, 0.8, "test")
        assert score.get_recommendation() == "SELL"

    def test_get_recommendation_strong_sell(self):
        """Test get_recommendation for VERY_BEARISH"""
        score = SentimentScore.from_score(-0.7, 0.9, "test")
        assert score.get_recommendation() == "STRONG SELL"

    def test_score_to_signal_boundary_values(self):
        """Test _score_to_signal at boundary values"""
        # Test exact boundary at 0.6
        assert SentimentScore._score_to_signal(0.6) == SentimentSignal.VERY_BULLISH
        # Test just below 0.6
        assert SentimentScore._score_to_signal(0.59) == SentimentSignal.BULLISH
        # Test just above -0.6 (should be BEARISH)
        assert SentimentScore._score_to_signal(-0.59) == SentimentSignal.BEARISH
        # Test at or below -0.6 (should be VERY_BEARISH)
        assert SentimentScore._score_to_signal(-0.6) == SentimentSignal.VERY_BEARISH
        assert SentimentScore._score_to_signal(-0.61) == SentimentSignal.VERY_BEARISH


class TestStockSentiment:
    """Test StockSentiment dataclass"""

    def test_create_stock_sentiment(self, sample_stock_sentiment):
        """Test creating a stock sentiment"""
        assert sample_stock_sentiment.symbol == "RELIANCE"
        assert sample_stock_sentiment.overall_score == 0.45
        assert sample_stock_sentiment.recommendation == "BUY"

    def test_update_overall_with_news_sentiment_only(self):
        """Test update_overall with only news sentiment"""
        news_sentiment = SentimentScore.from_score(0.5, 0.8, "test")
        stock = StockSentiment(
            symbol="TEST",
            news_sentiment=news_sentiment,
        )
        stock.update_overall()
        assert stock.overall_score == pytest.approx(0.5, rel=0.01)

    def test_update_overall_with_multiple_sentiments(self):
        """Test update_overall with multiple sentiment sources"""
        news_sentiment = SentimentScore.from_score(0.6, 0.8, "news")
        analyst_sentiment = SentimentScore.from_score(0.4, 0.7, "analyst")

        stock = StockSentiment(
            symbol="TEST",
            news_sentiment=news_sentiment,
            analyst_sentiment=analyst_sentiment,
        )
        stock.update_overall()

        # Weighted average: news (0.4 weight) + analyst (0.3 weight)
        expected = (0.6 * 0.4 + 0.4 * 0.3) / (0.4 + 0.3)
        assert stock.overall_score == pytest.approx(expected, rel=0.01)

    def test_update_overall_empty(self):
        """Test update_overall with no sentiment data"""
        stock = StockSentiment(symbol="TEST")
        stock.update_overall()
        assert stock.overall_score == 0.0

    def test_get_summary(self, sample_stock_sentiment):
        """Test get_summary method"""
        summary = sample_stock_sentiment.get_summary()

        assert summary["symbol"] == "RELIANCE"
        assert summary["name"] == "Reliance Industries Ltd"
        assert "overall_score" in summary
        assert "signal" in summary
        assert "recommendation" in summary
        assert "positive_news" in summary
        assert "negative_news" in summary
        assert "neutral_news" in summary

    def test_get_summary_keys(self, sample_stock_sentiment):
        """Test all required keys in summary"""
        summary = sample_stock_sentiment.get_summary()
        required_keys = [
            "symbol", "name", "overall_score", "signal", "recommendation",
            "positive_news", "negative_news", "neutral_news", "total_news",
            "major_events", "key_factors", "risk_level", "trend", "analyzed_at"
        ]
        for key in required_keys:
            assert key in summary

    def test_stock_sentiment_default_values(self):
        """Test default values"""
        stock = StockSentiment(symbol="TEST")
        assert stock.overall_score == 0.0
        assert stock.overall_signal == SentimentSignal.NEUTRAL
        assert stock.positive_news_count == 0
        assert stock.negative_news_count == 0
        assert stock.risk_level == "medium"
        assert stock.recommendation == "HOLD"
        assert stock.trend == "stable"


class TestMarketSentiment:
    """Test MarketSentiment dataclass"""

    def test_create_market_sentiment(self, sample_indian_market_sentiment):
        """Test creating market sentiment"""
        assert sample_indian_market_sentiment.region == MarketRegion.INDIA
        assert sample_indian_market_sentiment.overall_score == 0.35
        assert sample_indian_market_sentiment.fear_greed_index == 65.0

    def test_get_fear_greed_label_extreme_greed(self):
        """Test fear/greed label for extreme greed"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            fear_greed_index=85.0
        )
        assert sentiment.get_fear_greed_label() == "Extreme Greed"

    def test_get_fear_greed_label_greed(self):
        """Test fear/greed label for greed"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            fear_greed_index=65.0
        )
        assert sentiment.get_fear_greed_label() == "Greed"

    def test_get_fear_greed_label_neutral(self):
        """Test fear/greed label for neutral"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            fear_greed_index=50.0
        )
        assert sentiment.get_fear_greed_label() == "Neutral"

    def test_get_fear_greed_label_fear(self):
        """Test fear/greed label for fear"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            fear_greed_index=30.0
        )
        assert sentiment.get_fear_greed_label() == "Fear"

    def test_get_fear_greed_label_extreme_fear(self):
        """Test fear/greed label for extreme fear"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            fear_greed_index=15.0
        )
        assert sentiment.get_fear_greed_label() == "Extreme Fear"

    def test_get_summary(self, sample_indian_market_sentiment):
        """Test get_summary method"""
        summary = sample_indian_market_sentiment.get_summary()

        assert summary["region"] == "india"
        assert summary["name"] == "Indian Stock Market (NSE/BSE)"
        assert "overall_score" in summary
        assert "fear_greed_index" in summary
        assert "fear_greed_label" in summary
        assert "outlook" in summary

    def test_get_summary_keys(self, sample_indian_market_sentiment):
        """Test all required keys in summary"""
        summary = sample_indian_market_sentiment.get_summary()
        required_keys = [
            "region", "name", "overall_score", "signal", "fear_greed_index",
            "fear_greed_label", "volatility_index", "market_breadth",
            "outlook", "prediction", "confidence", "top_sectors",
            "key_news_count", "analyzed_at"
        ]
        for key in required_keys:
            assert key in summary

    def test_market_sentiment_default_values(self):
        """Test default values"""
        sentiment = MarketSentiment(
            region=MarketRegion.GLOBAL,
            name="Test"
        )
        assert sentiment.overall_score == 0.0
        assert sentiment.fear_greed_index == 50.0
        assert sentiment.outlook == "neutral"
        assert sentiment.confidence == 0.5


class TestGlobalSentimentOverview:
    """Test GlobalSentimentOverview dataclass"""

    def test_create_global_sentiment(self, sample_global_sentiment_overview):
        """Test creating global sentiment overview"""
        assert sample_global_sentiment_overview.overall_score == 0.25
        assert sample_global_sentiment_overview.global_fear_greed == 55.0

    def test_get_summary(self, sample_global_sentiment_overview):
        """Test get_summary method"""
        summary = sample_global_sentiment_overview.get_summary()

        assert "overall_score" in summary
        assert "signal" in summary
        assert "global_fear_greed" in summary
        assert "regions_analyzed" in summary
        assert "major_indices" in summary

    def test_get_summary_keys(self, sample_global_sentiment_overview):
        """Test all required keys in summary"""
        summary = sample_global_sentiment_overview.get_summary()
        required_keys = [
            "overall_score", "signal", "global_fear_greed",
            "regions_analyzed", "major_indices", "geopolitical_risks",
            "prediction", "analyzed_at"
        ]
        for key in required_keys:
            assert key in summary

    def test_global_sentiment_default_values(self):
        """Test default values"""
        overview = GlobalSentimentOverview()
        assert overview.overall_score == 0.0
        assert overview.overall_signal == SentimentSignal.NEUTRAL
        assert overview.global_fear_greed == 50.0
        assert overview.regional_sentiments == {}


class TestSentimentScoreBoundaryConditions:
    """Test boundary conditions for sentiment scores"""

    def test_score_at_upper_boundary(self):
        """Test score at 1.0"""
        score = SentimentScore.from_score(1.0, 1.0, "test")
        assert score.signal == SentimentSignal.VERY_BULLISH

    def test_score_at_lower_boundary(self):
        """Test score at -1.0"""
        score = SentimentScore.from_score(-1.0, 1.0, "test")
        assert score.signal == SentimentSignal.VERY_BEARISH

    def test_score_at_zero(self):
        """Test score at 0.0"""
        score = SentimentScore.from_score(0.0, 0.5, "test")
        assert score.signal == SentimentSignal.NEUTRAL

    def test_confidence_at_zero(self):
        """Test with zero confidence"""
        score = SentimentScore.from_score(0.5, 0.0, "test")
        assert score.confidence == 0.0

    def test_confidence_at_one(self):
        """Test with full confidence"""
        score = SentimentScore.from_score(0.5, 1.0, "test")
        assert score.confidence == 1.0


class TestNewsItemEdgeCases:
    """Test edge cases for NewsItem"""

    def test_empty_title(self):
        """Test with empty title"""
        news = NewsItem(
            title="",
            source="Test",
            published_at=datetime.now()
        )
        assert news.title == ""
        assert news.get_text_for_analysis() == ""

    def test_very_long_content(self):
        """Test with very long content"""
        long_content = "A" * 10000
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
            content=long_content
        )
        text = news.get_text_for_analysis()
        assert len(text) > 10000

    def test_special_characters_in_title(self):
        """Test with special characters"""
        news = NewsItem(
            title="Stock 📈 gains +15% & more!",
            source="Test",
            published_at=datetime.now()
        )
        assert "📈" in news.title
        assert "+15%" in news.title

    def test_none_optional_fields(self):
        """Test all optional fields as None"""
        news = NewsItem(
            title="Test",
            source="Test",
            published_at=datetime.now(),
            url=None,
            content=None,
            summary=None,
            author=None,
        )
        assert news.url is None
        text = news.get_text_for_analysis()
        assert text == "Test"
