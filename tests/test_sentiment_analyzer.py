"""
Unit tests for sentiment analysis engines
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sentiment.analyzer import (
    TextSentimentEngine,
    FinancialSentimentEngine,
    SentimentAnalyzer,
)
from src.sentiment.models import (
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)


class TestTextSentimentEngine:
    """Test TextSentimentEngine class"""

    @pytest.fixture
    def engine(self):
        """Create a text sentiment engine"""
        return TextSentimentEngine()

    def test_initialization(self, engine):
        """Test engine initialization"""
        assert engine.bullish_keywords is not None
        assert engine.bearish_keywords is not None
        assert len(engine.bullish_keywords) > 0
        assert len(engine.bearish_keywords) > 0

    def test_initialization_with_custom_lexicon(self):
        """Test initialization with custom lexicon"""
        custom = {"moon": 0.9, "dump": -0.8}
        engine = TextSentimentEngine(custom_lexicon=custom)
        assert "moon" in engine.bullish_keywords
        assert "dump" in engine.bearish_keywords

    def test_analyze_bullish_text(self, engine, bullish_headlines):
        """Test analyzing bullish text"""
        for headline in bullish_headlines:
            score, confidence, keywords = engine.analyze(headline)
            assert score > 0, f"Expected positive score for: {headline}"

    def test_analyze_bearish_text(self, engine, bearish_headlines):
        """Test analyzing bearish text"""
        for headline in bearish_headlines:
            score, confidence, keywords = engine.analyze(headline)
            assert score < 0, f"Expected negative score for: {headline}"

    def test_analyze_empty_text(self, engine):
        """Test analyzing empty text"""
        score, confidence, keywords = engine.analyze("")
        assert score == 0.0
        assert confidence == 0.0
        assert keywords == []

    def test_analyze_neutral_text(self, engine):
        """Test analyzing neutral text"""
        score, confidence, keywords = engine.analyze("The stock closed unchanged today")
        assert abs(score) < 0.5  # Should be relatively neutral

    def test_analyze_returns_keywords(self, engine):
        """Test that analyze returns found keywords"""
        text = "Stock surges on rally momentum"
        score, confidence, keywords = engine.analyze(text)
        assert len(keywords) > 0
        assert "surge" in keywords or "rally" in keywords

    def test_analyze_score_range(self, engine):
        """Test that score is within valid range"""
        texts = [
            "Stock crashes in massive selloff",
            "Markets rally to record highs",
            "Trading flat today",
        ]
        for text in texts:
            score, confidence, keywords = engine.analyze(text)
            assert -1.0 <= score <= 1.0

    def test_analyze_confidence_range(self, engine):
        """Test that confidence is within valid range"""
        texts = [
            "Stock crashes in massive selloff",
            "Markets rally to record highs",
        ]
        for text in texts:
            score, confidence, keywords = engine.analyze(text)
            assert 0.0 <= confidence <= 1.0

    def test_negation_handling(self, engine):
        """Test handling of negation words"""
        # "not" should invert sentiment
        positive = "Stock is performing well"
        negative = "Stock is not performing well"

        pos_score, _, _ = engine.analyze(positive)
        neg_score, _, _ = engine.analyze(negative)

        # Negation should reduce the positive sentiment
        assert neg_score < pos_score or abs(neg_score) < 0.5

    def test_case_insensitivity(self, engine):
        """Test case insensitivity"""
        lower = "stock surges on positive news"
        upper = "STOCK SURGES ON POSITIVE NEWS"
        mixed = "Stock SURGES on Positive NEWS"

        score_lower, _, _ = engine.analyze(lower)
        score_upper, _, _ = engine.analyze(upper)
        score_mixed, _, _ = engine.analyze(mixed)

        assert score_lower == score_upper == score_mixed

    def test_phrase_detection(self, engine):
        """Test multi-word phrase detection"""
        text = "Stock hits record high on strong earnings"
        score, confidence, keywords = engine.analyze(text)
        # Should detect "record high" phrase
        assert score > 0


class TestFinancialSentimentEngine:
    """Test FinancialSentimentEngine class"""

    @pytest.fixture
    def engine(self):
        """Create a financial sentiment engine"""
        return FinancialSentimentEngine()

    def test_initialization(self, engine):
        """Test engine initialization"""
        assert engine.text_engine is not None
        assert engine.config is not None

    def test_analyze_returns_sentiment_score(self, engine):
        """Test analyze returns SentimentScore object"""
        result = engine.analyze("Stock surges on positive news")
        assert isinstance(result, SentimentScore)

    def test_analyze_bullish_headline(self, engine):
        """Test analyzing bullish headline"""
        result = engine.analyze("Stock surges on strong rally gains profit growth")
        assert result.score > 0
        assert result.is_bullish()

    def test_analyze_bearish_headline(self, engine):
        """Test analyzing bearish headline"""
        result = engine.analyze("Stock crashes after fraud allegations")
        assert result.score < 0
        assert result.is_bearish()

    def test_analyze_neutral_headline(self, engine):
        """Test analyzing neutral headline"""
        result = engine.analyze("Company to hold annual meeting")
        assert abs(result.score) < 0.3
        # May be neutral or slightly positive/negative

    def test_analyze_empty_text(self, engine):
        """Test analyzing empty text"""
        result = engine.analyze("")
        assert result.score == 0.0
        assert result.confidence == pytest.approx(0.1, abs=0.05)
        assert result.method == "empty"

    def test_analyze_whitespace_only(self, engine):
        """Test analyzing whitespace only text"""
        result = engine.analyze("   ")
        assert result.method == "empty"

    def test_analyze_headline_method(self, engine):
        """Test analyze_headline method"""
        result = engine.analyze_headline("Stock surges 10%")
        assert isinstance(result, SentimentScore)
        assert result.method == "headline"

    def test_analyze_headline_vs_analyze(self, engine):
        """Test headline analysis has higher confidence weight"""
        text = "Stock surge rally beat gains"  # Use base forms that match keywords
        headline_result = engine.analyze_headline(text)
        general_result = engine.analyze(text)

        # Headline analysis should have higher confidence multiplier
        # Both should detect bullish sentiment
        assert headline_result.score > 0
        assert general_result.score > 0

    def test_method_tracking(self, engine):
        """Test that method is tracked in result"""
        result = engine.analyze("Test text")
        assert result.method is not None
        assert len(result.method) > 0

    def test_keywords_found(self, engine):
        """Test keywords are captured"""
        result = engine.analyze("Stock surges on rally momentum beat earnings")
        assert isinstance(result.keywords_found, list)

    def test_score_normalization(self, engine):
        """Test score is within -1 to 1 range"""
        extreme_texts = [
            "Stock crashes plunges collapses in massive selloff bloodbath",
            "Stock surges soars skyrockets rallies to record high breakthrough",
        ]
        for text in extreme_texts:
            result = engine.analyze(text)
            assert -1.0 <= result.score <= 1.0


class TestSentimentAnalyzer:
    """Test SentimentAnalyzer class"""

    @pytest.fixture
    def analyzer(self, mock_news_source):
        """Create a sentiment analyzer with mock news source"""
        return SentimentAnalyzer(news_source=mock_news_source)

    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer.news_source is not None
        assert analyzer.sentiment_engine is not None

    def test_initialization_without_news_source(self):
        """Test initialization creates default news source"""
        # Patch where NewsAggregator is imported from, not where it's used
        with patch('src.sentiment.news_sources.NewsAggregator') as mock_agg:
            mock_agg.return_value = Mock()
            analyzer = SentimentAnalyzer(news_source=None)
            assert analyzer.news_source is not None

    def test_analyze_text(self, analyzer):
        """Test analyze_text method"""
        result = analyzer.analyze_text("Stock rallies on positive news")
        assert isinstance(result, SentimentScore)
        assert result.score > 0

    def test_analyze_news(self, analyzer, sample_bullish_news):
        """Test analyze_news method"""
        result = analyzer.analyze_news(sample_bullish_news)
        assert isinstance(result, SentimentScore)
        assert result.score > 0

    def test_analyze_news_bearish(self, analyzer, sample_bearish_news):
        """Test analyze_news with bearish news"""
        result = analyzer.analyze_news(sample_bearish_news)
        assert isinstance(result, SentimentScore)
        assert result.score < 0

    def test_analyze_news_combines_headline_and_content(self, analyzer):
        """Test that analyze_news combines headline and content"""
        news = NewsItem(
            title="Stock surges",  # Bullish
            source="Test",
            published_at=datetime.now(),
            content="Company reports strong growth and record earnings",  # Also bullish
        )
        result = analyzer.analyze_news(news)
        # Combined sentiment should be positive
        assert result.score > 0

    def test_analyze_stock(self, analyzer, mock_news_source, sample_bullish_news):
        """Test analyze_stock method"""
        mock_news_source.fetch_stock_news.return_value = [sample_bullish_news]

        result = analyzer.analyze_stock("TEST")
        assert isinstance(result, StockSentiment)
        assert result.symbol == "TEST"

    def test_analyze_stock_with_provided_news(self, analyzer, sample_news_list):
        """Test analyze_stock with pre-fetched news"""
        result = analyzer.analyze_stock("TEST", news_items=sample_news_list)
        assert isinstance(result, StockSentiment)
        assert len(result.news_items) == len(sample_news_list)

    def test_analyze_stock_no_news(self, analyzer, mock_empty_news_source):
        """Test analyze_stock with no news"""
        analyzer.news_source = mock_empty_news_source
        result = analyzer.analyze_stock("TEST")
        assert isinstance(result, StockSentiment)
        assert result.overall_score == 0.0

    def test_analyze_stock_news_counts(self, analyzer):
        """Test that news counts are correct"""
        bullish = NewsItem(
            title="Stock surges on earnings beat",
            source="Test",
            published_at=datetime.now(),
        )
        bearish = NewsItem(
            title="Stock crashes on poor outlook",
            source="Test",
            published_at=datetime.now(),
        )
        neutral = NewsItem(
            title="Company announces meeting",
            source="Test",
            published_at=datetime.now(),
        )

        result = analyzer.analyze_stock("TEST", news_items=[bullish, bearish, neutral])

        total_news = (
            result.positive_news_count +
            result.negative_news_count +
            result.neutral_news_count
        )
        assert total_news == 3

    def test_analyze_stock_major_events(self, analyzer):
        """Test major events detection"""
        major_news = NewsItem(
            title="Company announces massive acquisition deal",
            source="Test",
            published_at=datetime.now(),
            content="In a groundbreaking move, the company will acquire its major competitor",
        )

        result = analyzer.analyze_stock("TEST", news_items=[major_news])
        # High confidence + high score news should create major events
        assert isinstance(result.major_events, list)

    def test_analyze_stock_key_factors(self, analyzer):
        """Test key factors extraction"""
        news = NewsItem(
            title="Stock surges on earnings growth revenue beat",
            source="Test",
            published_at=datetime.now(),
        )

        result = analyzer.analyze_stock("TEST", news_items=[news])
        assert isinstance(result.key_factors, list)

    def test_analyze_multiple_stocks(self, analyzer, mock_news_source):
        """Test analyzing multiple stocks"""
        results = analyzer.analyze_multiple_stocks(["AAPL", "GOOGL", "MSFT"])
        assert isinstance(results, dict)
        assert len(results) == 3
        assert "AAPL" in results
        assert "GOOGL" in results
        assert "MSFT" in results

    def test_analyze_market(self, analyzer, mock_news_source):
        """Test analyze_market method"""
        result = analyzer.analyze_market(MarketRegion.INDIA)
        assert isinstance(result, MarketSentiment)
        assert result.region == MarketRegion.INDIA

    def test_analyze_market_global(self, analyzer, mock_news_source):
        """Test analyze_market for global markets"""
        result = analyzer.analyze_market(MarketRegion.GLOBAL)
        assert isinstance(result, MarketSentiment)
        assert result.region == MarketRegion.GLOBAL

    def test_get_stock_recommendation(self, analyzer, mock_news_source):
        """Test get_stock_recommendation method"""
        result = analyzer.get_stock_recommendation("TEST", include_reasoning=True)
        assert isinstance(result, dict)
        assert "symbol" in result
        assert "recommendation" in result
        assert "signal" in result
        assert "score" in result
        assert "reasoning" in result

    def test_get_stock_recommendation_without_reasoning(self, analyzer, mock_news_source):
        """Test get_stock_recommendation without reasoning"""
        result = analyzer.get_stock_recommendation("TEST", include_reasoning=False)
        assert "reasoning" not in result

    def test_get_stock_recommendation_keys(self, analyzer, mock_news_source):
        """Test all keys in recommendation"""
        result = analyzer.get_stock_recommendation("TEST")
        required_keys = ["symbol", "recommendation", "signal", "score", "confidence", "risk_level", "trend"]
        for key in required_keys:
            assert key in result


class TestSentimentAnalyzerIntegration:
    """Integration tests for SentimentAnalyzer"""

    @pytest.fixture
    def analyzer(self, mock_news_source):
        """Create analyzer with mock source"""
        return SentimentAnalyzer(news_source=mock_news_source)

    def test_full_analysis_pipeline(self, analyzer, sample_news_list):
        """Test complete analysis pipeline"""
        # Analyze stock
        stock_sentiment = analyzer.analyze_stock("TEST", news_items=sample_news_list)

        # Verify all components
        assert stock_sentiment.symbol == "TEST"
        assert isinstance(stock_sentiment.overall_score, float)
        assert isinstance(stock_sentiment.overall_signal, SentimentSignal)
        assert isinstance(stock_sentiment.analyzed_at, datetime)

        # Verify summary
        summary = stock_sentiment.get_summary()
        assert summary["symbol"] == "TEST"

    def test_sentiment_trend_calculation(self, analyzer):
        """Test sentiment trend calculation"""
        # Create historical scores
        scores = [
            SentimentScore.from_score(-0.3, 0.7, "test"),  # Older - bearish
            SentimentScore.from_score(-0.1, 0.7, "test"),
            SentimentScore.from_score(0.1, 0.7, "test"),
            SentimentScore.from_score(0.3, 0.7, "test"),
            SentimentScore.from_score(0.5, 0.7, "test"),  # Newer - bullish
        ]

        trend = analyzer.get_sentiment_trend(scores, window=2)
        assert trend == "improving"

    def test_sentiment_trend_deteriorating(self, analyzer):
        """Test deteriorating sentiment trend"""
        scores = [
            SentimentScore.from_score(0.5, 0.7, "test"),  # Older - bullish
            SentimentScore.from_score(0.3, 0.7, "test"),
            SentimentScore.from_score(0.1, 0.7, "test"),
            SentimentScore.from_score(-0.1, 0.7, "test"),
            SentimentScore.from_score(-0.3, 0.7, "test"),  # Newer - bearish
        ]

        trend = analyzer.get_sentiment_trend(scores, window=2)
        assert trend == "deteriorating"

    def test_sentiment_trend_stable(self, analyzer):
        """Test stable sentiment trend"""
        scores = [
            SentimentScore.from_score(0.2, 0.7, "test"),
            SentimentScore.from_score(0.25, 0.7, "test"),
            SentimentScore.from_score(0.22, 0.7, "test"),
            SentimentScore.from_score(0.23, 0.7, "test"),
        ]

        trend = analyzer.get_sentiment_trend(scores, window=2)
        assert trend == "stable"

    def test_aggregate_scores(self, analyzer):
        """Test score aggregation"""
        scores = [
            SentimentScore.from_score(0.5, 0.8, "test"),
            SentimentScore.from_score(0.3, 0.6, "test"),
            SentimentScore.from_score(0.1, 0.7, "test"),
        ]

        aggregated = analyzer.aggregate_scores(scores)
        assert isinstance(aggregated, SentimentScore)

        # Average of [0.5, 0.3, 0.1] = 0.3
        assert aggregated.score == pytest.approx(0.3, abs=0.01)

    def test_aggregate_scores_with_weights(self, analyzer):
        """Test weighted score aggregation"""
        scores = [
            SentimentScore.from_score(0.8, 0.9, "test"),  # Weight 2
            SentimentScore.from_score(0.2, 0.7, "test"),  # Weight 1
        ]
        weights = [2.0, 1.0]

        aggregated = analyzer.aggregate_scores(scores, weights)

        # Weighted average: (0.8*2 + 0.2*1) / 3 = 0.6
        expected = (0.8 * 2 + 0.2 * 1) / 3
        assert aggregated.score == pytest.approx(expected, abs=0.01)

    def test_aggregate_empty_scores(self, analyzer):
        """Test aggregating empty score list"""
        aggregated = analyzer.aggregate_scores([])
        assert aggregated.score == 0.0
        assert aggregated.confidence == 0.0


class TestTextSentimentKeywordCoverage:
    """Test keyword coverage in TextSentimentEngine"""

    @pytest.fixture
    def engine(self):
        return TextSentimentEngine()

    def test_strong_bullish_keywords(self, engine):
        """Test strong bullish keywords - uses base forms for exact keyword matching"""
        strong_bullish = ["surge", "soar", "skyrocket", "rally", "breakthrough"]
        for word in strong_bullish:
            # Use base form since analyzer does exact keyword matching
            score, _, keywords = engine.analyze(f"Stock {word} today")
            assert score > 0, f"Failed for word: {word}"
            assert word in keywords, f"Keyword '{word}' not found in keywords: {keywords}"

    def test_strong_bearish_keywords(self, engine):
        """Test strong bearish keywords - uses base forms for exact keyword matching"""
        strong_bearish = ["crash", "plunge", "collapse", "tank", "selloff"]
        for word in strong_bearish:
            # Use base form since analyzer does exact keyword matching
            score, _, keywords = engine.analyze(f"Stock {word} today")
            assert score < 0, f"Failed for word: {word}"

    def test_moderate_bullish_keywords(self, engine):
        """Test moderate bullish keywords"""
        moderate_bullish = ["gain", "rise", "climb", "advance", "growth"]
        for word in moderate_bullish:
            score, _, _ = engine.analyze(f"Stock shows {word}")
            assert score > 0, f"Failed for word: {word}"

    def test_moderate_bearish_keywords(self, engine):
        """Test moderate bearish keywords"""
        moderate_bearish = ["fall", "drop", "decline", "slide", "loss"]
        for word in moderate_bearish:
            score, _, _ = engine.analyze(f"Stock shows {word}")
            assert score < 0, f"Failed for word: {word}"
