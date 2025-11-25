"""
Unit tests for market sentiment analyzers
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sentiment.market_sentiment import (
    MarketSentimentAnalyzer,
    IndianMarketSentiment,
    GlobalMarketSentiment,
    INDIAN_INDICES,
    INDIAN_SECTORS,
    GLOBAL_INDICES,
)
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


class TestMarketSentimentAnalyzer:
    """Test MarketSentimentAnalyzer base class"""

    @pytest.fixture
    def analyzer(self, mock_news_source):
        """Create a market sentiment analyzer"""
        return MarketSentimentAnalyzer(news_source=mock_news_source)

    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer.news_source is not None
        assert analyzer.sentiment_engine is not None
        assert analyzer.stock_analyzer is not None

    def test_initialization_without_news_source(self):
        """Test initialization creates default news source"""
        # Patch where NewsAggregator is imported from, not where it's used
        with patch('src.sentiment.news_sources.NewsAggregator') as mock_agg:
            mock_agg.return_value = Mock()
            analyzer = MarketSentimentAnalyzer(news_source=None)
            assert analyzer.news_source is not None

    def test_calculate_market_breadth_all_positive(self, analyzer):
        """Test market breadth with all positive stocks"""
        sentiments = {
            "STOCK1": StockSentiment(symbol="STOCK1", overall_score=0.5),
            "STOCK2": StockSentiment(symbol="STOCK2", overall_score=0.3),
            "STOCK3": StockSentiment(symbol="STOCK3", overall_score=0.2),
        }
        breadth = analyzer._calculate_market_breadth(sentiments)
        assert breadth == 100.0

    def test_calculate_market_breadth_all_negative(self, analyzer):
        """Test market breadth with all negative stocks"""
        sentiments = {
            "STOCK1": StockSentiment(symbol="STOCK1", overall_score=-0.5),
            "STOCK2": StockSentiment(symbol="STOCK2", overall_score=-0.3),
            "STOCK3": StockSentiment(symbol="STOCK3", overall_score=-0.2),
        }
        breadth = analyzer._calculate_market_breadth(sentiments)
        assert breadth == 0.0

    def test_calculate_market_breadth_mixed(self, analyzer):
        """Test market breadth with mixed stocks"""
        sentiments = {
            "STOCK1": StockSentiment(symbol="STOCK1", overall_score=0.5),
            "STOCK2": StockSentiment(symbol="STOCK2", overall_score=-0.3),
        }
        breadth = analyzer._calculate_market_breadth(sentiments)
        assert breadth == 50.0

    def test_calculate_market_breadth_empty(self, analyzer):
        """Test market breadth with no stocks"""
        breadth = analyzer._calculate_market_breadth({})
        assert breadth == 50.0  # Default value

    def test_extract_global_factors(self, analyzer, sample_news_list):
        """Test extracting global factors from news"""
        factors = analyzer._extract_global_factors(sample_news_list)
        assert isinstance(factors, list)
        assert len(factors) <= 5  # Max 5 factors


class TestIndianMarketSentiment:
    """Test IndianMarketSentiment analyzer"""

    @pytest.fixture
    def analyzer(self, mock_news_source):
        """Create an Indian market sentiment analyzer"""
        return IndianMarketSentiment(news_source=mock_news_source)

    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer.news_source is not None

    def test_analyze_returns_market_sentiment(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze returns MarketSentiment object"""
        mock_news_source.fetch_indian_market_news.return_value = sample_news_list

        result = analyzer.analyze()
        assert isinstance(result, MarketSentiment)
        assert result.region == MarketRegion.INDIA

    def test_analyze_with_sectors(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze includes sector sentiments"""
        mock_news_source.fetch_indian_market_news.return_value = sample_news_list

        result = analyzer.analyze(include_sectors=True)
        assert isinstance(result.sector_sentiments, dict)

    def test_analyze_without_sectors(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze without sector analysis"""
        mock_news_source.fetch_indian_market_news.return_value = sample_news_list

        result = analyzer.analyze(include_sectors=False)
        assert isinstance(result, MarketSentiment)

    def test_analyze_empty_news(self, analyzer, mock_empty_news_source):
        """Test analyze with no news"""
        analyzer.news_source = mock_empty_news_source

        result = analyzer.analyze()
        assert isinstance(result, MarketSentiment)
        assert result.overall_score == 0.0

    def test_determine_outlook_bullish(self, analyzer):
        """Test outlook determination for bullish market"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            overall_score=0.4,
            fear_greed_index=70.0,
        )
        analyzer._determine_outlook(sentiment)
        assert sentiment.outlook == "bullish"
        assert len(sentiment.prediction) > 0

    def test_determine_outlook_bearish(self, analyzer):
        """Test outlook determination for bearish market"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            overall_score=-0.4,
            fear_greed_index=30.0,
        )
        analyzer._determine_outlook(sentiment)
        assert sentiment.outlook == "bearish"

    def test_determine_outlook_neutral(self, analyzer):
        """Test outlook determination for neutral market"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            overall_score=0.05,
            fear_greed_index=50.0,
        )
        analyzer._determine_outlook(sentiment)
        assert sentiment.outlook == "neutral"

    def test_determine_outlook_moderately_bullish(self, analyzer):
        """Test moderately bullish outlook"""
        sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Test",
            overall_score=0.2,
            fear_greed_index=55.0,
        )
        analyzer._determine_outlook(sentiment)
        assert sentiment.outlook == "moderately bullish"

    def test_get_trending_indian_stocks(self, analyzer):
        """Test extracting trending stocks from news"""
        news = [
            NewsItem(
                title="RELIANCE hits new high, TCS follows",
                source="Test",
                published_at=datetime.now(),
            ),
            NewsItem(
                title="HDFC Bank leads banking rally",
                source="Test",
                published_at=datetime.now(),
            ),
        ]
        trending = analyzer._get_trending_indian_stocks(news)
        assert isinstance(trending, list)
        assert len(trending) <= 10

    def test_get_india_global_factors(self, analyzer):
        """Test extracting global factors affecting India"""
        news = [
            NewsItem(
                title="Fed rate decision impacts rupee",
                source="Test",
                published_at=datetime.now(),
                content="Dollar strengthens against emerging market currencies",
            ),
            NewsItem(
                title="Oil prices surge on OPEC cuts",
                source="Test",
                published_at=datetime.now(),
                content="Crude oil rises affecting fuel costs",
            ),
        ]
        factors = analyzer._get_india_global_factors(news)
        assert isinstance(factors, list)
        # Should detect Fed/Dollar and Oil factors
        assert any("Fed" in f or "Dollar" in f or "oil" in f.lower() for f in factors) or len(factors) == 0

    def test_get_nifty_outlook(self, analyzer, mock_news_source, sample_news_list):
        """Test get_nifty_outlook method"""
        mock_news_source.fetch_indian_market_news.return_value = sample_news_list

        result = analyzer.get_nifty_outlook()
        assert isinstance(result, dict)
        assert result["index"] == "NIFTY 50"
        assert "sentiment_score" in result
        assert "fear_greed_index" in result
        assert "outlook" in result
        assert "trading_suggestion" in result

    def test_get_nifty_outlook_keys(self, analyzer, mock_news_source, sample_news_list):
        """Test all required keys in Nifty outlook"""
        mock_news_source.fetch_indian_market_news.return_value = sample_news_list

        result = analyzer.get_nifty_outlook()
        required_keys = [
            "index", "overall_sentiment", "sentiment_score", "fear_greed_index",
            "fear_greed_label", "outlook", "prediction", "key_sectors",
            "global_factors", "confidence", "analyzed_at", "trading_suggestion"
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"


class TestGlobalMarketSentiment:
    """Test GlobalMarketSentiment analyzer"""

    @pytest.fixture
    def analyzer(self, mock_news_source):
        """Create a global market sentiment analyzer"""
        return GlobalMarketSentiment(news_source=mock_news_source)

    def test_initialization(self, analyzer):
        """Test analyzer initialization"""
        assert analyzer.news_source is not None

    def test_analyze_returns_global_overview(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze returns GlobalSentimentOverview"""
        mock_news_source.fetch_all_news.return_value = sample_news_list
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer.analyze()
        assert isinstance(result, GlobalSentimentOverview)

    def test_analyze_with_specific_regions(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze with specific regions"""
        mock_news_source.fetch_all_news.return_value = sample_news_list
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer.analyze(regions=[MarketRegion.USA, MarketRegion.INDIA])
        assert isinstance(result, GlobalSentimentOverview)

    def test_analyze_default_regions(self, analyzer, mock_news_source, sample_news_list):
        """Test analyze with default regions"""
        mock_news_source.fetch_all_news.return_value = sample_news_list
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer.analyze()
        # Should analyze multiple regions by default
        assert isinstance(result.regional_sentiments, dict)

    def test_analyze_region(self, analyzer, mock_news_source, sample_news_list):
        """Test analyzing a specific region"""
        mock_news_source.fetch_all_news.return_value = sample_news_list

        result = analyzer._analyze_region(MarketRegion.USA)
        assert isinstance(result, MarketSentiment)
        assert result.region == MarketRegion.USA

    def test_analyze_major_indices(self, analyzer, mock_news_source, sample_news_list):
        """Test analyzing major indices"""
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer._analyze_major_indices()
        assert isinstance(result, dict)
        # Should have entries for major indices
        expected_indices = ["S&P 500", "Nasdaq", "FTSE 100", "Nikkei 225"]
        for index in expected_indices:
            assert index in result

    def test_extract_geopolitical_risks(self, analyzer):
        """Test extracting geopolitical risks"""
        news = [
            NewsItem(
                title="US-China trade tensions escalate",
                source="Test",
                published_at=datetime.now(),
                content="Tariffs increased amid trade war concerns",
            ),
            NewsItem(
                title="Middle East conflict affects oil",
                source="Test",
                published_at=datetime.now(),
            ),
        ]
        risks = analyzer._extract_geopolitical_risks(news)
        assert isinstance(risks, list)

    def test_analyze_currency_sentiment(self, analyzer):
        """Test analyzing currency sentiment"""
        news = [
            NewsItem(
                title="Dollar strengthens against major currencies",
                source="Test",
                published_at=datetime.now(),
                content="USD gains momentum",
            ),
        ]
        sentiment = analyzer._analyze_currency_sentiment(news)
        assert isinstance(sentiment, dict)
        assert "USD" in sentiment

    def test_analyze_commodity_sentiment(self, analyzer):
        """Test analyzing commodity sentiment"""
        news = [
            NewsItem(
                title="Gold prices surge on safe-haven demand",
                source="Test",
                published_at=datetime.now(),
                content="Precious metals rally continues",
            ),
        ]
        sentiment = analyzer._analyze_commodity_sentiment(news)
        assert isinstance(sentiment, dict)
        assert "Gold" in sentiment

    def test_generate_global_prediction(self, analyzer):
        """Test generating global prediction"""
        overview = GlobalSentimentOverview(
            overall_score=0.4,
            global_fear_greed=65.0,
            geopolitical_risks=["Trade tensions"],
        )
        prediction = analyzer._generate_global_prediction(overview)
        assert isinstance(prediction, str)
        assert len(prediction) > 0

    def test_generate_prediction_bullish(self, analyzer):
        """Test prediction for bullish market"""
        overview = GlobalSentimentOverview(
            overall_score=0.5,
            global_fear_greed=70.0,
        )
        prediction = analyzer._generate_global_prediction(overview)
        assert "positive" in prediction.lower() or "risk-on" in prediction.lower()

    def test_generate_prediction_bearish(self, analyzer):
        """Test prediction for bearish market"""
        overview = GlobalSentimentOverview(
            overall_score=-0.5,
            global_fear_greed=25.0,
        )
        prediction = analyzer._generate_global_prediction(overview)
        assert "risk-off" in prediction.lower() or "headwinds" in prediction.lower()

    def test_generate_prediction_extreme_greed(self, analyzer):
        """Test prediction for extreme greed"""
        overview = GlobalSentimentOverview(
            overall_score=0.3,
            global_fear_greed=80.0,
        )
        prediction = analyzer._generate_global_prediction(overview)
        assert "greed" in prediction.lower() or "caution" in prediction.lower()

    def test_generate_prediction_extreme_fear(self, analyzer):
        """Test prediction for extreme fear"""
        overview = GlobalSentimentOverview(
            overall_score=-0.2,
            global_fear_greed=15.0,
        )
        prediction = analyzer._generate_global_prediction(overview)
        assert "fear" in prediction.lower()

    def test_get_market_summary(self, analyzer, mock_news_source, sample_news_list):
        """Test get_market_summary method"""
        mock_news_source.fetch_all_news.return_value = sample_news_list
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer.get_market_summary()
        assert isinstance(result, dict)
        assert "global_sentiment" in result
        assert "regional_breakdown" in result
        assert "major_indices" in result

    def test_get_market_summary_keys(self, analyzer, mock_news_source, sample_news_list):
        """Test all required keys in market summary"""
        mock_news_source.fetch_all_news.return_value = sample_news_list
        mock_news_source.fetch_global_market_news.return_value = sample_news_list

        result = analyzer.get_market_summary()
        required_keys = [
            "global_sentiment", "regional_breakdown", "major_indices",
            "currencies", "commodities", "geopolitical_risks",
            "prediction", "analyzed_at"
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"


class TestMarketConfigurations:
    """Test market configuration constants"""

    def test_indian_indices_defined(self):
        """Test Indian indices are defined"""
        assert "NIFTY50" in INDIAN_INDICES
        assert "SENSEX" in INDIAN_INDICES
        assert "BANKNIFTY" in INDIAN_INDICES

    def test_indian_sectors_defined(self):
        """Test Indian sectors are defined"""
        expected_sectors = ["banking", "it", "auto", "pharma", "fmcg", "energy"]
        for sector in expected_sectors:
            assert sector in INDIAN_SECTORS
            assert len(INDIAN_SECTORS[sector]) > 0

    def test_global_indices_defined(self):
        """Test global indices are defined"""
        assert "US" in GLOBAL_INDICES
        assert "EUROPE" in GLOBAL_INDICES
        assert "ASIA" in GLOBAL_INDICES

    def test_us_indices(self):
        """Test US indices configuration"""
        us_indices = GLOBAL_INDICES["US"]
        assert "S&P500" in us_indices or "DOW" in us_indices

    def test_europe_indices(self):
        """Test European indices configuration"""
        eu_indices = GLOBAL_INDICES["EUROPE"]
        assert "FTSE100" in eu_indices or "DAX" in eu_indices

    def test_asia_indices(self):
        """Test Asian indices configuration"""
        asia_indices = GLOBAL_INDICES["ASIA"]
        assert "NIKKEI225" in asia_indices or "HANGSENG" in asia_indices


class TestMarketSentimentEdgeCases:
    """Test edge cases for market sentiment analysis"""

    @pytest.fixture
    def indian_analyzer(self, mock_news_source):
        return IndianMarketSentiment(news_source=mock_news_source)

    @pytest.fixture
    def global_analyzer(self, mock_news_source):
        return GlobalMarketSentiment(news_source=mock_news_source)

    def test_analyze_with_single_news_item(self, indian_analyzer, mock_news_source):
        """Test analysis with only one news item"""
        single_news = [
            NewsItem(
                title="Market update",
                source="Test",
                published_at=datetime.now(),
            )
        ]
        mock_news_source.fetch_indian_market_news.return_value = single_news

        result = indian_analyzer.analyze()
        assert isinstance(result, MarketSentiment)

    def test_analyze_with_old_news(self, indian_analyzer, mock_news_source):
        """Test analysis with old news"""
        old_news = [
            NewsItem(
                title="Old market update",
                source="Test",
                published_at=datetime.now() - timedelta(days=30),
            )
        ]
        mock_news_source.fetch_indian_market_news.return_value = old_news

        result = indian_analyzer.analyze()
        assert isinstance(result, MarketSentiment)

    def test_global_analyze_handles_region_error(self, global_analyzer, mock_news_source):
        """Test global analyze handles region analysis errors"""
        mock_news_source.fetch_all_news.side_effect = Exception("Network error")
        mock_news_source.fetch_global_market_news.return_value = []

        # Should not raise, should return partial results
        result = global_analyzer.analyze()
        assert isinstance(result, GlobalSentimentOverview)

    def test_market_sentiment_with_extreme_scores(self, indian_analyzer, mock_news_source):
        """Test market sentiment calculation with extreme news"""
        extreme_bullish = NewsItem(
            title="Markets skyrocket on breakthrough news, surge rally",
            source="Test",
            published_at=datetime.now(),
            content="Unprecedented gains, record highs, massive rally",
        )
        mock_news_source.fetch_indian_market_news.return_value = [extreme_bullish]

        result = indian_analyzer.analyze()
        assert result.overall_score > 0
        assert -1.0 <= result.overall_score <= 1.0
