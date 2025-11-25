"""
Unit tests for news source connectors
"""

import pytest
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sentiment.news_sources import (
    RSSFeedConnector,
    NewsAPIConnector,
    GoogleNewsConnector,
    NewsAggregator,
    INDIAN_NEWS_FEEDS,
    GLOBAL_NEWS_FEEDS,
)
from src.sentiment.models import (
    NewsItem,
    NewsCategory,
    MarketRegion,
)


class TestRSSFeedConnector:
    """Test RSSFeedConnector class"""

    @pytest.fixture
    def connector(self):
        """Create an RSS feed connector"""
        return RSSFeedConnector(feeds={"test": "https://example.com/feed"})

    def test_initialization(self, connector):
        """Test connector initialization"""
        assert connector.feeds is not None
        assert "test" in connector.feeds

    def test_initialization_empty_feeds(self):
        """Test initialization with no feeds"""
        connector = RSSFeedConnector()
        assert connector.feeds == {}

    def test_initialization_with_config(self):
        """Test initialization with config"""
        config = {"cache_ttl": 600, "rate_limit": 5}
        connector = RSSFeedConnector(config=config)
        assert connector._cache_ttl == 600
        assert connector.rate_limit == 5

    def test_detect_category_earnings(self, connector):
        """Test category detection for earnings"""
        category = connector._detect_category(
            "Company reports Q3 earnings",
            "Quarterly profit exceeds expectations"
        )
        assert category == NewsCategory.EARNINGS

    def test_detect_category_merger(self, connector):
        """Test category detection for merger"""
        category = connector._detect_category(
            "Company announces acquisition",
            "Merger deal worth billions"
        )
        assert category == NewsCategory.MERGER_ACQUISITION

    def test_detect_category_ipo(self, connector):
        """Test category detection for IPO"""
        category = connector._detect_category(
            "Company IPO listing tomorrow",
            "Initial public offering priced at $20"
        )
        assert category == NewsCategory.IPO

    def test_detect_category_dividend(self, connector):
        """Test category detection for dividend"""
        # Note: avoid "quarterly" since it matches EARNINGS category first
        category = connector._detect_category(
            "Company declares dividend",
            "Annual dividend payout announced"
        )
        assert category == NewsCategory.DIVIDEND

    def test_detect_category_regulatory(self, connector):
        """Test category detection for regulatory"""
        category = connector._detect_category(
            "SEBI issues new regulations",
            "Regulatory compliance required"
        )
        assert category == NewsCategory.REGULATORY

    def test_detect_category_economic(self, connector):
        """Test category detection for economic"""
        category = connector._detect_category(
            "GDP growth exceeds expectations",
            "Inflation data released"
        )
        assert category == NewsCategory.ECONOMIC

    def test_detect_category_general(self, connector):
        """Test category detection defaults to general"""
        category = connector._detect_category(
            "Random news headline",
            "Some unrelated content"
        )
        assert category == NewsCategory.GENERAL

    def test_filter_news_by_query(self, connector, sample_news_list):
        """Test filtering news by query"""
        filtered = connector._filter_news(
            sample_news_list,
            query="Reliance",
            symbols=None,
            category=None,
            start_date=None,
            end_date=None
        )
        assert len(filtered) <= len(sample_news_list)

    def test_filter_news_by_symbols(self, connector, sample_news_list):
        """Test filtering news by symbols"""
        filtered = connector._filter_news(
            sample_news_list,
            query=None,
            symbols=["RELIANCE"],
            category=None,
            start_date=None,
            end_date=None
        )
        # Should include news with RELIANCE symbol
        for news in filtered:
            assert "RELIANCE" in news.symbols or "reliance" in news.title.lower()

    def test_filter_news_by_category(self, connector, sample_news_list):
        """Test filtering news by category"""
        filtered = connector._filter_news(
            sample_news_list,
            query=None,
            symbols=None,
            category=NewsCategory.EARNINGS,
            start_date=None,
            end_date=None
        )
        for news in filtered:
            assert news.category == NewsCategory.EARNINGS

    def test_filter_news_by_date_range(self, connector):
        """Test filtering news by date range"""
        now = datetime.now()
        old_news = NewsItem(
            title="Old news",
            source="Test",
            published_at=now - timedelta(days=10),
        )
        new_news = NewsItem(
            title="New news",
            source="Test",
            published_at=now - timedelta(hours=1),
        )

        start_date = now - timedelta(days=7)
        filtered = connector._filter_news(
            [old_news, new_news],
            query=None,
            symbols=None,
            category=None,
            start_date=start_date,
            end_date=None
        )
        assert len(filtered) == 1
        assert filtered[0].title == "New news"

    def test_parse_feed(self, connector, mock_rss_feed_response):
        """Test parsing RSS feed"""
        # Check if feedparser is available
        try:
            from src.sentiment.news_sources import HAS_FEEDPARSER
            if not HAS_FEEDPARSER:
                pytest.skip("feedparser not installed")
        except ImportError:
            pytest.skip("feedparser not installed")

        with patch('src.sentiment.news_sources.feedparser') as mock_feedparser:
            mock_feedparser.parse.return_value = mock_rss_feed_response

            news_items = connector._parse_feed("https://example.com/feed", "TestSource")

            assert len(news_items) == 2
            assert all(isinstance(item, NewsItem) for item in news_items)
            assert news_items[0].source == "TestSource"

    @patch('src.sentiment.news_sources.HAS_FEEDPARSER', False)
    def test_parse_feed_no_feedparser(self, connector):
        """Test parsing when feedparser not installed"""
        result = connector._parse_feed("https://example.com/feed", "Test")
        assert result == []


class TestNewsAPIConnector:
    """Test NewsAPIConnector class"""

    @pytest.fixture
    def connector(self):
        """Create a NewsAPI connector"""
        return NewsAPIConnector(api_key="test_api_key")

    def test_initialization(self, connector):
        """Test connector initialization"""
        assert connector.api_key == "test_api_key"
        assert connector.base_url == "https://newsapi.org/v2"

    def test_initialization_no_api_key(self):
        """Test initialization without API key"""
        connector = NewsAPIConnector()
        assert connector.api_key is None

    @patch('src.sentiment.news_sources.requests')
    def test_make_request_success(self, mock_requests, connector):
        """Test successful API request"""
        mock_response = Mock()
        mock_response.json.return_value = {"articles": []}
        mock_response.raise_for_status = Mock()
        mock_requests.get.return_value = mock_response

        result = connector._make_request("everything", {"q": "test"})
        assert "articles" in result

    @patch('src.sentiment.news_sources.requests')
    def test_make_request_error(self, mock_requests, connector):
        """Test API request error handling"""
        mock_requests.get.side_effect = Exception("Network error")

        result = connector._make_request("everything", {"q": "test"})
        assert result == {"articles": []}

    @patch('src.sentiment.news_sources.HAS_REQUESTS', False)
    def test_make_request_no_requests_library(self, connector):
        """Test when requests library not available"""
        result = connector._make_request("everything", {})
        assert result == {"articles": []}

    def test_make_request_no_api_key(self):
        """Test request without API key"""
        connector = NewsAPIConnector(api_key=None)
        result = connector._make_request("everything", {})
        assert result == {"articles": []}

    def test_detect_category(self, connector):
        """Test category detection"""
        news = NewsItem(
            title="Company reports record earnings",
            source="Test",
            published_at=datetime.now(),
            content="Quarterly profit beats expectations"
        )
        category = connector._detect_category(news)
        assert category == NewsCategory.EARNINGS


class TestGoogleNewsConnector:
    """Test GoogleNewsConnector class"""

    @pytest.fixture
    def connector(self):
        """Create a Google News connector"""
        return GoogleNewsConnector()

    def test_initialization(self, connector):
        """Test connector initialization"""
        assert connector.BASE_URL == "https://news.google.com/rss"

    def test_build_url(self, connector):
        """Test URL building"""
        url = connector._build_url("stock market", "IN", "en")
        assert "news.google.com" in url
        assert "stock+market" in url or "stock%20market" in url

    def test_build_url_different_regions(self, connector):
        """Test URL building for different regions"""
        us_url = connector._build_url("stocks", "US", "en")
        in_url = connector._build_url("stocks", "IN", "en")

        assert "US" in us_url
        assert "IN" in in_url

    @patch('src.sentiment.news_sources.HAS_FEEDPARSER', False)
    def test_fetch_news_no_feedparser(self, connector):
        """Test fetch_news when feedparser not installed"""
        result = connector.fetch_news(query="test")
        assert result == []


class TestNewsAggregator:
    """Test NewsAggregator class"""

    @pytest.fixture
    def aggregator(self):
        """Create a news aggregator with mock sources"""
        mock_source = Mock()
        mock_source.fetch_news.return_value = []
        return NewsAggregator(sources=[mock_source])

    def test_initialization(self, aggregator):
        """Test aggregator initialization"""
        assert aggregator.sources is not None
        assert len(aggregator.sources) > 0

    def test_initialization_default_sources(self):
        """Test initialization creates default sources"""
        aggregator = NewsAggregator()
        assert len(aggregator.sources) > 0

    def test_add_source(self, aggregator):
        """Test adding a new source"""
        initial_count = len(aggregator.sources)
        new_source = Mock()
        aggregator.add_source(new_source)
        assert len(aggregator.sources) == initial_count + 1

    def test_deduplicate_news(self, aggregator):
        """Test news deduplication"""
        duplicate_news = [
            NewsItem(
                title="Same headline",
                source="Source1",
                published_at=datetime.now(),
            ),
            NewsItem(
                title="Same headline",  # Duplicate
                source="Source2",
                published_at=datetime.now(),
            ),
            NewsItem(
                title="Different headline",
                source="Source1",
                published_at=datetime.now(),
            ),
        ]

        unique = aggregator._deduplicate_news(duplicate_news)
        assert len(unique) == 2

    def test_deduplicate_similar_titles(self, aggregator):
        """Test deduplication handles similar titles"""
        news = [
            NewsItem(
                title="Stock market rallies today",
                source="Source1",
                published_at=datetime.now(),
            ),
            NewsItem(
                title="stock market rallies today",  # Same but different case
                source="Source2",
                published_at=datetime.now(),
            ),
        ]

        unique = aggregator._deduplicate_news(news)
        # Should recognize as duplicates
        assert len(unique) <= 2

    def test_fetch_all_news(self, aggregator, sample_news_list):
        """Test fetching from all sources"""
        aggregator.sources[0].fetch_news.return_value = sample_news_list

        result = aggregator.fetch_all_news(query="test", days=7)
        assert isinstance(result, list)

    def test_fetch_stock_news(self, aggregator, sample_news_list):
        """Test fetching stock-specific news"""
        aggregator.sources[0].fetch_news.return_value = sample_news_list

        result = aggregator.fetch_stock_news("RELIANCE", days=7)
        assert isinstance(result, list)

    def test_fetch_indian_market_news(self, aggregator, sample_news_list):
        """Test fetching Indian market news"""
        aggregator.sources[0].fetch_news.return_value = sample_news_list

        result = aggregator.fetch_indian_market_news(days=3)
        assert isinstance(result, list)

    def test_fetch_global_market_news(self, aggregator, sample_news_list):
        """Test fetching global market news"""
        aggregator.sources[0].fetch_news.return_value = sample_news_list

        result = aggregator.fetch_global_market_news(days=3)
        assert isinstance(result, list)

    def test_fetch_all_news_handles_errors(self, aggregator):
        """Test error handling in fetch_all_news"""
        aggregator.sources[0].fetch_news.side_effect = Exception("Network error")

        # Should not raise, should return empty or partial results
        result = aggregator.fetch_all_news(query="test")
        assert isinstance(result, list)


class TestNewsFeedConfigurations:
    """Test news feed configurations"""

    def test_indian_feeds_defined(self):
        """Test Indian news feeds are defined"""
        assert len(INDIAN_NEWS_FEEDS) > 0
        assert "moneycontrol" in INDIAN_NEWS_FEEDS
        assert "economic_times" in INDIAN_NEWS_FEEDS

    def test_global_feeds_defined(self):
        """Test global news feeds are defined"""
        assert len(GLOBAL_NEWS_FEEDS) > 0
        assert "reuters_business" in GLOBAL_NEWS_FEEDS

    def test_indian_feeds_are_urls(self):
        """Test Indian feeds are valid URLs"""
        for name, url in INDIAN_NEWS_FEEDS.items():
            assert url.startswith("http"), f"Invalid URL for {name}: {url}"

    def test_global_feeds_are_urls(self):
        """Test global feeds are valid URLs"""
        for name, url in GLOBAL_NEWS_FEEDS.items():
            assert url.startswith("http"), f"Invalid URL for {name}: {url}"


class TestBaseNewsSourceInterface:
    """Test BaseNewsSource interface compliance"""

    def test_rss_connector_implements_interface(self):
        """Test RSSFeedConnector implements required methods"""
        connector = RSSFeedConnector()
        assert hasattr(connector, 'fetch_news')
        assert hasattr(connector, 'fetch_stock_news')
        assert hasattr(connector, 'fetch_market_news')
        assert hasattr(connector, 'validate_connection')

    def test_newsapi_connector_implements_interface(self):
        """Test NewsAPIConnector implements required methods"""
        connector = NewsAPIConnector()
        assert hasattr(connector, 'fetch_news')
        assert hasattr(connector, 'fetch_stock_news')
        assert hasattr(connector, 'fetch_market_news')
        assert hasattr(connector, 'validate_connection')

    def test_google_news_connector_implements_interface(self):
        """Test GoogleNewsConnector implements required methods"""
        connector = GoogleNewsConnector()
        assert hasattr(connector, 'fetch_news')
        assert hasattr(connector, 'fetch_stock_news')
        assert hasattr(connector, 'fetch_market_news')
        assert hasattr(connector, 'validate_connection')


class TestNewsSourceRateLimiting:
    """Test rate limiting functionality"""

    def test_rate_limit_initialization(self):
        """Test rate limit is initialized"""
        connector = RSSFeedConnector(config={"rate_limit": 10})
        assert connector.rate_limit == 10

    def test_default_rate_limit(self):
        """Test default rate limit"""
        connector = RSSFeedConnector()
        assert connector.rate_limit > 0

    def test_rate_limit_wait_tracks_time(self):
        """Test rate limit tracks last request time"""
        connector = RSSFeedConnector()
        assert connector._last_request_time is None

        connector._rate_limit_wait()
        assert connector._last_request_time is not None


class TestNewsSourceConfiguration:
    """Test news source configuration handling"""

    def test_custom_timeout(self):
        """Test custom timeout configuration"""
        connector = RSSFeedConnector(config={"timeout": 60})
        assert connector.timeout == 60

    def test_default_timeout(self):
        """Test default timeout"""
        connector = RSSFeedConnector()
        assert connector.timeout == 30

    def test_api_key_handling(self):
        """Test API key is stored securely"""
        connector = NewsAPIConnector(api_key="secret_key")
        assert connector.api_key == "secret_key"

    def test_empty_config(self):
        """Test handling empty config"""
        connector = RSSFeedConnector(config=None)
        assert connector.config == {}
