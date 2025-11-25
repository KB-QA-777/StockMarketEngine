"""
News source connectors for fetching financial news and announcements
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from urllib.parse import quote_plus
import hashlib
import re

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

from src.sentiment.base import BaseNewsSource
from src.sentiment.models import NewsItem, NewsCategory, MarketRegion

logger = logging.getLogger(__name__)


# Indian market RSS feeds and news sources
INDIAN_NEWS_FEEDS = {
    "moneycontrol": "https://www.moneycontrol.com/rss/latestnews.xml",
    "economic_times": "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
    "business_standard": "https://www.business-standard.com/rss/markets-106.rss",
    "livemint": "https://www.livemint.com/rss/markets",
    "ndtv_profit": "https://feeds.feedburner.com/ndtvprofit-latest",
    "hindu_business": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
}

# Global market RSS feeds
GLOBAL_NEWS_FEEDS = {
    "reuters_business": "https://feeds.reuters.com/reuters/businessNews",
    "cnbc": "https://www.cnbc.com/id/100003114/device/rss/rss.html",
    "bloomberg": "https://feeds.bloomberg.com/markets/news.rss",
    "financial_times": "https://www.ft.com/markets?format=rss",
    "marketwatch": "https://feeds.marketwatch.com/marketwatch/topstories/",
    "yahoo_finance": "https://finance.yahoo.com/news/rssindex",
    "wsj_markets": "https://feeds.a.dj.com/rss/RSSMarketsMain.xml",
}

# Regional feeds
ASIA_PACIFIC_FEEDS = {
    "nikkei_asia": "https://asia.nikkei.com/rss/feed/nar",
    "scmp_business": "https://www.scmp.com/rss/91/feed",
    "straits_times": "https://www.straitstimes.com/news/business/rss.xml",
}

EUROPE_FEEDS = {
    "ft_europe": "https://www.ft.com/europe?format=rss",
    "reuters_europe": "https://feeds.reuters.com/reuters/UKBusinessNews",
}


class RSSFeedConnector(BaseNewsSource):
    """Connector for RSS news feeds"""

    def __init__(
        self,
        feeds: Optional[Dict[str, str]] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize RSS feed connector

        Args:
            feeds: Dictionary of feed_name -> feed_url
            config: Additional configuration
        """
        super().__init__(config=config)
        self.feeds = feeds or {}
        self._cache = {}
        self._cache_ttl = config.get('cache_ttl', 300) if config else 300  # 5 minutes

    def _parse_feed(self, url: str, source_name: str) -> List[NewsItem]:
        """Parse a single RSS feed"""
        if not HAS_FEEDPARSER:
            logger.warning("feedparser not installed. Install with: pip install feedparser")
            return []

        try:
            self._rate_limit_wait()
            feed = feedparser.parse(url)
            news_items = []

            for entry in feed.entries:
                try:
                    # Parse published date
                    published = None
                    if hasattr(entry, 'published_parsed') and entry.published_parsed:
                        published = datetime(*entry.published_parsed[:6])
                    elif hasattr(entry, 'updated_parsed') and entry.updated_parsed:
                        published = datetime(*entry.updated_parsed[:6])
                    else:
                        published = datetime.now()

                    # Extract content
                    content = None
                    if hasattr(entry, 'content') and entry.content:
                        content = entry.content[0].get('value', '')
                    elif hasattr(entry, 'description'):
                        content = entry.description

                    # Clean HTML tags from content
                    if content:
                        content = re.sub(r'<[^>]+>', '', content)

                    # Extract summary
                    summary = entry.get('summary', '')
                    if summary:
                        summary = re.sub(r'<[^>]+>', '', summary)

                    # Detect category from title/content
                    category = self._detect_category(entry.title, content or '')

                    news_item = NewsItem(
                        title=entry.title,
                        source=source_name,
                        published_at=published,
                        url=entry.get('link', ''),
                        content=content,
                        summary=summary[:500] if summary else None,
                        author=entry.get('author', None),
                        category=category,
                        metadata={'feed_url': url}
                    )
                    news_items.append(news_item)

                except Exception as e:
                    logger.debug(f"Error parsing feed entry: {e}")
                    continue

            return news_items

        except Exception as e:
            logger.error(f"Error fetching RSS feed {url}: {e}")
            return []

    def _detect_category(self, title: str, content: str) -> NewsCategory:
        """Detect news category from title and content"""
        text = (title + " " + content).lower()

        category_keywords = {
            NewsCategory.EARNINGS: ['earnings', 'profit', 'revenue', 'quarterly', 'results', 'eps'],
            NewsCategory.MERGER_ACQUISITION: ['merger', 'acquisition', 'acquire', 'takeover', 'buyout', 'deal'],
            NewsCategory.IPO: ['ipo', 'initial public offering', 'listing', 'debut'],
            NewsCategory.DIVIDEND: ['dividend', 'payout', 'distribution'],
            NewsCategory.ANALYST_RATING: ['upgrade', 'downgrade', 'rating', 'target price', 'analyst'],
            NewsCategory.REGULATORY: ['regulatory', 'regulation', 'sec', 'sebi', 'rbi', 'compliance'],
            NewsCategory.MANAGEMENT_CHANGE: ['ceo', 'cfo', 'appointed', 'resign', 'management', 'board'],
            NewsCategory.ECONOMIC: ['gdp', 'inflation', 'interest rate', 'fed', 'central bank', 'economic'],
            NewsCategory.POLITICAL: ['election', 'government', 'policy', 'political', 'minister'],
            NewsCategory.COMMODITY: ['oil', 'gold', 'commodity', 'crude', 'metal'],
            NewsCategory.CURRENCY: ['forex', 'currency', 'rupee', 'dollar', 'exchange rate'],
            NewsCategory.CRYPTO: ['bitcoin', 'crypto', 'blockchain', 'ethereum'],
        }

        for category, keywords in category_keywords.items():
            if any(kw in text for kw in keywords):
                return category

        return NewsCategory.GENERAL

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
        """Fetch news from configured RSS feeds"""
        all_news = []

        for name, url in self.feeds.items():
            news = self._parse_feed(url, name)
            all_news.extend(news)

        # Apply filters
        filtered_news = self._filter_news(
            all_news, query, symbols, category, start_date, end_date
        )

        # Sort by date (newest first)
        filtered_news.sort(key=lambda x: x.published_at, reverse=True)

        return filtered_news[:limit]

    def _filter_news(
        self,
        news: List[NewsItem],
        query: Optional[str],
        symbols: Optional[List[str]],
        category: Optional[NewsCategory],
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> List[NewsItem]:
        """Filter news items based on criteria"""
        filtered = news

        if query:
            query_lower = query.lower()
            filtered = [
                n for n in filtered
                if query_lower in n.title.lower() or
                (n.content and query_lower in n.content.lower())
            ]

        if symbols:
            symbols_lower = [s.lower() for s in symbols]
            filtered = [
                n for n in filtered
                if any(s in n.title.lower() for s in symbols_lower) or
                any(s in (n.content or '').lower() for s in symbols_lower)
            ]

        if category:
            filtered = [n for n in filtered if n.category == category]

        if start_date:
            filtered = [n for n in filtered if n.published_at >= start_date]

        if end_date:
            filtered = [n for n in filtered if n.published_at <= end_date]

        return filtered

    def fetch_stock_news(
        self,
        symbol: str,
        days: int = 7,
        limit: int = 20
    ) -> List[NewsItem]:
        """Fetch news for a specific stock"""
        start_date = datetime.now() - timedelta(days=days)
        return self.fetch_news(
            query=symbol,
            symbols=[symbol],
            start_date=start_date,
            limit=limit
        )

    def fetch_market_news(
        self,
        region: MarketRegion = MarketRegion.GLOBAL,
        categories: Optional[List[NewsCategory]] = None,
        limit: int = 50
    ) -> List[NewsItem]:
        """Fetch general market news"""
        news = self.fetch_news(limit=limit * 2)

        if categories:
            news = [n for n in news if n.category in categories]

        return news[:limit]


class NewsAPIConnector(BaseNewsSource):
    """Connector for NewsAPI.org"""

    BASE_URL = "https://newsapi.org/v2"

    def __init__(
        self,
        api_key: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize NewsAPI connector

        Args:
            api_key: NewsAPI API key
            config: Additional configuration
        """
        super().__init__(api_key=api_key, config=config)
        self.base_url = self.BASE_URL

    def _make_request(self, endpoint: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Make API request"""
        if not HAS_REQUESTS:
            logger.warning("requests not installed")
            return {"articles": []}

        if not self.api_key:
            logger.warning("NewsAPI key not configured")
            return {"articles": []}

        params['apiKey'] = self.api_key
        url = f"{self.base_url}/{endpoint}"

        try:
            self._rate_limit_wait()
            response = requests.get(url, params=params, timeout=self.timeout)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"NewsAPI request failed: {e}")
            return {"articles": []}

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
        """Fetch news from NewsAPI"""
        params = {
            "language": "en",
            "pageSize": min(limit, 100),
            "sortBy": "publishedAt"
        }

        # Build query
        search_terms = []
        if query:
            search_terms.append(query)
        if symbols:
            search_terms.extend(symbols)

        if search_terms:
            params['q'] = " OR ".join(search_terms)
        else:
            params['q'] = "stock market OR finance OR business"

        if start_date:
            params['from'] = start_date.strftime("%Y-%m-%d")
        if end_date:
            params['to'] = end_date.strftime("%Y-%m-%d")

        response = self._make_request("everything", params)
        articles = response.get("articles", [])

        news_items = []
        for article in articles:
            try:
                published_at = datetime.fromisoformat(
                    article['publishedAt'].replace('Z', '+00:00')
                )
            except:
                published_at = datetime.now()

            news_item = NewsItem(
                title=article.get('title', ''),
                source=article.get('source', {}).get('name', 'NewsAPI'),
                published_at=published_at,
                url=article.get('url', ''),
                content=article.get('content', ''),
                summary=article.get('description', ''),
                author=article.get('author', ''),
                image_url=article.get('urlToImage', ''),
                region=region or MarketRegion.GLOBAL,
            )

            # Detect category
            news_item.category = self._detect_category(news_item)
            news_items.append(news_item)

        return news_items

    def _detect_category(self, news: NewsItem) -> NewsCategory:
        """Detect category from news content"""
        text = (news.title + " " + (news.content or '')).lower()

        if any(kw in text for kw in ['earnings', 'profit', 'revenue', 'quarterly']):
            return NewsCategory.EARNINGS
        elif any(kw in text for kw in ['merger', 'acquisition', 'acquire']):
            return NewsCategory.MERGER_ACQUISITION
        elif any(kw in text for kw in ['ipo', 'listing']):
            return NewsCategory.IPO
        elif any(kw in text for kw in ['fed', 'interest rate', 'inflation', 'gdp']):
            return NewsCategory.ECONOMIC

        return NewsCategory.GENERAL

    def fetch_stock_news(
        self,
        symbol: str,
        days: int = 7,
        limit: int = 20
    ) -> List[NewsItem]:
        """Fetch news for a specific stock"""
        start_date = datetime.now() - timedelta(days=days)
        return self.fetch_news(
            query=symbol,
            start_date=start_date,
            limit=limit
        )

    def fetch_market_news(
        self,
        region: MarketRegion = MarketRegion.GLOBAL,
        categories: Optional[List[NewsCategory]] = None,
        limit: int = 50
    ) -> List[NewsItem]:
        """Fetch general market news"""
        region_queries = {
            MarketRegion.INDIA: "indian stock market OR nse OR bse OR sensex OR nifty",
            MarketRegion.USA: "wall street OR nasdaq OR dow jones OR s&p 500",
            MarketRegion.EUROPE: "european stocks OR ftse OR dax OR cac",
            MarketRegion.ASIA_PACIFIC: "asian markets OR hang seng OR nikkei",
            MarketRegion.CHINA: "chinese stocks OR shanghai OR hang seng",
            MarketRegion.GLOBAL: "global markets OR world stocks",
        }

        query = region_queries.get(region, "stock market")
        return self.fetch_news(query=query, region=region, limit=limit)


class GoogleNewsConnector(BaseNewsSource):
    """Connector for Google News RSS feeds"""

    BASE_URL = "https://news.google.com/rss"

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """Initialize Google News connector"""
        super().__init__(config=config)

    def _build_url(self, query: str, region: str = "IN", language: str = "en") -> str:
        """Build Google News RSS URL"""
        encoded_query = quote_plus(query)
        return f"{self.BASE_URL}/search?q={encoded_query}&hl={language}-{region}&gl={region}&ceid={region}:{language}"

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
        """Fetch news from Google News"""
        if not HAS_FEEDPARSER:
            logger.warning("feedparser not installed")
            return []

        # Build search query
        search_terms = []
        if query:
            search_terms.append(query)
        if symbols:
            search_terms.extend([f'"{s}" stock' for s in symbols])

        if not search_terms:
            search_terms = ["stock market news"]

        # Determine region code
        region_codes = {
            MarketRegion.INDIA: ("IN", "en"),
            MarketRegion.USA: ("US", "en"),
            MarketRegion.UK: ("GB", "en"),
            MarketRegion.GLOBAL: ("US", "en"),
        }
        region_code, lang = region_codes.get(region or MarketRegion.GLOBAL, ("US", "en"))

        all_news = []
        for term in search_terms[:3]:  # Limit to 3 queries
            url = self._build_url(term, region_code, lang)

            try:
                self._rate_limit_wait()
                feed = feedparser.parse(url)

                for entry in feed.entries[:limit]:
                    try:
                        published = datetime(*entry.published_parsed[:6]) if entry.get('published_parsed') else datetime.now()

                        # Extract actual source from title (Google News format)
                        title = entry.title
                        source = "Google News"
                        if ' - ' in title:
                            parts = title.rsplit(' - ', 1)
                            title = parts[0]
                            source = parts[1] if len(parts) > 1 else source

                        news_item = NewsItem(
                            title=title,
                            source=source,
                            published_at=published,
                            url=entry.get('link', ''),
                            summary=re.sub(r'<[^>]+>', '', entry.get('summary', '')),
                            region=region or MarketRegion.GLOBAL,
                        )
                        all_news.append(news_item)

                    except Exception as e:
                        logger.debug(f"Error parsing Google News entry: {e}")
                        continue

            except Exception as e:
                logger.error(f"Error fetching Google News: {e}")

        # Remove duplicates based on title hash
        seen = set()
        unique_news = []
        for news in all_news:
            title_hash = hashlib.md5(news.title.encode()).hexdigest()
            if title_hash not in seen:
                seen.add(title_hash)
                unique_news.append(news)

        # Apply date filters
        if start_date:
            unique_news = [n for n in unique_news if n.published_at >= start_date]
        if end_date:
            unique_news = [n for n in unique_news if n.published_at <= end_date]

        unique_news.sort(key=lambda x: x.published_at, reverse=True)
        return unique_news[:limit]

    def fetch_stock_news(
        self,
        symbol: str,
        days: int = 7,
        limit: int = 20
    ) -> List[NewsItem]:
        """Fetch news for a specific stock"""
        start_date = datetime.now() - timedelta(days=days)
        return self.fetch_news(
            query=f"{symbol} stock",
            start_date=start_date,
            limit=limit
        )

    def fetch_market_news(
        self,
        region: MarketRegion = MarketRegion.GLOBAL,
        categories: Optional[List[NewsCategory]] = None,
        limit: int = 50
    ) -> List[NewsItem]:
        """Fetch general market news"""
        region_queries = {
            MarketRegion.INDIA: "indian stock market sensex nifty",
            MarketRegion.USA: "US stock market wall street",
            MarketRegion.GLOBAL: "global stock market",
        }
        query = region_queries.get(region, "stock market")
        return self.fetch_news(query=query, region=region, limit=limit)


class NewsAggregator:
    """Aggregates news from multiple sources"""

    def __init__(
        self,
        sources: Optional[List[BaseNewsSource]] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize news aggregator

        Args:
            sources: List of news sources to use
            config: Configuration options
        """
        self.config = config or {}
        self.sources = sources or self._create_default_sources()

    def _create_default_sources(self) -> List[BaseNewsSource]:
        """Create default news sources"""
        sources = []

        # Add RSS feeds for Indian markets
        indian_rss = RSSFeedConnector(feeds=INDIAN_NEWS_FEEDS)
        sources.append(indian_rss)

        # Add global RSS feeds
        global_rss = RSSFeedConnector(feeds=GLOBAL_NEWS_FEEDS)
        sources.append(global_rss)

        # Add Google News (no API key needed)
        google_news = GoogleNewsConnector()
        sources.append(google_news)

        return sources

    def add_source(self, source: BaseNewsSource):
        """Add a news source"""
        self.sources.append(source)

    def fetch_all_news(
        self,
        query: Optional[str] = None,
        symbols: Optional[List[str]] = None,
        region: Optional[MarketRegion] = None,
        days: int = 7,
        limit: int = 100
    ) -> List[NewsItem]:
        """
        Fetch news from all sources

        Args:
            query: Search query
            symbols: Stock symbols to filter
            region: Market region
            days: Number of days to look back
            limit: Maximum articles to return

        Returns:
            Aggregated list of news items
        """
        start_date = datetime.now() - timedelta(days=days)
        all_news = []

        for source in self.sources:
            try:
                news = source.fetch_news(
                    query=query,
                    symbols=symbols,
                    region=region,
                    start_date=start_date,
                    limit=limit // len(self.sources) + 10
                )
                all_news.extend(news)
            except Exception as e:
                logger.error(f"Error fetching from {source.__class__.__name__}: {e}")
                continue

        # Remove duplicates
        all_news = self._deduplicate_news(all_news)

        # Sort by date
        all_news.sort(key=lambda x: x.published_at, reverse=True)

        return all_news[:limit]

    def fetch_stock_news(
        self,
        symbol: str,
        days: int = 7,
        limit: int = 30
    ) -> List[NewsItem]:
        """Fetch news for a specific stock from all sources"""
        return self.fetch_all_news(
            query=symbol,
            symbols=[symbol],
            days=days,
            limit=limit
        )

    def fetch_indian_market_news(
        self,
        days: int = 3,
        limit: int = 50
    ) -> List[NewsItem]:
        """Fetch Indian market specific news"""
        return self.fetch_all_news(
            query="sensex nifty indian market NSE BSE",
            region=MarketRegion.INDIA,
            days=days,
            limit=limit
        )

    def fetch_global_market_news(
        self,
        days: int = 3,
        limit: int = 50
    ) -> List[NewsItem]:
        """Fetch global market news"""
        return self.fetch_all_news(
            query="global markets stocks",
            region=MarketRegion.GLOBAL,
            days=days,
            limit=limit
        )

    def _deduplicate_news(self, news: List[NewsItem]) -> List[NewsItem]:
        """Remove duplicate news items based on title similarity"""
        seen_titles = set()
        unique_news = []

        for item in news:
            # Normalize title for comparison
            normalized = item.title.lower().strip()
            title_hash = hashlib.md5(normalized[:50].encode()).hexdigest()

            if title_hash not in seen_titles:
                seen_titles.add(title_hash)
                unique_news.append(item)

        return unique_news
