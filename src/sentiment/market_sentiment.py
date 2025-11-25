"""
Market-level sentiment analysis for Indian and Global markets
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from dataclasses import dataclass

from src.sentiment.base import BaseSentimentAnalyzer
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
from src.sentiment.analyzer import SentimentAnalyzer, FinancialSentimentEngine

logger = logging.getLogger(__name__)


# Indian market indices and major stocks
INDIAN_INDICES = {
    "NIFTY50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANKNIFTY": "^NSEBANK",
    "NIFTYIT": "^CNXIT",
}

INDIAN_SECTORS = {
    "banking": ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK"],
    "it": ["TCS", "INFY", "WIPRO", "HCLTECH", "TECHM"],
    "auto": ["TATAMOTORS", "MARUTI", "M&M", "BAJAJ-AUTO", "HEROMOTOCO"],
    "pharma": ["SUNPHARMA", "DRREDDY", "CIPLA", "DIVISLAB", "BIOCON"],
    "fmcg": ["HINDUNILVR", "ITC", "NESTLEIND", "BRITANNIA", "DABUR"],
    "energy": ["RELIANCE", "ONGC", "NTPC", "POWERGRID", "ADANIENT"],
    "metals": ["TATASTEEL", "HINDALCO", "JSWSTEEL", "COALINDIA", "VEDL"],
    "realty": ["DLF", "GODREJPROP", "OBEROIRLTY", "PRESTIGE", "BRIGADE"],
}

# Global market indices
GLOBAL_INDICES = {
    "US": {
        "S&P500": "^GSPC",
        "DOW": "^DJI",
        "NASDAQ": "^IXIC",
        "RUSSELL2000": "^RUT",
    },
    "EUROPE": {
        "FTSE100": "^FTSE",
        "DAX": "^GDAXI",
        "CAC40": "^FCHI",
        "EUROSTOXX50": "^STOXX50E",
    },
    "ASIA": {
        "NIKKEI225": "^N225",
        "HANGSENG": "^HSI",
        "SHANGHAI": "000001.SS",
        "KOSPI": "^KS11",
        "ASX200": "^AXJO",
    },
}

# Economic indicators keywords
ECONOMIC_INDICATORS = {
    "india": {
        "bullish": ["rbi rate cut", "gdp growth", "fii inflow", "rupee strengthens", "inflation eases"],
        "bearish": ["rbi rate hike", "gdp slowdown", "fii outflow", "rupee weakens", "inflation rises"],
    },
    "global": {
        "bullish": ["fed pivot", "rate cut", "economic recovery", "stimulus", "bull market"],
        "bearish": ["fed hawkish", "rate hike", "recession", "inflation", "bear market", "crisis"],
    },
}


class MarketSentimentAnalyzer:
    """
    Base market sentiment analyzer with common functionality
    """

    def __init__(
        self,
        news_source=None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize market sentiment analyzer

        Args:
            news_source: News source connector
            config: Configuration options
        """
        self.config = config or {}
        self.sentiment_engine = FinancialSentimentEngine(config)

        # Lazy import to avoid circular dependency
        if news_source is None:
            from src.sentiment.news_sources import NewsAggregator
            self.news_source = NewsAggregator()
        else:
            self.news_source = news_source

        self.stock_analyzer = SentimentAnalyzer(self.news_source, config)

    def _calculate_market_breadth(
        self,
        stock_sentiments: Dict[str, StockSentiment]
    ) -> float:
        """
        Calculate market breadth (% of stocks with positive sentiment)

        Args:
            stock_sentiments: Dictionary of stock sentiments

        Returns:
            Market breadth percentage
        """
        if not stock_sentiments:
            return 50.0

        positive_count = sum(
            1 for s in stock_sentiments.values()
            if s.overall_score > 0.1
        )
        return (positive_count / len(stock_sentiments)) * 100

    def _analyze_sector_sentiment(
        self,
        sectors: Dict[str, List[str]],
        region: MarketRegion
    ) -> Dict[str, float]:
        """
        Analyze sentiment by sector

        Args:
            sectors: Dictionary of sector -> stock symbols
            region: Market region

        Returns:
            Dictionary of sector -> sentiment score
        """
        sector_sentiments = {}

        for sector, symbols in sectors.items():
            try:
                # Sample 2-3 stocks per sector for efficiency
                sample_symbols = symbols[:3]
                scores = []

                for symbol in sample_symbols:
                    try:
                        sentiment = self.stock_analyzer.analyze_stock(symbol)
                        scores.append(sentiment.overall_score)
                    except Exception:
                        continue

                if scores:
                    sector_sentiments[sector] = sum(scores) / len(scores)
                else:
                    sector_sentiments[sector] = 0.0

            except Exception as e:
                logger.debug(f"Error analyzing sector {sector}: {e}")
                sector_sentiments[sector] = 0.0

        return sector_sentiments

    def _extract_global_factors(
        self,
        news_items: List[NewsItem]
    ) -> List[str]:
        """
        Extract key global factors from news

        Args:
            news_items: List of news items

        Returns:
            List of key global factors
        """
        factors = []

        factor_keywords = {
            "Fed policy change": ["fed", "federal reserve", "powell", "fomc"],
            "Geopolitical tensions": ["war", "conflict", "sanctions", "geopolitical"],
            "Economic data": ["gdp", "employment", "jobs", "inflation data"],
            "Oil price movement": ["oil", "crude", "opec", "energy"],
            "Currency volatility": ["dollar", "forex", "currency", "exchange rate"],
            "China concerns": ["china", "chinese", "beijing", "xi jinping"],
            "Banking concerns": ["bank", "banking crisis", "credit"],
            "Tech sector": ["tech", "artificial intelligence", "ai", "semiconductor"],
        }

        combined_text = " ".join([n.title + " " + (n.content or "") for n in news_items]).lower()

        for factor, keywords in factor_keywords.items():
            if any(kw in combined_text for kw in keywords):
                factors.append(factor)

        return factors[:5]  # Top 5 factors


class IndianMarketSentiment(MarketSentimentAnalyzer):
    """
    Specialized sentiment analyzer for Indian stock markets (NSE/BSE)
    """

    def __init__(
        self,
        news_source=None,
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize Indian market sentiment analyzer"""
        super().__init__(news_source, config)

    def analyze(
        self,
        include_sectors: bool = True,
        include_top_stocks: bool = True
    ) -> MarketSentiment:
        """
        Analyze overall Indian market sentiment

        Args:
            include_sectors: Whether to include sector analysis
            include_top_stocks: Whether to include top gainers/losers

        Returns:
            MarketSentiment object for Indian markets
        """
        # Fetch Indian market news
        news_items = self.news_source.fetch_indian_market_news(days=3, limit=50)

        market_sentiment = MarketSentiment(
            region=MarketRegion.INDIA,
            name="Indian Stock Market (NSE/BSE)",
            key_news=news_items[:10]
        )

        # Analyze news sentiment
        sentiment_scores = []
        for news in news_items:
            score = self.sentiment_engine.analyze(news.get_text_for_analysis())
            sentiment_scores.append(score)

            # Check for Indian-specific economic indicators
            text_lower = (news.title + " " + (news.content or "")).lower()
            for keyword in ECONOMIC_INDICATORS["india"]["bullish"]:
                if keyword in text_lower:
                    market_sentiment.economic_indicators[keyword] = "bullish"
            for keyword in ECONOMIC_INDICATORS["india"]["bearish"]:
                if keyword in text_lower:
                    market_sentiment.economic_indicators[keyword] = "bearish"

        # Calculate overall sentiment
        if sentiment_scores:
            avg_score = sum(s.score for s in sentiment_scores) / len(sentiment_scores)
            market_sentiment.overall_score = avg_score
            market_sentiment.overall_signal = SentimentScore._score_to_signal(avg_score)
            market_sentiment.fear_greed_index = (avg_score + 1) * 50
            market_sentiment.confidence = sum(s.confidence for s in sentiment_scores) / len(sentiment_scores)

        # Analyze sector sentiments
        if include_sectors:
            market_sentiment.sector_sentiments = self._analyze_indian_sectors()

        # Determine outlook and prediction
        self._determine_outlook(market_sentiment)

        # Add trending stocks
        market_sentiment.trending_stocks = self._get_trending_indian_stocks(news_items)

        # Add global factors affecting Indian markets
        market_sentiment.global_factors = self._get_india_global_factors(news_items)

        market_sentiment.analyzed_at = datetime.now()

        return market_sentiment

    def _analyze_indian_sectors(self) -> Dict[str, float]:
        """Analyze Indian market sectors"""
        # Simplified sector analysis using news
        sector_keywords = {
            "Banking & Finance": ["bank", "niftybank", "finance", "rbi", "credit"],
            "IT & Technology": ["tcs", "infosys", "wipro", "tech", "niftyit"],
            "Auto": ["auto", "maruti", "tata motors", "bajaj", "mahindra"],
            "Pharma & Healthcare": ["pharma", "drug", "healthcare", "hospital"],
            "FMCG": ["fmcg", "consumer", "hindustan unilever", "itc"],
            "Energy & Power": ["reliance", "power", "energy", "ongc", "ntpc"],
            "Metals & Mining": ["metal", "steel", "tata steel", "mining"],
            "Real Estate": ["realty", "real estate", "dlf", "property"],
        }

        news = self.news_source.fetch_indian_market_news(days=3, limit=100)
        sector_sentiments = {}

        for sector, keywords in sector_keywords.items():
            sector_news = [
                n for n in news
                if any(kw in n.title.lower() for kw in keywords)
            ]

            if sector_news:
                scores = [
                    self.sentiment_engine.analyze(n.get_text_for_analysis()).score
                    for n in sector_news[:10]
                ]
                sector_sentiments[sector] = sum(scores) / len(scores)
            else:
                sector_sentiments[sector] = 0.0

        return sector_sentiments

    def _determine_outlook(self, sentiment: MarketSentiment):
        """Determine market outlook and prediction"""
        score = sentiment.overall_score
        fear_greed = sentiment.fear_greed_index

        if score > 0.3 and fear_greed > 60:
            sentiment.outlook = "bullish"
            sentiment.prediction = (
                "Indian markets showing strong bullish momentum. "
                "Nifty and Sensex likely to continue upward trend. "
                "FII flows and domestic sentiment remain positive."
            )
        elif score > 0.1:
            sentiment.outlook = "moderately bullish"
            sentiment.prediction = (
                "Indian markets showing cautious optimism. "
                "Expect range-bound trading with positive bias. "
                "Watch for sector rotation opportunities."
            )
        elif score < -0.3 and fear_greed < 40:
            sentiment.outlook = "bearish"
            sentiment.prediction = (
                "Indian markets under pressure. "
                "Expect volatility and potential correction. "
                "Consider defensive positioning."
            )
        elif score < -0.1:
            sentiment.outlook = "moderately bearish"
            sentiment.prediction = (
                "Indian markets facing headwinds. "
                "Profit booking likely at higher levels. "
                "Watch global cues and FII activity."
            )
        else:
            sentiment.outlook = "neutral"
            sentiment.prediction = (
                "Indian markets in consolidation phase. "
                "Expect stock-specific action. "
                "Key events: RBI policy, earnings, global cues."
            )

    def _get_trending_indian_stocks(self, news: List[NewsItem]) -> List[str]:
        """Extract trending Indian stocks from news"""
        # Common Indian stock mentions
        stock_patterns = [
            "RELIANCE", "TCS", "HDFC", "INFOSYS", "ICICI", "SBI", "BHARTI",
            "KOTAK", "ITC", "HUL", "BAJAJ", "MARUTI", "TATA", "AXIS",
            "LARSEN", "WIPRO", "ASIAN PAINTS", "ULTRATECH", "TITAN", "NESTLE"
        ]

        combined_text = " ".join([n.title.upper() for n in news])
        trending = []

        for stock in stock_patterns:
            if stock in combined_text:
                trending.append(stock)

        return trending[:10]

    def _get_india_global_factors(self, news: List[NewsItem]) -> List[str]:
        """Get global factors affecting Indian markets"""
        factors = []

        combined_text = " ".join([n.title.lower() + " " + (n.content or "").lower() for n in news])

        global_factors = {
            "US Fed policy": ["fed", "federal reserve", "us interest rate"],
            "Crude oil prices": ["crude", "oil price", "brent", "opec"],
            "Dollar strength": ["dollar", "usd", "dollar index", "rupee"],
            "China economy": ["china", "chinese economy"],
            "Global risk sentiment": ["global markets", "wall street", "european markets"],
            "FII/FPI activity": ["fii", "fpi", "foreign investor"],
            "Geopolitical risks": ["geopolitical", "war", "conflict", "sanctions"],
        }

        for factor, keywords in global_factors.items():
            if any(kw in combined_text for kw in keywords):
                factors.append(factor)

        return factors

    def get_nifty_outlook(self) -> Dict[str, Any]:
        """
        Get specific outlook for Nifty 50

        Returns:
            Dictionary with Nifty outlook
        """
        sentiment = self.analyze()

        outlook = {
            "index": "NIFTY 50",
            "overall_sentiment": sentiment.overall_signal.value,
            "sentiment_score": round(sentiment.overall_score, 3),
            "fear_greed_index": round(sentiment.fear_greed_index, 1),
            "fear_greed_label": sentiment.get_fear_greed_label(),
            "outlook": sentiment.outlook,
            "prediction": sentiment.prediction,
            "key_sectors": dict(sorted(
                sentiment.sector_sentiments.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )[:5]),
            "global_factors": sentiment.global_factors,
            "confidence": f"{sentiment.confidence * 100:.0f}%",
            "analyzed_at": sentiment.analyzed_at.isoformat(),
        }

        # Add trading suggestion
        if sentiment.overall_score > 0.2:
            outlook["trading_suggestion"] = "Consider long positions on dips"
        elif sentiment.overall_score < -0.2:
            outlook["trading_suggestion"] = "Consider hedging or reducing exposure"
        else:
            outlook["trading_suggestion"] = "Wait for clearer direction"

        return outlook


class GlobalMarketSentiment(MarketSentimentAnalyzer):
    """
    Global market sentiment analyzer
    """

    def __init__(
        self,
        news_source=None,
        config: Optional[Dict[str, Any]] = None
    ):
        """Initialize global market sentiment analyzer"""
        super().__init__(news_source, config)

    def analyze(self, regions: Optional[List[MarketRegion]] = None) -> GlobalSentimentOverview:
        """
        Analyze global market sentiment

        Args:
            regions: Optional list of regions to analyze

        Returns:
            GlobalSentimentOverview object
        """
        if regions is None:
            regions = [
                MarketRegion.USA,
                MarketRegion.EUROPE,
                MarketRegion.ASIA_PACIFIC,
                MarketRegion.INDIA,
            ]

        overview = GlobalSentimentOverview()

        # Analyze each region
        regional_scores = []
        for region in regions:
            try:
                market_sentiment = self._analyze_region(region)
                overview.regional_sentiments[region] = market_sentiment
                regional_scores.append(market_sentiment.overall_score)
            except Exception as e:
                logger.error(f"Error analyzing region {region}: {e}")

        # Calculate global sentiment
        if regional_scores:
            overview.overall_score = sum(regional_scores) / len(regional_scores)
            overview.overall_signal = SentimentScore._score_to_signal(overview.overall_score)
            overview.global_fear_greed = (overview.overall_score + 1) * 50

        # Analyze major indices sentiment
        overview.major_indices = self._analyze_major_indices()

        # Get global factors
        global_news = self.news_source.fetch_global_market_news(days=3, limit=50)
        overview.geopolitical_risks = self._extract_geopolitical_risks(global_news)

        # Analyze currency and commodity trends
        overview.currency_trends = self._analyze_currency_sentiment(global_news)
        overview.commodity_trends = self._analyze_commodity_sentiment(global_news)

        # Generate global prediction
        overview.prediction = self._generate_global_prediction(overview)

        overview.analyzed_at = datetime.now()

        return overview

    def _analyze_region(self, region: MarketRegion) -> MarketSentiment:
        """Analyze a specific region"""
        region_queries = {
            MarketRegion.USA: "US stock market wall street nasdaq dow jones S&P",
            MarketRegion.EUROPE: "european markets ftse dax cac stoxx",
            MarketRegion.ASIA_PACIFIC: "asian markets nikkei hang seng kospi asx",
            MarketRegion.CHINA: "chinese stocks shanghai shenzhen hang seng",
            MarketRegion.INDIA: "indian market nifty sensex nse bse",
        }

        query = region_queries.get(region, "global markets")
        news_items = self.news_source.fetch_all_news(
            query=query,
            region=region,
            days=3,
            limit=30
        )

        region_names = {
            MarketRegion.USA: "US Markets (S&P 500, Nasdaq, Dow)",
            MarketRegion.EUROPE: "European Markets (FTSE, DAX, CAC)",
            MarketRegion.ASIA_PACIFIC: "Asia Pacific Markets",
            MarketRegion.CHINA: "Chinese Markets",
            MarketRegion.INDIA: "Indian Markets (NSE, BSE)",
        }

        market_sentiment = MarketSentiment(
            region=region,
            name=region_names.get(region, str(region)),
            key_news=news_items[:5]
        )

        # Analyze news sentiment
        if news_items:
            scores = [
                self.sentiment_engine.analyze(n.get_text_for_analysis())
                for n in news_items
            ]
            avg_score = sum(s.score for s in scores) / len(scores)
            market_sentiment.overall_score = avg_score
            market_sentiment.overall_signal = SentimentScore._score_to_signal(avg_score)
            market_sentiment.fear_greed_index = (avg_score + 1) * 50
            market_sentiment.confidence = sum(s.confidence for s in scores) / len(scores)

        # Determine outlook
        if market_sentiment.overall_score > 0.2:
            market_sentiment.outlook = "bullish"
        elif market_sentiment.overall_score < -0.2:
            market_sentiment.outlook = "bearish"
        else:
            market_sentiment.outlook = "neutral"

        return market_sentiment

    def _analyze_major_indices(self) -> Dict[str, Dict[str, Any]]:
        """Analyze sentiment for major global indices"""
        indices_news_keywords = {
            "S&P 500": ["s&p 500", "s&p500", "spx"],
            "Nasdaq": ["nasdaq", "tech stocks"],
            "Dow Jones": ["dow jones", "dow industrial"],
            "FTSE 100": ["ftse", "london stocks"],
            "DAX": ["dax", "german stocks"],
            "Nikkei 225": ["nikkei", "japanese stocks"],
            "Hang Seng": ["hang seng", "hong kong stocks"],
            "Sensex": ["sensex", "bse"],
            "Nifty 50": ["nifty", "nse"],
        }

        global_news = self.news_source.fetch_global_market_news(days=2, limit=100)
        indices_sentiment = {}

        for index, keywords in indices_news_keywords.items():
            index_news = [
                n for n in global_news
                if any(kw in n.title.lower() for kw in keywords)
            ]

            if index_news:
                scores = [
                    self.sentiment_engine.analyze(n.get_text_for_analysis())
                    for n in index_news[:5]
                ]
                avg_score = sum(s.score for s in scores) / len(scores)
                signal = SentimentScore._score_to_signal(avg_score)

                indices_sentiment[index] = {
                    "sentiment_score": round(avg_score, 3),
                    "signal": signal.value,
                    "news_count": len(index_news),
                }
            else:
                indices_sentiment[index] = {
                    "sentiment_score": 0.0,
                    "signal": "neutral",
                    "news_count": 0,
                }

        return indices_sentiment

    def _extract_geopolitical_risks(self, news: List[NewsItem]) -> List[str]:
        """Extract geopolitical risks from news"""
        risks = []
        combined_text = " ".join([n.title.lower() + " " + (n.content or "").lower() for n in news])

        risk_patterns = {
            "US-China trade tensions": ["trade war", "tariff", "us china"],
            "Middle East conflict": ["middle east", "israel", "iran", "oil crisis"],
            "Russia-Ukraine situation": ["russia", "ukraine", "sanctions"],
            "Taiwan tensions": ["taiwan", "china taiwan"],
            "European energy crisis": ["energy crisis", "natural gas", "european energy"],
            "Global supply chain": ["supply chain", "shipping", "logistics"],
            "Banking sector stress": ["banking crisis", "bank failure", "credit crunch"],
            "Inflation concerns": ["inflation", "price rise", "cost of living"],
        }

        for risk, keywords in risk_patterns.items():
            if any(kw in combined_text for kw in keywords):
                risks.append(risk)

        return risks

    def _analyze_currency_sentiment(self, news: List[NewsItem]) -> Dict[str, float]:
        """Analyze currency market sentiment"""
        currencies = {
            "USD": ["dollar", "usd", "greenback"],
            "EUR": ["euro", "eur"],
            "GBP": ["pound", "sterling", "gbp"],
            "JPY": ["yen", "jpy"],
            "INR": ["rupee", "inr"],
            "CNY": ["yuan", "renminbi", "cny"],
        }

        currency_sentiment = {}
        combined_text = " ".join([n.title.lower() + " " + (n.content or "").lower() for n in news])

        for currency, keywords in currencies.items():
            currency_news = [
                n for n in news
                if any(kw in n.title.lower() for kw in keywords)
            ]

            if currency_news:
                scores = [
                    self.sentiment_engine.analyze(n.get_text_for_analysis()).score
                    for n in currency_news[:5]
                ]
                currency_sentiment[currency] = round(sum(scores) / len(scores), 3)
            else:
                currency_sentiment[currency] = 0.0

        return currency_sentiment

    def _analyze_commodity_sentiment(self, news: List[NewsItem]) -> Dict[str, float]:
        """Analyze commodity market sentiment"""
        commodities = {
            "Crude Oil": ["crude", "oil", "brent", "wti"],
            "Gold": ["gold", "precious metal"],
            "Silver": ["silver"],
            "Natural Gas": ["natural gas", "lng"],
            "Copper": ["copper"],
        }

        commodity_sentiment = {}

        for commodity, keywords in commodities.items():
            commodity_news = [
                n for n in news
                if any(kw in n.title.lower() for kw in keywords)
            ]

            if commodity_news:
                scores = [
                    self.sentiment_engine.analyze(n.get_text_for_analysis()).score
                    for n in commodity_news[:5]
                ]
                commodity_sentiment[commodity] = round(sum(scores) / len(scores), 3)
            else:
                commodity_sentiment[commodity] = 0.0

        return commodity_sentiment

    def _generate_global_prediction(self, overview: GlobalSentimentOverview) -> str:
        """Generate global market prediction"""
        score = overview.overall_score
        fear_greed = overview.global_fear_greed

        predictions = []

        # Overall direction
        if score > 0.3:
            predictions.append("Global markets showing strong risk-on sentiment.")
        elif score > 0.1:
            predictions.append("Global markets trending positive with cautious optimism.")
        elif score < -0.3:
            predictions.append("Global markets in risk-off mode with elevated concerns.")
        elif score < -0.1:
            predictions.append("Global markets facing headwinds, expect volatility.")
        else:
            predictions.append("Global markets in consolidation, mixed signals.")

        # Fear/Greed based
        if fear_greed > 70:
            predictions.append("Extreme greed levels suggest caution - potential correction ahead.")
        elif fear_greed < 30:
            predictions.append("Fear levels elevated - contrarian buying opportunity may emerge.")

        # Geopolitical
        if overview.geopolitical_risks:
            predictions.append(f"Key risks to monitor: {', '.join(overview.geopolitical_risks[:2])}.")

        return " ".join(predictions)

    def get_market_summary(self) -> Dict[str, Any]:
        """
        Get comprehensive global market summary

        Returns:
            Dictionary with complete market summary
        """
        overview = self.analyze()

        summary = {
            "global_sentiment": {
                "score": round(overview.overall_score, 3),
                "signal": overview.overall_signal.value,
                "fear_greed_index": round(overview.global_fear_greed, 1),
            },
            "regional_breakdown": {
                region.value: {
                    "score": round(sentiment.overall_score, 3),
                    "outlook": sentiment.outlook,
                }
                for region, sentiment in overview.regional_sentiments.items()
            },
            "major_indices": overview.major_indices,
            "currencies": overview.currency_trends,
            "commodities": overview.commodity_trends,
            "geopolitical_risks": overview.geopolitical_risks,
            "prediction": overview.prediction,
            "analyzed_at": overview.analyzed_at.isoformat(),
        }

        return summary
