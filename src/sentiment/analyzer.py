"""
Sentiment analysis engines for financial text
"""

import re
import logging
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
from collections import Counter

from src.sentiment.base import BaseSentimentAnalyzer
from src.sentiment.models import (
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)

logger = logging.getLogger(__name__)


# Financial sentiment lexicons
BULLISH_KEYWORDS = {
    # Strong bullish
    'surge': 0.8, 'soar': 0.8, 'skyrocket': 0.9, 'rally': 0.7,
    'breakthrough': 0.7, 'outperform': 0.6, 'beat': 0.5, 'exceed': 0.5,
    'record high': 0.8, 'all-time high': 0.8, 'bullish': 0.7,

    # Moderate bullish
    'gain': 0.4, 'rise': 0.3, 'climb': 0.4, 'advance': 0.3,
    'upgrade': 0.5, 'growth': 0.4, 'profit': 0.3, 'revenue growth': 0.5,
    'strong': 0.3, 'robust': 0.4, 'positive': 0.3, 'optimistic': 0.4,
    'recovery': 0.4, 'rebound': 0.5, 'improve': 0.3, 'momentum': 0.3,

    # Mild bullish
    'buy': 0.3, 'accumulate': 0.3, 'overweight': 0.3, 'opportunity': 0.2,
    'upside': 0.3, 'potential': 0.2, 'expand': 0.2, 'dividend': 0.2,
    'acquisition': 0.2, 'partnership': 0.2, 'contract': 0.2, 'deal': 0.2,
}

BEARISH_KEYWORDS = {
    # Strong bearish
    'crash': -0.9, 'plunge': -0.8, 'collapse': -0.9, 'tank': -0.7,
    'selloff': -0.7, 'sell-off': -0.7, 'bloodbath': -0.9, 'bearish': -0.7,
    'bankruptcy': -0.9, 'fraud': -0.9, 'scandal': -0.8, 'default': -0.8,

    # Moderate bearish
    'fall': -0.4, 'drop': -0.4, 'decline': -0.4, 'slide': -0.4,
    'downgrade': -0.5, 'loss': -0.4, 'miss': -0.4, 'weak': -0.3,
    'concern': -0.3, 'worry': -0.3, 'fear': -0.4, 'uncertainty': -0.3,
    'risk': -0.2, 'warning': -0.4, 'caution': -0.3, 'volatile': -0.3,

    # Mild bearish
    'sell': -0.3, 'underweight': -0.3, 'reduce': -0.2, 'cut': -0.2,
    'downside': -0.3, 'pressure': -0.2, 'slowdown': -0.3, 'recession': -0.5,
    'layoff': -0.4, 'restructuring': -0.2, 'investigation': -0.4,
}

# Industry/sector specific terms
SECTOR_KEYWORDS = {
    'technology': ['tech', 'software', 'cloud', 'ai', 'artificial intelligence', 'semiconductor'],
    'finance': ['bank', 'banking', 'insurance', 'fintech', 'lending'],
    'healthcare': ['pharma', 'biotech', 'drug', 'fda', 'clinical trial'],
    'energy': ['oil', 'gas', 'renewable', 'solar', 'wind', 'energy'],
    'consumer': ['retail', 'e-commerce', 'consumer', 'brand'],
    'industrial': ['manufacturing', 'industrial', 'infrastructure'],
}

# Indian market specific keywords
INDIAN_MARKET_KEYWORDS = {
    'bullish': ['sensex rally', 'nifty gains', 'fii buying', 'dii buying', 'nse rally', 'bse surge'],
    'bearish': ['sensex falls', 'nifty drops', 'fii selling', 'rbi concern', 'rupee weakness'],
    'neutral': ['market consolidation', 'range bound', 'volatility'],
}


class TextSentimentEngine:
    """Basic text sentiment analysis using lexicon-based approach"""

    def __init__(self, custom_lexicon: Optional[Dict[str, float]] = None):
        """
        Initialize text sentiment engine

        Args:
            custom_lexicon: Custom word -> sentiment score mapping
        """
        self.bullish_keywords = BULLISH_KEYWORDS.copy()
        self.bearish_keywords = BEARISH_KEYWORDS.copy()

        if custom_lexicon:
            for word, score in custom_lexicon.items():
                if score > 0:
                    self.bullish_keywords[word] = score
                else:
                    self.bearish_keywords[word] = score

    def analyze(self, text: str) -> Tuple[float, float, List[str]]:
        """
        Analyze sentiment of text

        Args:
            text: Text to analyze

        Returns:
            Tuple of (score, confidence, keywords_found)
        """
        if not text:
            return 0.0, 0.0, []

        text_lower = text.lower()
        words = re.findall(r'\b\w+\b', text_lower)

        # Calculate sentiment scores
        bullish_score = 0.0
        bearish_score = 0.0
        keywords_found = []

        # Check single words
        for word in words:
            if word in self.bullish_keywords:
                bullish_score += self.bullish_keywords[word]
                keywords_found.append(word)
            if word in self.bearish_keywords:
                bearish_score += abs(self.bearish_keywords[word])
                keywords_found.append(word)

        # Check phrases (bigrams and trigrams)
        for phrase, score in self.bullish_keywords.items():
            if ' ' in phrase and phrase in text_lower:
                bullish_score += score
                keywords_found.append(phrase)

        for phrase, score in self.bearish_keywords.items():
            if ' ' in phrase and phrase in text_lower:
                bearish_score += abs(score)
                keywords_found.append(phrase)

        # Handle negation
        negation_words = ['not', 'no', "n't", 'never', 'neither', 'nobody', 'nothing']
        for neg in negation_words:
            if neg in text_lower:
                # Reverse sentiment if negation found
                bullish_score, bearish_score = bearish_score * 0.5, bullish_score * 0.5
                break

        # Calculate final score (-1 to 1)
        total = bullish_score + bearish_score
        if total > 0:
            score = (bullish_score - bearish_score) / (total + 1)  # Normalize
        else:
            score = 0.0

        # Clamp score between -1 and 1
        score = max(-1.0, min(1.0, score))

        # Calculate confidence based on keyword matches
        confidence = min(1.0, len(keywords_found) * 0.15)

        return score, confidence, list(set(keywords_found))


class FinancialSentimentEngine:
    """
    Advanced financial sentiment analysis with context awareness
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize financial sentiment engine

        Args:
            config: Configuration options
        """
        self.config = config or {}
        self.text_engine = TextSentimentEngine()

        # Try to import advanced NLP libraries
        self._nltk_available = False
        self._vader_available = False
        self._textblob_available = False

        try:
            import nltk
            from nltk.sentiment import SentimentIntensityAnalyzer
            self._nltk_available = True
            try:
                self._vader = SentimentIntensityAnalyzer()
                self._vader_available = True
            except LookupError:
                # Download required NLTK data
                try:
                    nltk.download('vader_lexicon', quiet=True)
                    self._vader = SentimentIntensityAnalyzer()
                    self._vader_available = True
                except:
                    pass
        except ImportError:
            pass

        try:
            from textblob import TextBlob
            self._textblob_available = True
            self._TextBlob = TextBlob
        except ImportError:
            pass

    def analyze(self, text: str) -> SentimentScore:
        """
        Analyze sentiment using multiple methods

        Args:
            text: Text to analyze

        Returns:
            SentimentScore object
        """
        if not text or len(text.strip()) < 3:
            return SentimentScore.from_score(0.0, 0.1, "empty")

        scores = []
        methods_used = []

        # Method 1: Lexicon-based analysis
        lexicon_score, lexicon_conf, keywords = self.text_engine.analyze(text)
        # Ensure minimum weight of 0.1 to avoid division by zero
        lexicon_weight = max(0.1, lexicon_conf * 1.2)
        scores.append((lexicon_score, lexicon_weight))
        methods_used.append("lexicon")

        # Method 2: VADER sentiment (if available)
        if self._vader_available:
            vader_scores = self._vader.polarity_scores(text)
            compound = vader_scores['compound']
            scores.append((compound, 0.8))
            methods_used.append("vader")

        # Method 3: TextBlob (if available)
        if self._textblob_available:
            blob = self._TextBlob(text)
            polarity = blob.sentiment.polarity
            scores.append((polarity, 0.6))
            methods_used.append("textblob")

        # Combine scores using weighted average
        if scores:
            total_weight = sum(w for _, w in scores)
            final_score = sum(s * w for s, w in scores) / total_weight
            final_confidence = sum(w for _, w in scores) / len(scores)
        else:
            final_score = 0.0
            final_confidence = 0.1

        # Create sentiment score
        result = SentimentScore.from_score(
            final_score,
            min(1.0, final_confidence),
            "+".join(methods_used)
        )
        result.keywords_found = keywords

        # Add component scores
        if self._vader_available:
            vader_scores = self._vader.polarity_scores(text)
            result.positive_score = vader_scores['pos']
            result.negative_score = vader_scores['neg']
            result.neutral_score = vader_scores['neu']
            result.compound_score = vader_scores['compound']

        return result

    def analyze_headline(self, headline: str) -> SentimentScore:
        """
        Analyze sentiment of a news headline (optimized for short text)

        Args:
            headline: News headline

        Returns:
            SentimentScore object
        """
        # Headlines get higher weight for keyword matching
        score, confidence, keywords = self.text_engine.analyze(headline)
        confidence *= 1.5  # Headlines are more indicative

        result = SentimentScore.from_score(
            score,
            min(1.0, confidence),
            "headline"
        )
        result.keywords_found = keywords

        return result


class SentimentAnalyzer(BaseSentimentAnalyzer):
    """
    Main sentiment analyzer for stocks and markets
    """

    def __init__(
        self,
        news_source=None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize sentiment analyzer

        Args:
            news_source: News source connector
            config: Configuration options
        """
        super().__init__(config)
        self.news_source = news_source
        self.sentiment_engine = FinancialSentimentEngine(config)

        # Lazy import to avoid circular dependency
        if news_source is None:
            from src.sentiment.news_sources import NewsAggregator
            self.news_source = NewsAggregator()

    def analyze_text(self, text: str) -> SentimentScore:
        """Analyze sentiment of text"""
        return self.sentiment_engine.analyze(text)

    def analyze_news(self, news_item: NewsItem) -> SentimentScore:
        """Analyze sentiment of a news article"""
        # Combine title and content for analysis
        text = news_item.get_text_for_analysis()

        # Analyze headline separately (more weight)
        headline_score = self.sentiment_engine.analyze_headline(news_item.title)

        # Analyze full content
        content_score = self.sentiment_engine.analyze(text)

        # Weighted combination (headline has more impact)
        combined_score = headline_score.score * 0.6 + content_score.score * 0.4
        combined_confidence = (headline_score.confidence + content_score.confidence) / 2

        result = SentimentScore.from_score(
            combined_score,
            combined_confidence,
            "news_analysis"
        )
        result.keywords_found = list(set(
            headline_score.keywords_found + content_score.keywords_found
        ))

        return result

    def analyze_stock(
        self,
        symbol: str,
        news_items: Optional[List[NewsItem]] = None,
        include_technical: bool = False,
        company_name: Optional[str] = None
    ) -> StockSentiment:
        """
        Comprehensive sentiment analysis for a stock

        Args:
            symbol: Stock symbol
            news_items: Optional list of news items
            include_technical: Whether to include technical sentiment
            company_name: Optional company name for better news matching

        Returns:
            StockSentiment object
        """
        # Fetch news if not provided
        if news_items is None:
            search_query = f"{symbol}"
            if company_name:
                search_query = f"{symbol} OR {company_name}"
            news_items = self.news_source.fetch_stock_news(symbol, days=7, limit=30)

        stock_sentiment = StockSentiment(
            symbol=symbol,
            name=company_name,
            news_items=news_items
        )

        if not news_items:
            logger.warning(f"No news found for {symbol}")
            return stock_sentiment

        # Analyze each news item
        sentiment_scores = []
        for news in news_items:
            score = self.analyze_news(news)
            sentiment_scores.append(score)

            # Categorize news
            if score.is_bullish():
                stock_sentiment.positive_news_count += 1
            elif score.is_bearish():
                stock_sentiment.negative_news_count += 1
            else:
                stock_sentiment.neutral_news_count += 1

            # Identify major events
            if score.confidence > 0.6 and abs(score.score) > 0.5:
                event_type = "Positive" if score.score > 0 else "Negative"
                stock_sentiment.major_events.append(
                    f"{event_type}: {news.title[:100]}"
                )

        # Calculate aggregate news sentiment
        if sentiment_scores:
            news_sentiment = self.aggregate_scores(sentiment_scores)
            stock_sentiment.news_sentiment = news_sentiment

            # Extract key factors
            all_keywords = []
            for s in sentiment_scores:
                all_keywords.extend(s.keywords_found)
            keyword_counts = Counter(all_keywords)
            stock_sentiment.key_factors = [kw for kw, _ in keyword_counts.most_common(5)]

        # Update overall sentiment
        stock_sentiment.update_overall()

        # Determine trend
        if len(sentiment_scores) >= 3:
            stock_sentiment.trend = self.get_sentiment_trend(sentiment_scores)

        # Calculate momentum (recent vs older sentiment)
        if len(sentiment_scores) >= 4:
            recent = sum(s.score for s in sentiment_scores[:len(sentiment_scores)//2])
            older = sum(s.score for s in sentiment_scores[len(sentiment_scores)//2:])
            stock_sentiment.momentum = (recent - older) / (len(sentiment_scores) / 2)

        # Determine risk level
        volatility = sum(abs(s.score) for s in sentiment_scores) / len(sentiment_scores) if sentiment_scores else 0
        if volatility > 0.5:
            stock_sentiment.risk_level = "high"
        elif volatility > 0.25:
            stock_sentiment.risk_level = "medium"
        else:
            stock_sentiment.risk_level = "low"

        stock_sentiment.analyzed_at = datetime.now()

        return stock_sentiment

    def analyze_multiple_stocks(
        self,
        symbols: List[str],
        days: int = 7
    ) -> Dict[str, StockSentiment]:
        """
        Analyze sentiment for multiple stocks

        Args:
            symbols: List of stock symbols
            days: Number of days to analyze

        Returns:
            Dictionary of symbol -> StockSentiment
        """
        results = {}
        for symbol in symbols:
            try:
                results[symbol] = self.analyze_stock(symbol)
            except Exception as e:
                logger.error(f"Error analyzing {symbol}: {e}")
                results[symbol] = StockSentiment(symbol=symbol)

        return results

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
        # Fetch market news
        if region == MarketRegion.INDIA:
            news_items = self.news_source.fetch_indian_market_news(days=3, limit=50)
            market_name = "Indian Stock Market (NSE/BSE)"
        else:
            news_items = self.news_source.fetch_global_market_news(days=3, limit=50)
            market_name = "Global Markets"

        market_sentiment = MarketSentiment(
            region=region,
            name=market_name,
            key_news=news_items[:10]
        )

        if not news_items:
            return market_sentiment

        # Analyze news sentiment
        sentiment_scores = []
        for news in news_items:
            score = self.analyze_news(news)
            sentiment_scores.append(score)

        # Calculate overall sentiment
        if sentiment_scores:
            avg_score = sum(s.score for s in sentiment_scores) / len(sentiment_scores)
            market_sentiment.overall_score = avg_score
            market_sentiment.overall_signal = SentimentScore._score_to_signal(avg_score)

            # Calculate fear/greed index (normalized to 0-100)
            market_sentiment.fear_greed_index = (avg_score + 1) * 50

            # Calculate confidence
            market_sentiment.confidence = sum(s.confidence for s in sentiment_scores) / len(sentiment_scores)

        # Determine outlook
        if market_sentiment.overall_score > 0.2:
            market_sentiment.outlook = "bullish"
            market_sentiment.prediction = "Markets expected to trend higher in short term"
        elif market_sentiment.overall_score < -0.2:
            market_sentiment.outlook = "bearish"
            market_sentiment.prediction = "Markets may face headwinds in short term"
        else:
            market_sentiment.outlook = "neutral"
            market_sentiment.prediction = "Markets likely to remain range-bound"

        market_sentiment.analyzed_at = datetime.now()

        return market_sentiment

    def get_stock_recommendation(
        self,
        symbol: str,
        include_reasoning: bool = True
    ) -> Dict[str, Any]:
        """
        Get trading recommendation for a stock

        Args:
            symbol: Stock symbol
            include_reasoning: Whether to include reasoning

        Returns:
            Recommendation dictionary
        """
        sentiment = self.analyze_stock(symbol)

        recommendation = {
            "symbol": symbol,
            "recommendation": sentiment.recommendation,
            "signal": sentiment.overall_signal.value,
            "score": round(sentiment.overall_score, 3),
            "confidence": round(sentiment.news_sentiment.confidence if sentiment.news_sentiment else 0, 2),
            "risk_level": sentiment.risk_level,
            "trend": sentiment.trend,
        }

        if include_reasoning:
            reasoning = []
            if sentiment.positive_news_count > sentiment.negative_news_count:
                reasoning.append(f"More positive news ({sentiment.positive_news_count}) than negative ({sentiment.negative_news_count})")
            elif sentiment.negative_news_count > sentiment.positive_news_count:
                reasoning.append(f"More negative news ({sentiment.negative_news_count}) than positive ({sentiment.positive_news_count})")

            if sentiment.major_events:
                reasoning.append(f"Major events detected: {len(sentiment.major_events)}")

            if sentiment.key_factors:
                reasoning.append(f"Key factors: {', '.join(sentiment.key_factors[:3])}")

            recommendation["reasoning"] = reasoning

        return recommendation
