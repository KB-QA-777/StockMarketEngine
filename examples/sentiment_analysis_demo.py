#!/usr/bin/env python3
"""
Comprehensive Market Sentiment Analysis Demo

This example demonstrates all sentiment analysis capabilities:
1. News scanning from multiple sources (international, business, announcements)
2. Stock-specific sentiment indicators (bullish/bearish signals)
3. Indian market overall sentiment (NSE, BSE)
4. Global market sentiment and predictions

Usage:
    python examples/sentiment_analysis_demo.py
"""

import sys
import os
from datetime import datetime, timedelta
from pprint import pprint

# Add the project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.sentiment import (
    # News sources
    NewsAggregator,
    GoogleNewsConnector,
    RSSFeedConnector,
    # Analyzers
    SentimentAnalyzer,
    TextSentimentEngine,
    FinancialSentimentEngine,
    # Market sentiment
    IndianMarketSentiment,
    GlobalMarketSentiment,
    MarketSentimentAnalyzer,
    # Models
    NewsItem,
    SentimentScore,
    StockSentiment,
    MarketSentiment,
    SentimentSignal,
    NewsCategory,
    MarketRegion,
)
from src.storage.database import DatabaseManager


def print_header(title: str):
    """Print a formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70 + "\n")


def print_subheader(title: str):
    """Print a formatted subheader"""
    print(f"\n--- {title} ---\n")


def demo_news_scanning():
    """Demonstrate news scanning capabilities"""
    print_header("1. NEWS SCANNING FROM MULTIPLE SOURCES")

    # Initialize news aggregator
    news_aggregator = NewsAggregator()

    # Scan Indian market news
    print_subheader("Indian Market News")
    indian_news = news_aggregator.fetch_indian_market_news(days=2, limit=10)

    print(f"Found {len(indian_news)} Indian market news articles:\n")
    for i, news in enumerate(indian_news[:5], 1):
        print(f"{i}. [{news.source}] {news.title[:80]}...")
        print(f"   Published: {news.published_at.strftime('%Y-%m-%d %H:%M')}")
        print(f"   Category: {news.category.value}")
        print()

    # Scan global market news
    print_subheader("Global Market News")
    global_news = news_aggregator.fetch_global_market_news(days=2, limit=10)

    print(f"Found {len(global_news)} global market news articles:\n")
    for i, news in enumerate(global_news[:5], 1):
        print(f"{i}. [{news.source}] {news.title[:80]}...")
        print(f"   Published: {news.published_at.strftime('%Y-%m-%d %H:%M')}")
        print()

    # Scan stock-specific news
    print_subheader("Stock-Specific News (RELIANCE)")
    stock_news = news_aggregator.fetch_stock_news("RELIANCE", days=7, limit=10)

    print(f"Found {len(stock_news)} news articles for RELIANCE:\n")
    for i, news in enumerate(stock_news[:5], 1):
        print(f"{i}. {news.title[:80]}...")
        print()

    return indian_news, global_news


def demo_sentiment_analysis():
    """Demonstrate sentiment analysis engine"""
    print_header("2. SENTIMENT ANALYSIS ENGINE")

    # Initialize sentiment engines
    text_engine = TextSentimentEngine()
    financial_engine = FinancialSentimentEngine()

    # Sample texts to analyze
    sample_texts = [
        "Reliance Industries surges 5% as Q3 profits beat expectations, analysts upgrade to buy",
        "Market crashes as FII selling intensifies, Sensex plunges 1000 points",
        "Nifty consolidates near all-time highs, banking stocks lead the rally",
        "HDFC Bank faces regulatory concerns, stock falls 3% on weak outlook",
        "IT sector shows resilience amid global uncertainty, TCS reports strong order book",
        "RBI keeps repo rate unchanged, inflation concerns persist",
    ]

    print_subheader("Text Sentiment Analysis")

    for text in sample_texts:
        # Basic text analysis
        score, confidence, keywords = text_engine.analyze(text)

        # Advanced financial analysis
        sentiment = financial_engine.analyze(text)

        print(f"Text: \"{text[:70]}...\"")
        print(f"  Score: {sentiment.score:.3f} ({sentiment.signal.value})")
        print(f"  Confidence: {sentiment.confidence:.2f}")
        print(f"  Recommendation: {sentiment.get_recommendation()}")
        print(f"  Keywords: {', '.join(sentiment.keywords_found[:5])}")
        print()

    return financial_engine


def demo_stock_sentiment(symbols=None):
    """Demonstrate stock sentiment analysis"""
    print_header("3. STOCK SENTIMENT ANALYSIS")

    if symbols is None:
        symbols = ["RELIANCE", "TCS", "HDFC", "INFY"]

    analyzer = SentimentAnalyzer()

    for symbol in symbols:
        print_subheader(f"Sentiment Analysis: {symbol}")

        try:
            sentiment = analyzer.analyze_stock(symbol)
            summary = sentiment.get_summary()

            print(f"Symbol: {summary['symbol']}")
            print(f"Overall Score: {summary['overall_score']}")
            print(f"Signal: {summary['signal'].upper()}")
            print(f"Recommendation: {summary['recommendation']}")
            print(f"Risk Level: {summary['risk_level']}")
            print(f"Trend: {summary['trend']}")
            print(f"News Summary:")
            print(f"  - Positive: {summary['positive_news']}")
            print(f"  - Negative: {summary['negative_news']}")
            print(f"  - Neutral: {summary['neutral_news']}")

            if summary['major_events']:
                print(f"Major Events:")
                for event in summary['major_events'][:3]:
                    print(f"  - {event[:70]}...")

            if summary['key_factors']:
                print(f"Key Factors: {', '.join(summary['key_factors'])}")

            print()

        except Exception as e:
            print(f"Error analyzing {symbol}: {e}\n")

    # Get recommendation for a stock
    print_subheader("Trading Recommendation")
    recommendation = analyzer.get_stock_recommendation("RELIANCE", include_reasoning=True)

    print("Stock Recommendation for RELIANCE:")
    print(f"  Recommendation: {recommendation['recommendation']}")
    print(f"  Signal: {recommendation['signal']}")
    print(f"  Score: {recommendation['score']}")
    print(f"  Risk Level: {recommendation['risk_level']}")
    print("  Reasoning:")
    for reason in recommendation.get('reasoning', []):
        print(f"    - {reason}")


def demo_indian_market_sentiment():
    """Demonstrate Indian market sentiment analysis"""
    print_header("4. INDIAN MARKET SENTIMENT ANALYSIS")

    indian_analyzer = IndianMarketSentiment()

    print_subheader("Overall Indian Market Sentiment")

    try:
        sentiment = indian_analyzer.analyze(include_sectors=True)
        summary = sentiment.get_summary()

        print(f"Market: {summary['name']}")
        print(f"Overall Score: {summary['overall_score']}")
        print(f"Signal: {summary['signal'].upper()}")
        print(f"Fear & Greed Index: {summary['fear_greed_index']} ({summary['fear_greed_label']})")
        print(f"Outlook: {summary['outlook'].upper()}")
        print(f"Confidence: {summary['confidence']}")
        print()
        print(f"Prediction:")
        print(f"  {sentiment.prediction}")
        print()

        # Sector sentiments
        if sentiment.sector_sentiments:
            print("Sector Sentiments:")
            sorted_sectors = sorted(
                sentiment.sector_sentiments.items(),
                key=lambda x: x[1],
                reverse=True
            )
            for sector, score in sorted_sectors:
                signal = "BULLISH" if score > 0.1 else "BEARISH" if score < -0.1 else "NEUTRAL"
                print(f"  {sector}: {score:.3f} ({signal})")
            print()

        # Global factors
        if sentiment.global_factors:
            print("Global Factors Affecting Indian Markets:")
            for factor in sentiment.global_factors:
                print(f"  - {factor}")
            print()

        # Trending stocks
        if sentiment.trending_stocks:
            print(f"Trending Stocks: {', '.join(sentiment.trending_stocks[:10])}")

    except Exception as e:
        print(f"Error analyzing Indian market: {e}")

    # Get Nifty-specific outlook
    print_subheader("NIFTY 50 Specific Outlook")

    try:
        nifty_outlook = indian_analyzer.get_nifty_outlook()

        print(f"Index: {nifty_outlook['index']}")
        print(f"Sentiment Score: {nifty_outlook['sentiment_score']}")
        print(f"Fear & Greed: {nifty_outlook['fear_greed_index']} ({nifty_outlook['fear_greed_label']})")
        print(f"Outlook: {nifty_outlook['outlook'].upper()}")
        print(f"Trading Suggestion: {nifty_outlook['trading_suggestion']}")
        print()
        print("Key Sectors to Watch:")
        for sector, score in list(nifty_outlook['key_sectors'].items())[:5]:
            print(f"  - {sector}: {score:.3f}")

    except Exception as e:
        print(f"Error getting Nifty outlook: {e}")


def demo_global_market_sentiment():
    """Demonstrate global market sentiment analysis"""
    print_header("5. GLOBAL MARKET SENTIMENT & PREDICTIONS")

    global_analyzer = GlobalMarketSentiment()

    print_subheader("Global Market Overview")

    try:
        overview = global_analyzer.analyze()
        summary = overview.get_summary()

        print(f"Global Sentiment Score: {summary['overall_score']}")
        print(f"Global Signal: {summary['signal'].upper()}")
        print(f"Global Fear & Greed Index: {summary['global_fear_greed']}")
        print()

        # Regional breakdown
        print("Regional Market Sentiment:")
        for region, sentiment in overview.regional_sentiments.items():
            print(f"  {region.value.upper()}: {sentiment.overall_score:.3f} ({sentiment.outlook.upper()})")
        print()

        # Major indices
        print("Major Indices Sentiment:")
        for index, data in list(overview.major_indices.items())[:8]:
            if data['sentiment_score'] != 0 or data['news_count'] > 0:
                print(f"  {index}: {data['sentiment_score']:.3f} ({data['signal'].upper()})")
        print()

        # Currency trends
        if overview.currency_trends:
            print("Currency Sentiment:")
            for currency, score in overview.currency_trends.items():
                if score != 0:
                    trend = "BULLISH" if score > 0 else "BEARISH"
                    print(f"  {currency}: {score:.3f} ({trend})")
            print()

        # Commodity trends
        if overview.commodity_trends:
            print("Commodity Sentiment:")
            for commodity, score in overview.commodity_trends.items():
                if score != 0:
                    trend = "BULLISH" if score > 0 else "BEARISH"
                    print(f"  {commodity}: {score:.3f} ({trend})")
            print()

        # Geopolitical risks
        if overview.geopolitical_risks:
            print("Geopolitical Risks to Monitor:")
            for risk in overview.geopolitical_risks:
                print(f"  - {risk}")
            print()

        # Global prediction
        print("Global Market Prediction:")
        print(f"  {overview.prediction}")

    except Exception as e:
        print(f"Error analyzing global markets: {e}")

    # Get comprehensive summary
    print_subheader("Comprehensive Market Summary")

    try:
        summary = global_analyzer.get_market_summary()

        print("Global Market Summary:")
        print(f"  Overall Sentiment: {summary['global_sentiment']['score']} ({summary['global_sentiment']['signal'].upper()})")
        print(f"  Fear & Greed: {summary['global_sentiment']['fear_greed_index']}")
        print()
        print("Regional Outlook:")
        for region, data in summary['regional_breakdown'].items():
            print(f"  {region}: {data['score']:.3f} ({data['outlook'].upper()})")

    except Exception as e:
        print(f"Error getting market summary: {e}")


def demo_database_storage():
    """Demonstrate sentiment storage in database"""
    print_header("6. SENTIMENT DATA STORAGE")

    # Initialize database
    db = DatabaseManager(db_path="data/sentiment_demo.db")

    # Analyze and store sentiment
    analyzer = SentimentAnalyzer()

    print_subheader("Storing Sentiment Data")

    symbols = ["RELIANCE", "TCS"]
    for symbol in symbols:
        try:
            sentiment = analyzer.analyze_stock(symbol)

            # Save to database
            success = db.save_stock_sentiment(sentiment)
            print(f"Saved sentiment for {symbol}: {'Success' if success else 'Failed'}")

            # Save news articles
            for news in sentiment.news_items[:3]:
                news_id = db.save_news_article(news)
                if news_id:
                    # Save sentiment score for the news
                    score = analyzer.analyze_news(news)
                    db.save_sentiment_score(score, symbol=symbol, news_id=news_id)

        except Exception as e:
            print(f"Error storing {symbol}: {e}")

    # Store market sentiment
    try:
        indian_analyzer = IndianMarketSentiment()
        market_sentiment = indian_analyzer.analyze()
        success = db.save_market_sentiment(market_sentiment)
        print(f"Saved Indian market sentiment: {'Success' if success else 'Failed'}")
    except Exception as e:
        print(f"Error storing market sentiment: {e}")

    print_subheader("Retrieving Historical Sentiment")

    # Retrieve historical data
    for symbol in symbols:
        history = db.get_stock_sentiment_history(symbol, days=7, limit=5)
        print(f"\nSentiment history for {symbol}:")
        for record in history:
            print(f"  {record['analyzed_at']}: {record['overall_score']:.3f} ({record['recommendation']})")


def demo_quick_analysis():
    """Quick sentiment analysis without network calls (using synthetic data)"""
    print_header("7. QUICK TEXT ANALYSIS (OFFLINE)")

    engine = FinancialSentimentEngine()

    headlines = [
        "Sensex hits all-time high as banking stocks surge on strong earnings",
        "Nifty crashes 500 points amid global selloff, FIIs dump stocks",
        "RBI maintains status quo on interest rates, inflation in control",
        "IT sector outlook improves as dollar strengthens against rupee",
        "Auto sales disappoint in March, inventory piles up at dealerships",
        "Pharma stocks rally on new drug approvals, sector outperforms",
        "Oil prices spike on Middle East tensions, OMCs under pressure",
        "Real estate sector sees revival as home loan rates dip",
    ]

    print("Quick Headline Analysis:\n")
    print(f"{'Headline':<60} | {'Score':>7} | {'Signal':<15} | {'Action':<12}")
    print("-" * 100)

    for headline in headlines:
        sentiment = engine.analyze(headline)
        print(f"{headline[:58]:<60} | {sentiment.score:>7.3f} | {sentiment.signal.value:<15} | {sentiment.get_recommendation():<12}")


def main():
    """Main function to run all demos"""
    print("\n")
    print("*" * 70)
    print("*" + " " * 68 + "*")
    print("*" + "    STOCK MARKET SENTIMENT ANALYSIS ENGINE - DEMO    ".center(68) + "*")
    print("*" + " " * 68 + "*")
    print("*" * 70)

    print("\nThis demo showcases comprehensive market sentiment analysis capabilities:")
    print("  - News scanning from multiple international sources")
    print("  - Stock-specific sentiment indicators")
    print("  - Indian market sentiment (NSE/BSE)")
    print("  - Global market sentiment and predictions")
    print()

    # Run demos
    try:
        # 1. Quick offline analysis (always works)
        demo_quick_analysis()

        # 2. Sentiment analysis engine
        demo_sentiment_analysis()

        # Note about network-dependent demos
        print_header("NETWORK-DEPENDENT FEATURES")
        print("The following features require internet connectivity to fetch live news:")
        print("  - News scanning from RSS feeds and Google News")
        print("  - Stock-specific sentiment analysis")
        print("  - Indian market sentiment analysis")
        print("  - Global market sentiment analysis")
        print()

        # Ask user before running network-dependent demos
        try:
            response = input("Run network-dependent demos? (y/n): ").strip().lower()
        except EOFError:
            response = 'n'

        if response == 'y':
            # 3. News scanning
            demo_news_scanning()

            # 4. Stock sentiment
            demo_stock_sentiment(["RELIANCE", "TCS"])

            # 5. Indian market sentiment
            demo_indian_market_sentiment()

            # 6. Global market sentiment
            demo_global_market_sentiment()

            # 7. Database storage
            demo_database_storage()

    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\nError running demo: {e}")

    print_header("DEMO COMPLETE")
    print("For more information, see the documentation and source code.")
    print("Key modules:")
    print("  - src/sentiment/analyzer.py - Sentiment analysis engine")
    print("  - src/sentiment/market_sentiment.py - Market-level analysis")
    print("  - src/sentiment/news_sources.py - News fetching")
    print("  - src/storage/database.py - Data persistence")


if __name__ == "__main__":
    main()
