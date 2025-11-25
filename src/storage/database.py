"""
Database management for historical market data and sentiment analysis
"""

import sqlite3
import json
from typing import List, Optional, Dict, Any
from datetime import datetime
import pandas as pd
import logging

from src.data.models import OHLCV, Quote, Ticker, TimeInterval

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages database operations for market data"""

    def __init__(self, db_path: str = "data/market_data.db"):
        """
        Initialize database manager

        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self._create_tables()

    def _get_connection(self) -> sqlite3.Connection:
        """Get database connection"""
        return sqlite3.connect(self.db_path)

    def _create_tables(self):
        """Create database tables if they don't exist"""
        with self._get_connection() as conn:
            cursor = conn.cursor()

            # Tickers table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tickers (
                    symbol TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    market_type TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    currency TEXT DEFAULT 'USD',
                    metadata TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # OHLCV data table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ohlcv (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume INTEGER NOT NULL,
                    interval TEXT NOT NULL,
                    adjusted_close REAL,
                    vwap REAL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, timestamp, interval),
                    FOREIGN KEY (symbol) REFERENCES tickers(symbol)
                )
            """)

            # Quotes table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS quotes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    timestamp TIMESTAMP NOT NULL,
                    price REAL NOT NULL,
                    bid REAL,
                    ask REAL,
                    bid_size INTEGER,
                    ask_size INTEGER,
                    volume INTEGER,
                    exchange TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (symbol) REFERENCES tickers(symbol)
                )
            """)

            # Create indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol ON ohlcv(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_ohlcv_timestamp ON ohlcv(timestamp)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotes_symbol ON quotes(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_quotes_timestamp ON quotes(timestamp)")

            # Sentiment tables
            # News articles table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS news_articles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    source TEXT NOT NULL,
                    url TEXT,
                    content TEXT,
                    summary TEXT,
                    author TEXT,
                    category TEXT,
                    region TEXT,
                    symbols TEXT,
                    published_at TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Sentiment scores table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sentiment_scores (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT,
                    news_id INTEGER,
                    score REAL NOT NULL,
                    confidence REAL NOT NULL,
                    signal TEXT NOT NULL,
                    positive_score REAL,
                    negative_score REAL,
                    neutral_score REAL,
                    compound_score REAL,
                    method TEXT,
                    keywords TEXT,
                    analyzed_at TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (news_id) REFERENCES news_articles(id)
                )
            """)

            # Stock sentiment summary table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS stock_sentiment (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    name TEXT,
                    overall_score REAL NOT NULL,
                    overall_signal TEXT NOT NULL,
                    positive_news_count INTEGER DEFAULT 0,
                    negative_news_count INTEGER DEFAULT 0,
                    neutral_news_count INTEGER DEFAULT 0,
                    major_events TEXT,
                    key_factors TEXT,
                    risk_level TEXT,
                    recommendation TEXT,
                    trend TEXT,
                    momentum REAL,
                    analyzed_at TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(symbol, analyzed_at)
                )
            """)

            # Market sentiment table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS market_sentiment (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    region TEXT NOT NULL,
                    name TEXT NOT NULL,
                    overall_score REAL NOT NULL,
                    overall_signal TEXT NOT NULL,
                    fear_greed_index REAL,
                    volatility_index REAL,
                    market_breadth REAL,
                    sector_sentiments TEXT,
                    outlook TEXT,
                    prediction TEXT,
                    confidence REAL,
                    global_factors TEXT,
                    analyzed_at TIMESTAMP NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Create sentiment indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_published ON news_articles(published_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_news_symbols ON news_articles(symbols)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sentiment_symbol ON sentiment_scores(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sentiment_analyzed ON sentiment_scores(analyzed_at)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_stock_sentiment_symbol ON stock_sentiment(symbol)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_market_sentiment_region ON market_sentiment(region)")

            conn.commit()

    def save_ticker(self, ticker: Ticker) -> bool:
        """
        Save or update ticker information

        Args:
            ticker: Ticker object to save

        Returns:
            True if successful
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO tickers
                    (symbol, name, market_type, exchange, currency, metadata, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    ticker.symbol,
                    ticker.name,
                    ticker.market_type.value,
                    ticker.exchange,
                    ticker.currency,
                    str(ticker.metadata),
                    datetime.now()
                ))
                conn.commit()
            return True

        except Exception as e:
            logger.error(f"Error saving ticker {ticker.symbol}: {str(e)}")
            return False

    def save_ohlcv(self, ohlcv_list: List[OHLCV]) -> int:
        """
        Save OHLCV data

        Args:
            ohlcv_list: List of OHLCV objects to save

        Returns:
            Number of records saved
        """
        if not ohlcv_list:
            return 0

        saved_count = 0

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                for ohlcv in ohlcv_list:
                    try:
                        cursor.execute("""
                            INSERT OR REPLACE INTO ohlcv
                            (symbol, timestamp, open, high, low, close, volume, interval, adjusted_close, vwap)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            ohlcv.symbol,
                            ohlcv.timestamp,
                            ohlcv.open,
                            ohlcv.high,
                            ohlcv.low,
                            ohlcv.close,
                            ohlcv.volume,
                            ohlcv.interval.value,
                            ohlcv.adjusted_close,
                            ohlcv.vwap
                        ))
                        saved_count += 1

                    except Exception as e:
                        logger.warning(f"Error saving OHLCV record: {str(e)}")
                        continue

                conn.commit()

        except Exception as e:
            logger.error(f"Error saving OHLCV data: {str(e)}")

        return saved_count

    def save_quote(self, quote: Quote) -> bool:
        """
        Save quote data

        Args:
            quote: Quote object to save

        Returns:
            True if successful
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO quotes
                    (symbol, timestamp, price, bid, ask, bid_size, ask_size, volume, exchange)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    quote.symbol,
                    quote.timestamp,
                    quote.price,
                    quote.bid,
                    quote.ask,
                    quote.bid_size,
                    quote.ask_size,
                    quote.volume,
                    quote.exchange
                ))
                conn.commit()
            return True

        except Exception as e:
            logger.error(f"Error saving quote: {str(e)}")
            return False

    def get_ohlcv(
        self,
        symbol: str,
        interval: TimeInterval,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[OHLCV]:
        """
        Retrieve OHLCV data from database

        Args:
            symbol: Ticker symbol
            interval: Time interval
            start_date: Start date filter
            end_date: End date filter
            limit: Maximum records to return

        Returns:
            List of OHLCV objects
        """
        query = """
            SELECT symbol, timestamp, open, high, low, close, volume, interval, adjusted_close, vwap
            FROM ohlcv
            WHERE symbol = ? AND interval = ?
        """
        params = [symbol, interval.value]

        if start_date:
            query += " AND timestamp >= ?"
            params.append(start_date)

        if end_date:
            query += " AND timestamp <= ?"
            params.append(end_date)

        query += " ORDER BY timestamp DESC"

        if limit:
            query += f" LIMIT {limit}"

        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, params)
                rows = cursor.fetchall()

                ohlcv_list = []
                for row in rows:
                    ohlcv = OHLCV(
                        symbol=row[0],
                        timestamp=datetime.fromisoformat(row[1]),
                        open=row[2],
                        high=row[3],
                        low=row[4],
                        close=row[5],
                        volume=row[6],
                        interval=TimeInterval(row[7]),
                        adjusted_close=row[8],
                        vwap=row[9]
                    )
                    ohlcv_list.append(ohlcv)

                return ohlcv_list

        except Exception as e:
            logger.error(f"Error retrieving OHLCV data: {str(e)}")
            return []

    def get_ohlcv_dataframe(
        self,
        symbol: str,
        interval: TimeInterval,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> pd.DataFrame:
        """
        Retrieve OHLCV data as DataFrame

        Args:
            symbol: Ticker symbol
            interval: Time interval
            start_date: Start date filter
            end_date: End date filter

        Returns:
            DataFrame with OHLCV data
        """
        ohlcv_list = self.get_ohlcv(symbol, interval, start_date, end_date)

        if not ohlcv_list:
            return pd.DataFrame()

        data = {
            'timestamp': [o.timestamp for o in ohlcv_list],
            'open': [o.open for o in ohlcv_list],
            'high': [o.high for o in ohlcv_list],
            'low': [o.low for o in ohlcv_list],
            'close': [o.close for o in ohlcv_list],
            'volume': [o.volume for o in ohlcv_list],
        }

        df = pd.DataFrame(data)
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)

        return df

    def delete_ohlcv(self, symbol: str, interval: Optional[TimeInterval] = None) -> int:
        """
        Delete OHLCV data for a symbol

        Args:
            symbol: Ticker symbol
            interval: Optional interval filter

        Returns:
            Number of records deleted
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()

                if interval:
                    cursor.execute(
                        "DELETE FROM ohlcv WHERE symbol = ? AND interval = ?",
                        (symbol, interval.value)
                    )
                else:
                    cursor.execute("DELETE FROM ohlcv WHERE symbol = ?", (symbol,))

                deleted = cursor.rowcount
                conn.commit()
                return deleted

        except Exception as e:
            logger.error(f"Error deleting OHLCV data: {str(e)}")
            return 0

    # Sentiment storage methods

    def save_news_article(self, news_item) -> Optional[int]:
        """
        Save a news article

        Args:
            news_item: NewsItem object to save

        Returns:
            ID of saved article or None if failed
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO news_articles
                    (title, source, url, content, summary, author, category, region, symbols, published_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    news_item.title,
                    news_item.source,
                    news_item.url,
                    news_item.content,
                    news_item.summary,
                    news_item.author,
                    news_item.category.value if hasattr(news_item.category, 'value') else str(news_item.category),
                    news_item.region.value if hasattr(news_item.region, 'value') else str(news_item.region),
                    json.dumps(news_item.symbols) if news_item.symbols else None,
                    news_item.published_at
                ))
                conn.commit()
                return cursor.lastrowid

        except Exception as e:
            logger.error(f"Error saving news article: {str(e)}")
            return None

    def save_sentiment_score(
        self,
        sentiment_score,
        symbol: Optional[str] = None,
        news_id: Optional[int] = None
    ) -> bool:
        """
        Save a sentiment score

        Args:
            sentiment_score: SentimentScore object
            symbol: Optional stock symbol
            news_id: Optional news article ID

        Returns:
            True if successful
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO sentiment_scores
                    (symbol, news_id, score, confidence, signal, positive_score, negative_score,
                     neutral_score, compound_score, method, keywords, analyzed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    symbol,
                    news_id,
                    sentiment_score.score,
                    sentiment_score.confidence,
                    sentiment_score.signal.value if hasattr(sentiment_score.signal, 'value') else str(sentiment_score.signal),
                    sentiment_score.positive_score,
                    sentiment_score.negative_score,
                    sentiment_score.neutral_score,
                    sentiment_score.compound_score,
                    sentiment_score.method,
                    json.dumps(sentiment_score.keywords_found) if sentiment_score.keywords_found else None,
                    sentiment_score.analyzed_at
                ))
                conn.commit()
            return True

        except Exception as e:
            logger.error(f"Error saving sentiment score: {str(e)}")
            return False

    def save_stock_sentiment(self, stock_sentiment) -> bool:
        """
        Save stock sentiment analysis

        Args:
            stock_sentiment: StockSentiment object

        Returns:
            True if successful
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT OR REPLACE INTO stock_sentiment
                    (symbol, name, overall_score, overall_signal, positive_news_count,
                     negative_news_count, neutral_news_count, major_events, key_factors,
                     risk_level, recommendation, trend, momentum, analyzed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    stock_sentiment.symbol,
                    stock_sentiment.name,
                    stock_sentiment.overall_score,
                    stock_sentiment.overall_signal.value if hasattr(stock_sentiment.overall_signal, 'value') else str(stock_sentiment.overall_signal),
                    stock_sentiment.positive_news_count,
                    stock_sentiment.negative_news_count,
                    stock_sentiment.neutral_news_count,
                    json.dumps(stock_sentiment.major_events) if stock_sentiment.major_events else None,
                    json.dumps(stock_sentiment.key_factors) if stock_sentiment.key_factors else None,
                    stock_sentiment.risk_level,
                    stock_sentiment.recommendation,
                    stock_sentiment.trend,
                    stock_sentiment.momentum,
                    stock_sentiment.analyzed_at
                ))
                conn.commit()
            return True

        except Exception as e:
            logger.error(f"Error saving stock sentiment: {str(e)}")
            return False

    def save_market_sentiment(self, market_sentiment) -> bool:
        """
        Save market sentiment analysis

        Args:
            market_sentiment: MarketSentiment object

        Returns:
            True if successful
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    INSERT INTO market_sentiment
                    (region, name, overall_score, overall_signal, fear_greed_index,
                     volatility_index, market_breadth, sector_sentiments, outlook,
                     prediction, confidence, global_factors, analyzed_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    market_sentiment.region.value if hasattr(market_sentiment.region, 'value') else str(market_sentiment.region),
                    market_sentiment.name,
                    market_sentiment.overall_score,
                    market_sentiment.overall_signal.value if hasattr(market_sentiment.overall_signal, 'value') else str(market_sentiment.overall_signal),
                    market_sentiment.fear_greed_index,
                    market_sentiment.volatility_index,
                    market_sentiment.market_breadth,
                    json.dumps(market_sentiment.sector_sentiments) if market_sentiment.sector_sentiments else None,
                    market_sentiment.outlook,
                    market_sentiment.prediction,
                    market_sentiment.confidence,
                    json.dumps(market_sentiment.global_factors) if market_sentiment.global_factors else None,
                    market_sentiment.analyzed_at
                ))
                conn.commit()
            return True

        except Exception as e:
            logger.error(f"Error saving market sentiment: {str(e)}")
            return False

    def get_stock_sentiment_history(
        self,
        symbol: str,
        days: int = 30,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get historical sentiment for a stock

        Args:
            symbol: Stock symbol
            days: Number of days of history
            limit: Maximum records to return

        Returns:
            List of sentiment records
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                query = """
                    SELECT symbol, name, overall_score, overall_signal, positive_news_count,
                           negative_news_count, neutral_news_count, risk_level, recommendation,
                           trend, momentum, analyzed_at
                    FROM stock_sentiment
                    WHERE symbol = ?
                    AND analyzed_at >= datetime('now', ?)
                    ORDER BY analyzed_at DESC
                """
                params = [symbol, f'-{days} days']

                if limit:
                    query += f" LIMIT {limit}"

                cursor.execute(query, params)
                rows = cursor.fetchall()

                results = []
                for row in rows:
                    results.append({
                        'symbol': row[0],
                        'name': row[1],
                        'overall_score': row[2],
                        'overall_signal': row[3],
                        'positive_news_count': row[4],
                        'negative_news_count': row[5],
                        'neutral_news_count': row[6],
                        'risk_level': row[7],
                        'recommendation': row[8],
                        'trend': row[9],
                        'momentum': row[10],
                        'analyzed_at': row[11],
                    })

                return results

        except Exception as e:
            logger.error(f"Error retrieving stock sentiment history: {str(e)}")
            return []

    def get_market_sentiment_history(
        self,
        region: str,
        days: int = 30,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get historical market sentiment

        Args:
            region: Market region
            days: Number of days of history
            limit: Maximum records to return

        Returns:
            List of market sentiment records
        """
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                query = """
                    SELECT region, name, overall_score, overall_signal, fear_greed_index,
                           outlook, prediction, confidence, analyzed_at
                    FROM market_sentiment
                    WHERE region = ?
                    AND analyzed_at >= datetime('now', ?)
                    ORDER BY analyzed_at DESC
                """
                params = [region, f'-{days} days']

                if limit:
                    query += f" LIMIT {limit}"

                cursor.execute(query, params)
                rows = cursor.fetchall()

                results = []
                for row in rows:
                    results.append({
                        'region': row[0],
                        'name': row[1],
                        'overall_score': row[2],
                        'overall_signal': row[3],
                        'fear_greed_index': row[4],
                        'outlook': row[5],
                        'prediction': row[6],
                        'confidence': row[7],
                        'analyzed_at': row[8],
                    })

                return results

        except Exception as e:
            logger.error(f"Error retrieving market sentiment history: {str(e)}")
            return []

    def get_sentiment_dataframe(
        self,
        symbol: str,
        days: int = 30
    ) -> pd.DataFrame:
        """
        Get stock sentiment history as DataFrame

        Args:
            symbol: Stock symbol
            days: Number of days of history

        Returns:
            DataFrame with sentiment data
        """
        history = self.get_stock_sentiment_history(symbol, days)

        if not history:
            return pd.DataFrame()

        df = pd.DataFrame(history)
        df['analyzed_at'] = pd.to_datetime(df['analyzed_at'])
        df.set_index('analyzed_at', inplace=True)
        df.sort_index(inplace=True)

        return df
