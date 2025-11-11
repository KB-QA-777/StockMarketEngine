"""
Database management for historical market data
"""

import sqlite3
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
