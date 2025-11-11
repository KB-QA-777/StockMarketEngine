"""
Example: Fetch live market data from Yahoo Finance

This example demonstrates how to:
1. Connect to a data source (Yahoo Finance)
2. Fetch real-time quotes
3. Fetch historical OHLCV data
4. Save data to database
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datetime import datetime, timedelta
from src.connectors.yahoo_finance import YahooFinanceConnector
from src.storage.database import DatabaseManager
from src.data.processor import DataProcessor

def main():
    # Initialize connector (Yahoo Finance doesn't require API key)
    connector = YahooFinanceConnector()

    # Validate connection
    print("Validating connection...")
    if not connector.validate_connection():
        print("Failed to connect to Yahoo Finance")
        return

    print("Connected successfully!\n")

    # Define symbols to fetch
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'TSLA', 'AMZN']

    # Fetch real-time quotes
    print("Fetching real-time quotes...\n")
    quotes = connector.get_multiple_quotes(symbols)

    for symbol, quote in quotes.items():
        if quote:
            print(f"{symbol}: ${quote.price:.2f}")
            if quote.bid and quote.ask:
                spread = quote.ask - quote.bid
                print(f"  Bid: ${quote.bid:.2f} | Ask: ${quote.ask:.2f} | Spread: ${spread:.2f}")
            if quote.volume:
                print(f"  Volume: {quote.volume:,}")
        print()

    # Fetch historical data for one symbol
    symbol = 'AAPL'
    print(f"\nFetching historical data for {symbol}...")

    from src.data.models import TimeInterval

    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)

    ohlcv_data = connector.get_ohlcv(
        symbol,
        interval=TimeInterval.ONE_DAY,
        start_date=start_date,
        end_date=end_date
    )

    print(f"Retrieved {len(ohlcv_data)} days of data")

    # Convert to DataFrame for easier viewing
    df = DataProcessor.ohlcv_to_dataframe(ohlcv_data)
    print(f"\nLast 5 days of {symbol}:")
    print(df.tail())

    # Save to database
    print("\nSaving to database...")
    db = DatabaseManager()

    # Save ticker info
    ticker_info = connector.get_ticker_info(symbol)
    if ticker_info:
        db.save_ticker(ticker_info)
        print(f"Saved ticker info for {symbol}")

    # Save OHLCV data
    saved_count = db.save_ohlcv(ohlcv_data)
    print(f"Saved {saved_count} OHLCV records")

    print("\nDone!")


if __name__ == "__main__":
    main()
