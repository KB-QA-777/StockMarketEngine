"""
Example: Stream real-time market data via WebSocket

This example demonstrates how to:
1. Connect to a WebSocket stream
2. Subscribe to real-time quotes
3. Handle incoming data with callbacks

Note: This requires a valid API key for services like Polygon.io or Finnhub
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import asyncio
from datetime import datetime
from src.stream.websocket import WebSocketStreamer, PolygonWebSocketStreamer, FinnhubWebSocketStreamer
from src.data.models import Quote

# Configuration
USE_POLYGON = False  # Set to True to use Polygon.io
USE_FINNHUB = False  # Set to True to use Finnhub
API_KEY = "your_api_key_here"  # Replace with your API key

# Symbols to track
SYMBOLS = ['AAPL', 'GOOGL', 'MSFT']


def on_quote_received(quote: Quote):
    """Callback when a quote is received"""
    timestamp = quote.timestamp.strftime("%H:%M:%S")
    print(f"[{timestamp}] {quote.symbol}: ${quote.price:.2f}", end="")

    if quote.bid and quote.ask:
        spread = quote.ask - quote.bid
        print(f" | Bid: ${quote.bid:.2f} Ask: ${quote.ask:.2f} Spread: ${spread:.4f}", end="")

    if quote.volume:
        print(f" | Volume: {quote.volume:,}", end="")

    print()


def on_error(error):
    """Callback when an error occurs"""
    print(f"ERROR: {error}")


async def run_custom_example():
    """Example using custom WebSocket streamer"""
    print("Custom WebSocket Streamer Example")
    print("=" * 60)
    print("This is a template - customize for your specific provider")
    print()

    # Create custom streamer
    streamer = WebSocketStreamer(
        url="wss://your-websocket-url.com",
        api_key=API_KEY
    )

    # Subscribe to events
    streamer.subscribe('quote', on_quote_received)
    streamer.subscribe('error', on_error)

    print(f"Subscribing to: {', '.join(SYMBOLS)}")
    print("Streaming data... (Press Ctrl+C to stop)\n")

    try:
        await streamer.run(SYMBOLS)
    except KeyboardInterrupt:
        print("\nStopping stream...")
        await streamer.disconnect()


async def run_polygon_example():
    """Example using Polygon.io WebSocket"""
    print("Polygon.io WebSocket Streamer Example")
    print("=" * 60)

    streamer = PolygonWebSocketStreamer(api_key=API_KEY)

    # Subscribe to events
    streamer.subscribe('quote', on_quote_received)
    streamer.subscribe('error', on_error)

    print(f"Subscribing to: {', '.join(SYMBOLS)}")
    print("Streaming data... (Press Ctrl+C to stop)\n")

    try:
        await streamer.run(SYMBOLS)
    except KeyboardInterrupt:
        print("\nStopping stream...")
        await streamer.disconnect()


async def run_finnhub_example():
    """Example using Finnhub WebSocket"""
    print("Finnhub WebSocket Streamer Example")
    print("=" * 60)

    streamer = FinnhubWebSocketStreamer(api_key=API_KEY)

    # Subscribe to events
    streamer.subscribe('quote', on_quote_received)
    streamer.subscribe('error', on_error)

    print(f"Subscribing to: {', '.join(SYMBOLS)}")
    print("Streaming data... (Press Ctrl+C to stop)\n")

    try:
        await streamer.run(SYMBOLS)
    except KeyboardInterrupt:
        print("\nStopping stream...")
        await streamer.disconnect()


def main():
    """Main entry point"""
    if API_KEY == "your_api_key_here":
        print("=" * 60)
        print("CONFIGURATION REQUIRED")
        print("=" * 60)
        print()
        print("To use real-time streaming, you need to:")
        print("1. Get an API key from a provider (Polygon.io, Finnhub, etc.)")
        print("2. Set the API_KEY variable in this script")
        print("3. Set USE_POLYGON or USE_FINNHUB to True")
        print()
        print("Providers:")
        print("  - Polygon.io: https://polygon.io/")
        print("  - Finnhub: https://finnhub.io/")
        print()
        return

    try:
        if USE_POLYGON:
            asyncio.run(run_polygon_example())
        elif USE_FINNHUB:
            asyncio.run(run_finnhub_example())
        else:
            asyncio.run(run_custom_example())

    except Exception as e:
        print(f"Error: {str(e)}")


if __name__ == "__main__":
    main()
