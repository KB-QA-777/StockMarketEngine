"""
WebSocket streaming for real-time market data
"""

import asyncio
import websockets
import json
from typing import Callable, List, Optional, Dict, Any
from datetime import datetime
import logging

from src.data.models import Quote

logger = logging.getLogger(__name__)


class WebSocketStreamer:
    """
    WebSocket client for streaming real-time market data
    This is a base implementation - extend for specific data providers
    """

    def __init__(self, url: str, api_key: Optional[str] = None):
        """
        Initialize WebSocket streamer

        Args:
            url: WebSocket URL
            api_key: API key for authentication
        """
        self.url = url
        self.api_key = api_key
        self.websocket = None
        self.is_running = False
        self.callbacks: Dict[str, List[Callable]] = {}

    def subscribe(self, event: str, callback: Callable):
        """
        Subscribe to an event

        Args:
            event: Event name (e.g., 'quote', 'trade', 'error')
            callback: Callback function to handle the event
        """
        if event not in self.callbacks:
            self.callbacks[event] = []
        self.callbacks[event].append(callback)

    def _trigger_callbacks(self, event: str, data: Any):
        """
        Trigger callbacks for an event

        Args:
            event: Event name
            data: Event data
        """
        if event in self.callbacks:
            for callback in self.callbacks[event]:
                try:
                    callback(data)
                except Exception as e:
                    logger.error(f"Error in callback for {event}: {str(e)}")

    async def connect(self):
        """Establish WebSocket connection"""
        try:
            self.websocket = await websockets.connect(self.url)
            self.is_running = True
            logger.info(f"Connected to {self.url}")

            # Send authentication if API key provided
            if self.api_key:
                await self._authenticate()

        except Exception as e:
            logger.error(f"Connection error: {str(e)}")
            raise

    async def disconnect(self):
        """Close WebSocket connection"""
        if self.websocket:
            await self.websocket.close()
            self.is_running = False
            logger.info("Disconnected from WebSocket")

    async def _authenticate(self):
        """
        Authenticate with the WebSocket server
        Override this method for specific providers
        """
        auth_message = {
            'action': 'auth',
            'key': self.api_key
        }
        await self.websocket.send(json.dumps(auth_message))

    async def subscribe_symbols(self, symbols: List[str], channel: str = 'quotes'):
        """
        Subscribe to symbols

        Args:
            symbols: List of symbols to subscribe
            channel: Channel name (quotes, trades, etc.)
        """
        subscribe_message = {
            'action': 'subscribe',
            'channel': channel,
            'symbols': symbols
        }
        await self.websocket.send(json.dumps(subscribe_message))
        logger.info(f"Subscribed to {channel} for {symbols}")

    async def unsubscribe_symbols(self, symbols: List[str], channel: str = 'quotes'):
        """
        Unsubscribe from symbols

        Args:
            symbols: List of symbols to unsubscribe
            channel: Channel name
        """
        unsubscribe_message = {
            'action': 'unsubscribe',
            'channel': channel,
            'symbols': symbols
        }
        await self.websocket.send(json.dumps(unsubscribe_message))
        logger.info(f"Unsubscribed from {channel} for {symbols}")

    async def _handle_message(self, message: str):
        """
        Handle incoming WebSocket message
        Override this for specific providers

        Args:
            message: Raw message from WebSocket
        """
        try:
            data = json.loads(message)

            # Example message handling - customize for your provider
            if 'type' in data:
                msg_type = data['type']

                if msg_type == 'quote':
                    quote = self._parse_quote(data)
                    self._trigger_callbacks('quote', quote)

                elif msg_type == 'trade':
                    self._trigger_callbacks('trade', data)

                elif msg_type == 'error':
                    self._trigger_callbacks('error', data)

                else:
                    logger.warning(f"Unknown message type: {msg_type}")

        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse message: {str(e)}")
        except Exception as e:
            logger.error(f"Error handling message: {str(e)}")

    def _parse_quote(self, data: Dict[str, Any]) -> Quote:
        """
        Parse quote data from message
        Override this for specific providers

        Args:
            data: Quote data dictionary

        Returns:
            Quote object
        """
        return Quote(
            symbol=data.get('symbol', ''),
            timestamp=datetime.now(),
            price=data.get('price', 0.0),
            bid=data.get('bid'),
            ask=data.get('ask'),
            volume=data.get('volume')
        )

    async def listen(self):
        """
        Listen for incoming messages
        This runs in a loop until disconnected
        """
        try:
            while self.is_running:
                message = await self.websocket.recv()
                await self._handle_message(message)

        except websockets.exceptions.ConnectionClosed:
            logger.info("WebSocket connection closed")
            self.is_running = False
        except Exception as e:
            logger.error(f"Error in listen loop: {str(e)}")
            self.is_running = False

    async def run(self, symbols: List[str], channel: str = 'quotes'):
        """
        Connect, subscribe, and start listening

        Args:
            symbols: Symbols to subscribe to
            channel: Channel to subscribe to
        """
        try:
            await self.connect()
            await self.subscribe_symbols(symbols, channel)
            await self.listen()

        except Exception as e:
            logger.error(f"Error in run: {str(e)}")
        finally:
            await self.disconnect()

    def start(self, symbols: List[str], channel: str = 'quotes'):
        """
        Start streaming in an asyncio event loop

        Args:
            symbols: Symbols to subscribe to
            channel: Channel to subscribe to
        """
        asyncio.run(self.run(symbols, channel))


class PolygonWebSocketStreamer(WebSocketStreamer):
    """WebSocket streamer for Polygon.io"""

    def __init__(self, api_key: str):
        """
        Initialize Polygon.io WebSocket streamer

        Args:
            api_key: Polygon.io API key
        """
        super().__init__("wss://socket.polygon.io/stocks", api_key)

    async def _authenticate(self):
        """Authenticate with Polygon.io"""
        auth_message = {
            "action": "auth",
            "params": self.api_key
        }
        await self.websocket.send(json.dumps(auth_message))

    async def subscribe_symbols(self, symbols: List[str], channel: str = 'Q'):
        """
        Subscribe to symbols on Polygon.io

        Args:
            symbols: List of symbols
            channel: Channel type (Q=quotes, T=trades, A=aggregates)
        """
        for symbol in symbols:
            subscribe_message = {
                "action": "subscribe",
                "params": f"{channel}.{symbol}"
            }
            await self.websocket.send(json.dumps(subscribe_message))

    def _parse_quote(self, data: Dict[str, Any]) -> Quote:
        """Parse Polygon.io quote message"""
        return Quote(
            symbol=data.get('sym', ''),
            timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
            price=data.get('p', 0.0),
            bid=data.get('bp'),
            ask=data.get('ap'),
            bid_size=data.get('bs'),
            ask_size=data.get('as'),
            exchange=data.get('x')
        )


class FinnhubWebSocketStreamer(WebSocketStreamer):
    """WebSocket streamer for Finnhub"""

    def __init__(self, api_key: str):
        """
        Initialize Finnhub WebSocket streamer

        Args:
            api_key: Finnhub API key
        """
        url = f"wss://ws.finnhub.io?token={api_key}"
        super().__init__(url, api_key)

    async def subscribe_symbols(self, symbols: List[str], channel: str = 'trade'):
        """Subscribe to symbols on Finnhub"""
        for symbol in symbols:
            subscribe_message = {
                "type": "subscribe",
                "symbol": symbol
            }
            await self.websocket.send(json.dumps(subscribe_message))

    def _parse_quote(self, data: Dict[str, Any]) -> Quote:
        """Parse Finnhub trade message"""
        return Quote(
            symbol=data.get('s', ''),
            timestamp=datetime.fromtimestamp(data.get('t', 0) / 1000),
            price=data.get('p', 0.0),
            volume=data.get('v')
        )
