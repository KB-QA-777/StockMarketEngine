"""
Stock Market Engine - A comprehensive system for analyzing live market data
"""

__version__ = "0.1.0"
__author__ = "Market Data Team"

from src.data.models import MarketData, Quote, OHLCV, Ticker
from src.connectors.base import BaseConnector
from src.analysis.technical import TechnicalAnalyzer

__all__ = [
    "MarketData",
    "Quote",
    "OHLCV",
    "Ticker",
    "BaseConnector",
    "TechnicalAnalyzer",
]
