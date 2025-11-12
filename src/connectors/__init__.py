"""Market data connectors for various APIs"""

from src.connectors.base import BaseConnector

__all__ = ["BaseConnector"]

# Optional connectors - only import if dependencies are available
try:
    from src.connectors.yahoo_finance import YahooFinanceConnector
    __all__.append("YahooFinanceConnector")
except ImportError as e:
    YahooFinanceConnector = None

try:
    from src.connectors.alpha_vantage import AlphaVantageConnector
    __all__.append("AlphaVantageConnector")
except ImportError:
    AlphaVantageConnector = None
