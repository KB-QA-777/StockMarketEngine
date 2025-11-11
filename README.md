# Stock Market Engine

A comprehensive Python-based system for analyzing live market data from various sources. This engine provides a flexible architecture for fetching, processing, analyzing, and storing market data with support for real-time streaming and advanced technical analysis.

## Features

- **Multiple Data Sources**: Connect to various market data providers
  - Yahoo Finance (free, no API key required)
  - Alpha Vantage
  - Polygon.io
  - Finnhub
  - Extensible architecture for adding custom connectors

- **Real-Time Data Streaming**: WebSocket support for live market data
  - Subscribe to multiple symbols simultaneously
  - Event-driven architecture with callbacks
  - Built-in support for Polygon.io and Finnhub WebSocket APIs

- **Technical Analysis**: Comprehensive set of technical indicators
  - Moving Averages (SMA, EMA)
  - Momentum Indicators (RSI, Stochastic, MACD)
  - Volatility Indicators (Bollinger Bands, ATR)
  - Volume Indicators (OBV)
  - Trend Indicators (ADX)
  - Support/Resistance (Fibonacci, Pivot Points)

- **Statistical Analysis**: Advanced statistical tools
  - Performance metrics (Sharpe ratio, Sortino ratio)
  - Risk metrics (VaR, CVaR, Max Drawdown)
  - Correlation analysis
  - Volatility calculations
  - Beta and Alpha calculations

- **Data Storage**: Flexible storage options
  - SQLite database for historical data
  - In-memory caching with TTL
  - Redis cache support
  - Easy data export to pandas DataFrames

- **Data Processing**: Powerful data manipulation tools
  - OHLCV resampling
  - Return calculations
  - Data cleaning and normalization
  - Multi-ticker aggregation

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Install Dependencies

```bash
# Clone the repository
git clone <repository-url>
cd StockMarketEngine

# Install required packages
pip install -r requirements.txt

# Or install with development dependencies
pip install -e ".[dev]"
```

### Configuration

1. Copy the example configuration files:
```bash
cp config.yaml.example config.yaml
cp .env.example .env
```

2. Edit `config.yaml` and `.env` to add your API keys and preferences

## Quick Start

### Fetching Live Data

```python
from src.connectors.yahoo_finance import YahooFinanceConnector
from src.data.models import TimeInterval
from datetime import datetime, timedelta

# Initialize connector (no API key needed for Yahoo Finance)
connector = YahooFinanceConnector()

# Get real-time quote
quote = connector.get_quote('AAPL')
print(f"AAPL: ${quote.price}")

# Get historical data
end_date = datetime.now()
start_date = end_date - timedelta(days=30)

ohlcv_data = connector.get_ohlcv(
    'AAPL',
    interval=TimeInterval.ONE_DAY,
    start_date=start_date,
    end_date=end_date
)
```

### Technical Analysis

```python
from src.data.processor import DataProcessor
from src.analysis.technical import TechnicalAnalyzer

# Convert OHLCV data to DataFrame
df = DataProcessor.ohlcv_to_dataframe(ohlcv_data)

# Add all technical indicators
df_with_indicators = TechnicalAnalyzer.add_all_indicators(df)

# Access specific indicators
print(f"RSI: {df_with_indicators['rsi'].iloc[-1]}")
print(f"MACD: {df_with_indicators['macd'].iloc[-1]}")

# Calculate custom indicators
sma_20 = TechnicalAnalyzer.sma(df['close'], 20)
rsi = TechnicalAnalyzer.rsi(df['close'], 14)
upper, middle, lower = TechnicalAnalyzer.bollinger_bands(df['close'])
```

### Statistical Analysis

```python
from src.analysis.statistics import StatisticalAnalyzer

# Calculate returns
returns = DataProcessor.calculate_returns(df)

# Get performance summary
performance = StatisticalAnalyzer.performance_summary(df['close'])
print(f"Total Return: {performance['total_return']:.2f}%")
print(f"Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
print(f"Max Drawdown: {performance['max_drawdown']:.2f}%")

# Risk metrics
var_95 = StatisticalAnalyzer.value_at_risk(returns, 0.95)
cvar_95 = StatisticalAnalyzer.conditional_var(returns, 0.95)
volatility = StatisticalAnalyzer.volatility(returns)
```

### Storing Data

```python
from src.storage.database import DatabaseManager

# Initialize database
db = DatabaseManager()

# Save ticker information
ticker_info = connector.get_ticker_info('AAPL')
db.save_ticker(ticker_info)

# Save OHLCV data
db.save_ohlcv(ohlcv_data)

# Retrieve data
stored_data = db.get_ohlcv('AAPL', TimeInterval.ONE_DAY, limit=100)
df = db.get_ohlcv_dataframe('AAPL', TimeInterval.ONE_DAY)
```

### Real-Time Streaming

```python
import asyncio
from src.stream.websocket import PolygonWebSocketStreamer

def on_quote(quote):
    print(f"{quote.symbol}: ${quote.price}")

async def stream_data():
    streamer = PolygonWebSocketStreamer(api_key="your_api_key")
    streamer.subscribe('quote', on_quote)
    await streamer.run(['AAPL', 'GOOGL', 'MSFT'])

# Run the streamer
asyncio.run(stream_data())
```

## Examples

The `examples/` directory contains complete working examples:

- **fetch_live_data.py**: Fetch and save market data
- **analyze_stocks.py**: Comprehensive technical and statistical analysis
- **stream_realtime.py**: Real-time data streaming via WebSocket
- **multi_symbol_analysis.py**: Compare multiple stocks and analyze correlations

Run an example:
```bash
python examples/fetch_live_data.py
python examples/analyze_stocks.py
```

## Project Structure

```
StockMarketEngine/
├── src/
│   ├── __init__.py
│   ├── connectors/          # Data source connectors
│   │   ├── base.py          # Base connector interface
│   │   ├── yahoo_finance.py # Yahoo Finance connector
│   │   └── alpha_vantage.py # Alpha Vantage connector
│   ├── data/                # Data models and processing
│   │   ├── models.py        # Data models (Quote, OHLCV, etc.)
│   │   └── processor.py     # Data processing utilities
│   ├── analysis/            # Analysis tools
│   │   ├── technical.py     # Technical indicators
│   │   └── statistics.py    # Statistical analysis
│   ├── storage/             # Data storage
│   │   ├── database.py      # Database operations
│   │   └── cache.py         # Caching layer
│   └── stream/              # Real-time streaming
│       └── websocket.py     # WebSocket client
├── examples/                # Example scripts
├── tests/                   # Unit tests
├── config.yaml.example      # Configuration template
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## Data Models

### Quote
Real-time quote data with bid/ask spreads and volume.

### OHLCV
Open, High, Low, Close, Volume data with interval support.

### Ticker
Ticker/symbol information including name, exchange, and market type.

### MarketData
Container for comprehensive market data including quotes and OHLCV.

## Technical Indicators

- **Moving Averages**: SMA, EMA
- **Momentum**: RSI, Stochastic Oscillator
- **Trend**: MACD, ADX
- **Volatility**: Bollinger Bands, ATR
- **Volume**: OBV, VWAP
- **Support/Resistance**: Fibonacci Retracement, Pivot Points

## Statistical Metrics

- **Returns**: Simple and logarithmic returns
- **Risk**: Volatility, VaR, CVaR, Max Drawdown
- **Performance**: Sharpe Ratio, Sortino Ratio, Total Return
- **Correlation**: Multi-asset correlation analysis
- **Advanced**: Beta, Alpha, Hurst Exponent

## API Key Setup

### Yahoo Finance
No API key required - free to use!

### Alpha Vantage
1. Sign up at https://www.alphavantage.co/support/#api-key
2. Add key to `config.yaml` or `.env`

### Polygon.io
1. Sign up at https://polygon.io/
2. Get API key from dashboard
3. Add to configuration

### Finnhub
1. Sign up at https://finnhub.io/
2. Get free API key
3. Add to configuration

## Development

### Running Tests

```bash
pytest tests/
pytest --cov=src tests/  # With coverage
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
flake8 src/ tests/

# Type checking
mypy src/
```

## Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Write tests for new features
4. Ensure all tests pass
5. Submit a pull request

## License

MIT License - see LICENSE file for details

## Disclaimer

This software is for educational and research purposes only. Not financial advice. Use at your own risk. Always conduct your own research before making investment decisions.

## Support

For issues, questions, or contributions:
- Open an issue on GitHub
- Check existing documentation
- Review example scripts

## Roadmap

- [ ] Additional data connectors (IEX Cloud, Binance, etc.)
- [ ] Machine learning integration
- [ ] Advanced charting and visualization
- [ ] Backtesting framework
- [ ] Portfolio optimization tools
- [ ] Options pricing models
- [ ] News sentiment analysis
- [ ] Web dashboard interface

## Acknowledgments

Built with:
- pandas - Data manipulation
- numpy - Numerical computing
- scipy - Scientific computing
- yfinance - Yahoo Finance API
- websockets - WebSocket client
- SQLAlchemy - Database ORM

---

**Happy Trading! 📈**
