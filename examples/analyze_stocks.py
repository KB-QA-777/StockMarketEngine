"""
Example: Analyze stock data with technical indicators

This example demonstrates how to:
1. Fetch historical data
2. Calculate technical indicators
3. Perform statistical analysis
4. Generate performance reports
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datetime import datetime, timedelta
from src.connectors.yahoo_finance import YahooFinanceConnector
from src.data.processor import DataProcessor
from src.analysis.technical import TechnicalAnalyzer
from src.analysis.statistics import StatisticalAnalyzer
from src.data.models import TimeInterval

def main():
    # Initialize connector
    connector = YahooFinanceConnector()

    # Fetch historical data
    symbol = 'AAPL'
    print(f"Fetching data for {symbol}...")

    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)  # 1 year of data

    ohlcv_data = connector.get_ohlcv(
        symbol,
        interval=TimeInterval.ONE_DAY,
        start_date=start_date,
        end_date=end_date
    )

    print(f"Retrieved {len(ohlcv_data)} days of data\n")

    # Convert to DataFrame
    df = DataProcessor.ohlcv_to_dataframe(ohlcv_data)

    # Add technical indicators
    print("Calculating technical indicators...\n")
    df_with_indicators = TechnicalAnalyzer.add_all_indicators(df)

    # Display recent data with indicators
    print("Recent data with indicators:")
    print(df_with_indicators[['close', 'sma_20', 'sma_50', 'rsi', 'macd']].tail(10))
    print()

    # Analyze RSI
    current_rsi = df_with_indicators['rsi'].iloc[-1]
    print(f"Current RSI: {current_rsi:.2f}")
    if current_rsi > 70:
        print("  → Overbought condition")
    elif current_rsi < 30:
        print("  → Oversold condition")
    else:
        print("  → Neutral")
    print()

    # Analyze MACD
    current_macd = df_with_indicators['macd'].iloc[-1]
    current_signal = df_with_indicators['macd_signal'].iloc[-1]
    print(f"MACD: {current_macd:.2f}")
    print(f"Signal: {current_signal:.2f}")
    if current_macd > current_signal:
        print("  → Bullish signal (MACD above signal)")
    else:
        print("  → Bearish signal (MACD below signal)")
    print()

    # Bollinger Bands
    current_price = df_with_indicators['close'].iloc[-1]
    bb_upper = df_with_indicators['bb_upper'].iloc[-1]
    bb_lower = df_with_indicators['bb_lower'].iloc[-1]
    bb_middle = df_with_indicators['bb_middle'].iloc[-1]

    print(f"Current Price: ${current_price:.2f}")
    print(f"Bollinger Bands:")
    print(f"  Upper: ${bb_upper:.2f}")
    print(f"  Middle: ${bb_middle:.2f}")
    print(f"  Lower: ${bb_lower:.2f}")

    if current_price > bb_upper:
        print("  → Price above upper band (potential overbought)")
    elif current_price < bb_lower:
        print("  → Price below lower band (potential oversold)")
    print()

    # Statistical Analysis
    print("=" * 60)
    print("STATISTICAL ANALYSIS")
    print("=" * 60)
    print()

    # Calculate returns
    returns = DataProcessor.calculate_returns(df)

    # Basic statistics
    stats = StatisticalAnalyzer.basic_stats(returns)
    print("Return Statistics:")
    print(f"  Mean: {stats['mean']*100:.4f}%")
    print(f"  Std Dev: {stats['std']*100:.4f}%")
    print(f"  Min: {stats['min']*100:.4f}%")
    print(f"  Max: {stats['max']*100:.4f}%")
    print(f"  Skewness: {stats['skewness']:.4f}")
    print(f"  Kurtosis: {stats['kurtosis']:.4f}")
    print()

    # Performance summary
    print("Performance Summary:")
    performance = StatisticalAnalyzer.performance_summary(df['close'])

    print(f"  Total Return: {performance['total_return']:.2f}%")
    print(f"  Annualized Return: {performance['annualized_return']:.2f}%")
    print(f"  Volatility: {performance['volatility']:.2f}%")
    print(f"  Sharpe Ratio: {performance['sharpe_ratio']:.2f}")
    print(f"  Sortino Ratio: {performance['sortino_ratio']:.2f}")
    print(f"  Max Drawdown: {performance['max_drawdown']:.2f}%")
    print(f"  VaR (95%): {performance['var_95']:.2f}%")
    print(f"  CVaR (95%): {performance['cvar_95']:.2f}%")
    print()

    # Volatility analysis
    volatility = StatisticalAnalyzer.volatility(returns, annualize=True)
    print(f"Annualized Volatility: {volatility*100:.2f}%")

    # Value at Risk
    var_95 = StatisticalAnalyzer.value_at_risk(returns, 0.95)
    print(f"Value at Risk (95%): {var_95*100:.2f}%")
    print(f"  → 95% confidence that daily loss won't exceed {var_95*100:.2f}%")
    print()

    # Fibonacci retracement levels
    print("Fibonacci Retracement Levels (52-week):")
    high_52w = df['high'].max()
    low_52w = df['low'].min()
    fib_levels = TechnicalAnalyzer.fibonacci_retracement(high_52w, low_52w)

    for level, price in fib_levels.items():
        print(f"  {level}: ${price:.2f}")
    print()

    # Pivot points
    print("Pivot Points (based on last day):")
    pivots = TechnicalAnalyzer.pivot_points(df)
    for level, price in pivots.items():
        print(f"  {level.upper()}: ${price:.2f}")

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
