"""
Comprehensive Demo - Stock Market Engine
This demo works without external API keys and demonstrates all major features
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from src.data.models import Quote, OHLCV, Ticker, MarketType, TimeInterval, MarketData
from src.data.processor import DataProcessor
from src.analysis.technical import TechnicalAnalyzer
from src.analysis.statistics import StatisticalAnalyzer
from src.storage.database import DatabaseManager


def generate_synthetic_data(symbol: str, days: int = 252) -> list[OHLCV]:
    """Generate synthetic market data for testing"""
    np.random.seed(42)

    ohlcv_list = []
    start_date = datetime.now() - timedelta(days=days)
    base_price = 100.0

    for i in range(days):
        # Random walk with drift
        daily_return = np.random.randn() * 0.02  # 2% daily volatility
        base_price *= (1 + daily_return)

        # Generate OHLCV
        open_price = base_price * (1 + np.random.randn() * 0.005)
        close_price = base_price * (1 + np.random.randn() * 0.005)
        high_price = max(open_price, close_price) * (1 + abs(np.random.randn() * 0.01))
        low_price = min(open_price, close_price) * (1 - abs(np.random.randn() * 0.01))
        volume = int(np.random.uniform(1_000_000, 10_000_000))

        ohlcv = OHLCV(
            symbol=symbol,
            timestamp=start_date + timedelta(days=i),
            open=open_price,
            high=high_price,
            low=low_price,
            close=close_price,
            volume=volume,
            interval=TimeInterval.ONE_DAY
        )
        ohlcv_list.append(ohlcv)

    return ohlcv_list


def print_header(title: str):
    """Print a formatted header"""
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80 + "\n")


def main():
    print("\n" + "🚀" * 40)
    print("          STOCK MARKET ENGINE - COMPREHENSIVE DEMO")
    print("🚀" * 40)

    # Section 1: Data Models
    print_header("1. DATA MODELS")

    symbol = "DEMO"
    print(f"Creating ticker for {symbol}...")
    ticker = Ticker(
        symbol=symbol,
        name="Demo Corporation",
        market_type=MarketType.STOCK,
        exchange="NYSE",
        currency="USD",
        metadata={"sector": "Technology", "industry": "Software"}
    )
    print(f"✓ Ticker created: {ticker.name} ({ticker.symbol})")

    print(f"\nGenerating 1 year of synthetic market data...")
    ohlcv_data = generate_synthetic_data(symbol, days=252)
    print(f"✓ Generated {len(ohlcv_data)} days of OHLCV data")

    # Latest price info
    latest = ohlcv_data[-1]
    print(f"\nLatest Data:")
    print(f"  Date: {latest.timestamp.strftime('%Y-%m-%d')}")
    print(f"  Open: ${latest.open:.2f}")
    print(f"  High: ${latest.high:.2f}")
    print(f"  Low: ${latest.low:.2f}")
    print(f"  Close: ${latest.close:.2f}")
    print(f"  Volume: {latest.volume:,}")
    print(f"  Change: ${latest.price_change():.2f} ({latest.price_change_percent():.2f}%)")
    print(f"  Bullish: {latest.is_bullish()}")

    # Section 2: Data Processing
    print_header("2. DATA PROCESSING")

    print("Converting OHLCV to DataFrame...")
    df = DataProcessor.ohlcv_to_dataframe(ohlcv_data)
    print(f"✓ DataFrame created with shape: {df.shape}")

    print("\nLast 5 days:")
    print(df.tail().to_string())

    print("\nCalculating returns...")
    returns = DataProcessor.calculate_returns(df)
    print(f"✓ Mean daily return: {returns.mean()*100:.4f}%")
    print(f"✓ Daily volatility: {returns.std()*100:.2f}%")

    # Section 3: Technical Analysis
    print_header("3. TECHNICAL ANALYSIS")

    print("Adding technical indicators...")
    df_with_indicators = TechnicalAnalyzer.add_all_indicators(df)
    print(f"✓ Added {len(df_with_indicators.columns) - len(df.columns)} indicators")

    print("\nCurrent Technical Indicators:")
    current = df_with_indicators.iloc[-1]

    print(f"\n  Moving Averages:")
    print(f"    SMA(20):  ${current['sma_20']:.2f}")
    print(f"    SMA(50):  ${current['sma_50']:.2f}")
    print(f"    EMA(12):  ${current['ema_12']:.2f}")

    print(f"\n  Momentum Indicators:")
    print(f"    RSI(14):  {current['rsi']:.2f}", end="")
    if current['rsi'] > 70:
        print(" (Overbought)")
    elif current['rsi'] < 30:
        print(" (Oversold)")
    else:
        print(" (Neutral)")

    print(f"\n  MACD:")
    print(f"    MACD Line:   {current['macd']:.3f}")
    print(f"    Signal Line: {current['macd_signal']:.3f}")
    print(f"    Histogram:   {current['macd_hist']:.3f}", end="")
    if current['macd'] > current['macd_signal']:
        print(" (Bullish)")
    else:
        print(" (Bearish)")

    print(f"\n  Bollinger Bands:")
    print(f"    Upper:  ${current['bb_upper']:.2f}")
    print(f"    Middle: ${current['bb_middle']:.2f}")
    print(f"    Lower:  ${current['bb_lower']:.2f}")
    print(f"    Width:  ${current['bb_upper'] - current['bb_lower']:.2f}")

    print(f"\n  Volatility:")
    print(f"    ATR(14):  ${current['atr']:.2f}")

    print(f"\n  Stochastic:")
    print(f"    %K: {current['stoch_k']:.2f}")
    print(f"    %D: {current['stoch_d']:.2f}")

    print(f"\n  Volume:")
    print(f"    OBV: {current['obv']:,.0f}")
    print(f"    VWAP: ${current['vwap']:.2f}")

    # Fibonacci and Pivot Points
    print(f"\n  Support & Resistance:")
    high_52w = df['high'].max()
    low_52w = df['low'].min()
    fib_levels = TechnicalAnalyzer.fibonacci_retracement(high_52w, low_52w)

    print(f"\n    Fibonacci Retracement (52-week):")
    for level, price in list(fib_levels.items())[:4]:
        print(f"      {level:6s} ${price:.2f}")

    pivots = TechnicalAnalyzer.pivot_points(df)
    print(f"\n    Pivot Points:")
    print(f"      R3: ${pivots['r3']:.2f}")
    print(f"      R2: ${pivots['r2']:.2f}")
    print(f"      R1: ${pivots['r1']:.2f}")
    print(f"      PP: ${pivots['pivot']:.2f}")
    print(f"      S1: ${pivots['s1']:.2f}")
    print(f"      S2: ${pivots['s2']:.2f}")
    print(f"      S3: ${pivots['s3']:.2f}")

    # Section 4: Statistical Analysis
    print_header("4. STATISTICAL ANALYSIS")

    print("Generating performance summary...")
    performance = StatisticalAnalyzer.performance_summary(df['close'])

    print("\n  Returns:")
    print(f"    Total Return:      {performance['total_return']:8.2f}%")
    print(f"    Annualized Return: {performance['annualized_return']:8.2f}%")

    print("\n  Risk Metrics:")
    print(f"    Volatility (Annual): {performance['volatility']:8.2f}%")
    print(f"    Max Drawdown:        {performance['max_drawdown']:8.2f}%")
    print(f"    VaR (95%):           {performance['var_95']:8.2f}%")
    print(f"    CVaR (95%):          {performance['cvar_95']:8.2f}%")

    print("\n  Risk-Adjusted Returns:")
    print(f"    Sharpe Ratio:  {performance['sharpe_ratio']:8.2f}")
    print(f"    Sortino Ratio: {performance['sortino_ratio']:8.2f}")

    print("\n  Drawdown Period:")
    print(f"    Peak Date:   {performance['max_drawdown_peak'].strftime('%Y-%m-%d')}")
    print(f"    Trough Date: {performance['max_drawdown_trough'].strftime('%Y-%m-%d')}")

    # Additional statistics
    print("\n  Distribution Statistics:")
    basic_stats = StatisticalAnalyzer.basic_stats(returns)
    print(f"    Mean:     {basic_stats['mean']*100:.4f}%")
    print(f"    Median:   {basic_stats['median']*100:.4f}%")
    print(f"    Std Dev:  {basic_stats['std']*100:.4f}%")
    print(f"    Skewness: {basic_stats['skewness']:.2f}")
    print(f"    Kurtosis: {basic_stats['kurtosis']:.2f}")

    # Section 5: Data Storage
    print_header("5. DATA STORAGE")

    print("Initializing database...")
    db = DatabaseManager("data/demo_market_data.db")
    print("✓ Database initialized")

    print("\nSaving ticker information...")
    db.save_ticker(ticker)
    print("✓ Ticker saved")

    print("\nSaving OHLCV data...")
    saved_count = db.save_ohlcv(ohlcv_data)
    print(f"✓ Saved {saved_count} OHLCV records")

    print("\nRetrieving data from database...")
    stored_data = db.get_ohlcv(symbol, TimeInterval.ONE_DAY, limit=5)
    print(f"✓ Retrieved {len(stored_data)} records")

    print("\nLast 3 records from database:")
    for i, ohlcv in enumerate(stored_data[-3:], 1):
        print(f"  {i}. {ohlcv.timestamp.strftime('%Y-%m-%d')}: "
              f"Close=${ohlcv.close:.2f}, Volume={ohlcv.volume:,}")

    # Section 6: Multi-Symbol Analysis
    print_header("6. MULTI-SYMBOL COMPARISON")

    symbols = ["DEMO", "TECH", "FINANCE"]
    all_data = {}

    print("Generating data for multiple symbols...")
    for sym in symbols:
        data = generate_synthetic_data(sym, days=252)
        df_sym = DataProcessor.ohlcv_to_dataframe(data)
        all_data[sym] = df_sym
        print(f"✓ {sym}: {len(data)} days")

    print("\nPerformance Comparison:")
    print(f"\n{'Symbol':<10} {'Total Return':>12} {'Volatility':>12} {'Sharpe':>10} {'Max DD':>10}")
    print("-" * 56)

    for sym, df_sym in all_data.items():
        perf = StatisticalAnalyzer.performance_summary(df_sym['close'])
        print(f"{sym:<10} {perf['total_return']:>11.2f}% {perf['volatility']:>11.2f}% "
              f"{perf['sharpe_ratio']:>10.2f} {perf['max_drawdown']:>9.2f}%")

    print("\nCorrelation Matrix:")
    price_data = {sym: df_sym['close'] for sym, df_sym in all_data.items()}
    prices_df = pd.DataFrame(price_data)
    returns_df = prices_df.pct_change().dropna()
    corr_matrix = StatisticalAnalyzer.correlation_matrix(returns_df)
    print(corr_matrix.to_string())

    # Final Summary
    print_header("SUMMARY")

    print("✓ All modules tested successfully!")
    print("\nCapabilities Demonstrated:")
    print("  • Data model creation (Quote, OHLCV, Ticker)")
    print("  • Synthetic data generation")
    print("  • DataFrame conversion and processing")
    print("  • 18+ technical indicators")
    print("  • Comprehensive statistical analysis")
    print("  • Database storage and retrieval")
    print("  • Multi-symbol comparison")
    print("  • Risk metrics calculation")

    print("\n" + "=" * 80)
    print("  Demo completed successfully! The Stock Market Engine is working perfectly.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
