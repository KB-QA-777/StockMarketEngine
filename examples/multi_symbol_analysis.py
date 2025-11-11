"""
Example: Multi-symbol analysis and comparison

This example demonstrates how to:
1. Fetch data for multiple symbols
2. Compare performance across symbols
3. Calculate correlation between assets
4. Visualize comparative metrics
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datetime import datetime, timedelta
import pandas as pd
from src.connectors.yahoo_finance import YahooFinanceConnector
from src.data.processor import DataProcessor
from src.analysis.statistics import StatisticalAnalyzer
from src.data.models import TimeInterval


def main():
    # Initialize connector
    connector = YahooFinanceConnector()

    # Define symbols to compare
    symbols = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']

    print("Multi-Symbol Analysis")
    print("=" * 80)
    print(f"Analyzing: {', '.join(symbols)}")
    print()

    # Fetch data for all symbols
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365)

    all_data = {}
    price_data = {}

    print("Fetching data...")
    for symbol in symbols:
        ohlcv_data = connector.get_ohlcv(
            symbol,
            interval=TimeInterval.ONE_DAY,
            start_date=start_date,
            end_date=end_date
        )

        if ohlcv_data:
            df = DataProcessor.ohlcv_to_dataframe(ohlcv_data)
            all_data[symbol] = df
            price_data[symbol] = df['close']
            print(f"  ✓ {symbol}: {len(df)} days")
        else:
            print(f"  ✗ {symbol}: No data")

    print()

    # Create combined price DataFrame
    prices_df = pd.DataFrame(price_data)
    returns_df = prices_df.pct_change().dropna()

    # Performance comparison
    print("PERFORMANCE COMPARISON (1 Year)")
    print("=" * 80)
    print()

    performance_data = []

    for symbol in symbols:
        if symbol not in all_data:
            continue

        df = all_data[symbol]
        perf = StatisticalAnalyzer.performance_summary(df['close'])

        performance_data.append({
            'Symbol': symbol,
            'Total Return': f"{perf['total_return']:.2f}%",
            'Annual Return': f"{perf['annualized_return']:.2f}%",
            'Volatility': f"{perf['volatility']:.2f}%",
            'Sharpe': f"{perf['sharpe_ratio']:.2f}",
            'Max DD': f"{perf['max_drawdown']:.2f}%",
        })

    perf_df = pd.DataFrame(performance_data)
    print(perf_df.to_string(index=False))
    print()

    # Correlation analysis
    print("CORRELATION MATRIX")
    print("=" * 80)
    print()

    corr_matrix = StatisticalAnalyzer.correlation_matrix(returns_df)
    print(corr_matrix.round(3))
    print()

    # Find most and least correlated pairs
    print("CORRELATION INSIGHTS")
    print("-" * 80)

    # Get upper triangle of correlation matrix (excluding diagonal)
    corr_pairs = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            if symbols[i] in returns_df.columns and symbols[j] in returns_df.columns:
                corr = corr_matrix.loc[symbols[i], symbols[j]]
                corr_pairs.append((symbols[i], symbols[j], corr))

    # Sort by correlation
    corr_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

    print("\nMost Correlated Pairs:")
    for i in range(min(3, len(corr_pairs))):
        s1, s2, corr = corr_pairs[i]
        print(f"  {s1} - {s2}: {corr:.3f}")

    print("\nLeast Correlated Pairs:")
    for i in range(min(3, len(corr_pairs))):
        s1, s2, corr = corr_pairs[-(i+1)]
        print(f"  {s1} - {s2}: {corr:.3f}")

    print()

    # Risk-Return scatter data
    print("RISK-RETURN PROFILE")
    print("=" * 80)
    print()

    risk_return_data = []

    for symbol in symbols:
        if symbol not in all_data:
            continue

        df = all_data[symbol]
        symbol_returns = df['close'].pct_change().dropna()

        annual_return = ((df['close'].iloc[-1] / df['close'].iloc[0]) ** (252 / len(df)) - 1) * 100
        volatility = StatisticalAnalyzer.volatility(symbol_returns, annualize=True) * 100
        sharpe = StatisticalAnalyzer.sharpe_ratio(symbol_returns)

        risk_return_data.append({
            'Symbol': symbol,
            'Return (%)': f"{annual_return:.2f}",
            'Risk (%)': f"{volatility:.2f}",
            'Sharpe': f"{sharpe:.2f}",
            'Risk/Return': f"{volatility/annual_return if annual_return != 0 else 0:.2f}"
        })

    rr_df = pd.DataFrame(risk_return_data)
    print(rr_df.to_string(index=False))
    print()

    # Best performer
    print("HIGHLIGHTS")
    print("-" * 80)

    best_return = max(performance_data, key=lambda x: float(x['Total Return'].rstrip('%')))
    print(f"Best Return: {best_return['Symbol']} ({best_return['Total Return']})")

    lowest_vol = min(performance_data, key=lambda x: float(x['Volatility'].rstrip('%')))
    print(f"Lowest Volatility: {lowest_vol['Symbol']} ({lowest_vol['Volatility']})")

    best_sharpe = max(performance_data, key=lambda x: float(x['Sharpe']))
    print(f"Best Sharpe Ratio: {best_sharpe['Symbol']} ({best_sharpe['Sharpe']})")

    print("\nAnalysis complete!")


if __name__ == "__main__":
    main()
