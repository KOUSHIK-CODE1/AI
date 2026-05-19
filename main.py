"""Command-line entry point for batch stock analysis."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.backtest import BacktestConfig
from app.analyzer import StockAnalyzer
from app.data_pipeline import SUPPORTED_TIMEFRAMES
from app.signals import SignalConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AI-powered stock analysis.")
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["AAPL", "MSFT", "AMZN", "GOOG", "NFLX"],
        help="Ticker symbols to analyze.",
    )
    parser.add_argument("--period", default="5y", help="yfinance period, such as 1y or 5y.")
    parser.add_argument(
        "--interval",
        default="1d",
        choices=SUPPORTED_TIMEFRAMES,
        help="Primary yfinance interval.",
    )
    parser.add_argument(
        "--timeframes",
        nargs="*",
        choices=SUPPORTED_TIMEFRAMES,
        help="Optional multi-timeframe run, such as --timeframes 5m 15m 1h 1d.",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=10_000.0,
        help="Starting cash for backtesting.",
    )
    parser.add_argument("--skip-ml", action="store_true", help="Skip ML training.")
    parser.add_argument("--no-sentiment", action="store_true", help="Disable news sentiment.")
    parser.add_argument(
        "--finbert",
        action="store_true",
        help="Use FinBERT/transformer sentiment when the optional runtime is installed.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=55.0,
        help="Minimum signal confidence for entries/exits.",
    )
    parser.add_argument(
        "--risk-per-trade",
        type=float,
        default=0.01,
        help="Fraction of capital risked per trade.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    analyzer = StockAnalyzer(
        signal_config=SignalConfig(min_signal_confidence=args.min_confidence),
        enable_sentiment=not args.no_sentiment,
        use_transformer_sentiment=args.finbert,
    )
    backtest_config = BacktestConfig(
        initial_capital=args.initial_capital,
        risk_per_trade=args.risk_per_trade,
        min_confidence=args.min_confidence,
    )
    intervals = args.timeframes or [args.interval]

    print("AI Stock Analyzer")
    print("-----------------")

    for ticker in args.tickers:
        for interval in intervals:
            try:
                run_ml = (not args.skip_ml) and interval == args.interval
                result = analyzer.analyze(
                    ticker=ticker,
                    period=args.period,
                    interval=interval,
                    initial_capital=args.initial_capital,
                    run_ml=run_ml,
                    export=True,
                    backtest_config=backtest_config,
                )
                latest = result.data.iloc[-1]
                ml_text = "skipped"
                if result.ml:
                    ml_text = (
                        f"{result.ml.latest_prediction} "
                        f"({result.ml.latest_probability * 100:.1f}%, "
                        f"F1 {result.ml.metrics['f1'] * 100:.1f}%, "
                        f"ROC-AUC {result.ml.metrics['roc_auc'] * 100:.1f}%)"
                    )

                print(f"\n{result.ticker} [{interval}]")
                print(f"  Close: ${latest['Close']:.2f}")
                print(f"  Original MACD latest: {result.macd_summary['latest_decision']}")
                print(
                    "  Original MACD mode "
                    f"({result.macd_summary['lookback_days']} bars): "
                    f"{result.macd_summary['mode_decision']}"
                )
                print(
                    "  Smart signal: "
                    f"{latest['Trade_Signal']} "
                    f"({latest['Signal_Confidence']:.0f}% confidence, "
                    f"score {latest['Signal_Score']:.0f})"
                )
                print(f"  ML trend: {ml_text}")
                print(
                    "  Backtest: "
                    f"{result.backtest.metrics['total_return_pct']:.2f}% return, "
                    f"{result.backtest.metrics['win_rate_pct']:.2f}% win rate, "
                    f"{result.backtest.metrics['profit_factor']:.2f} profit factor, "
                    f"{result.backtest.metrics['max_drawdown_pct']:.2f}% max drawdown"
                )
                print("  Exports:")
                for name, path in result.export_paths.items():
                    print(f"    {name}: {Path(path)}")
            except Exception as exc:
                print(f"\n{ticker.upper()} [{interval}]: failed - {exc}")


if __name__ == "__main__":
    main()
