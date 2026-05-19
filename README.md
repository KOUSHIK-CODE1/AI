# AI Stock Analyzer

An AI-powered quantitative trading analysis system for technical analysis,
next-candle prediction, confirmation-based signals, risk-managed backtesting,
news sentiment scoring, and Streamlit visualization.

This project is for education and research only. It is not financial advice, and
no model can guarantee profitable future trades. The app reports measured
backtest and ML metrics so strategy quality can be judged honestly.

## Highlights

- yfinance historical data pipeline with multi-ticker and multi-timeframe support
- Supported analysis timeframes: `5m`, `15m`, `1h`, `1d`
- Automatic OHLCV cleanup, duplicate removal, null repair, and processed dataset caching
- Advanced indicators: RSI, MACD, SMA20, SMA50, EMA, Bollinger Bands, ATR, VWAP, ADX, Supertrend
- Confirmation-based buy/sell engine with confidence scores and AI trade explanations
- ML classifiers for next-candle bullish/bearish movement:
  - Random Forest
  - XGBoost when installed
  - LightGBM when installed
  - Soft-voting ensemble when multiple models are available
- Engineered features for returns, momentum, volatility, volume change, trend strength, VWAP distance, and MA crossover distance
- Time-series train/test split, TimeSeriesSplit cross-validation, GridSearchCV tuning, and feature selection
- ML metrics: accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, feature importance
- Risk-aware backtesting with optional `backtrader` engine and pandas fallback
- Backtest metrics: win rate, Sharpe ratio, max drawdown, profit factor, average trade return, total return
- Risk management: ATR stop loss, trailing stop loss, take-profit by risk-reward, volatility position sizing, trade cooldowns
- News sentiment features using FinBERT/transformers when available, with deterministic lexicon fallback
- Streamlit dashboard with candlesticks, indicators, signal markers, confidence gauge, prediction probabilities, backtest stats, and live scanner

## Project Structure

```text
AI-Stock-Analyzer/
├── app/
│   ├── analyzer.py        # Orchestrates data, indicators, signals, ML, backtest, exports
│   ├── backtest.py        # Risk-managed backtesting engines and metrics
│   ├── dashboard.py       # Streamlit dashboard
│   ├── data_pipeline.py   # yfinance download, cleaning, caching, multi-timeframe data
│   ├── indicators.py      # Technical indicators and engineered features
│   ├── ml_model.py        # Advanced ML training, tuning, ensemble, metrics
│   ├── sentiment.py       # News sentiment scoring and sentiment features
│   ├── signals.py         # Confirmation-based trading signals
│   └── utils.py           # Shared paths, exports, logging, yfinance helpers
├── charts/
├── data/
│   └── processed/
├── models/
├── outputs/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

```bash
cd "C:\Users\koushik\OneDrive\Desktop\SNEAKER WEBSITE\AI-Stock-Analyzer(gpt)\AI-Stock-Analyzer"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

FinBERT sentiment needs a working transformer backend. If your environment does
not have one, the app automatically uses the built-in finance lexicon.

## Run Dashboard

```bash
streamlit run app/dashboard.py
```

## Run CLI

Analyze daily data:

```bash
python main.py --tickers AAPL MSFT NVDA --period 5y --interval 1d
```

Run multiple timeframes:

```bash
python main.py --tickers AAPL --timeframes 5m 15m 1h 1d --period 5y --skip-ml
```

Use stricter confidence and lower risk:

```bash
python main.py --tickers AAPL --min-confidence 65 --risk-per-trade 0.005
```

Disable sentiment:

```bash
python main.py --tickers AAPL --no-sentiment
```

## Signal Logic

BUY signals require multiple bullish confirmations such as:

- RSI below 35 and recovering
- MACD bullish confirmation
- Price above SMA50
- Volume above average
- ADX confirming trend strength
- Supertrend/VWAP support
- Optional positive news sentiment

SELL signals require bearish or weakening confirmations such as:

- RSI overbought
- MACD bearish confirmation
- Price below SMA20
- ADX bearish trend or weak trend
- Supertrend/VWAP breakdown
- Optional negative news sentiment

Every row receives a `Signal_Confidence` score, `Signal_Score`,
`Bullish_Confirmations`, `Bearish_Confirmations`, and compact trade explanation.

## Outputs

The pipeline exports CSVs, charts, and models into project folders:

```text
data/processed/*_processed.parquet
outputs/*_indicators_signals.csv
outputs/*_ml_predictions.csv
outputs/*_ml_metrics.csv
outputs/*_model_scores.csv
outputs/*_backtest_metrics.csv
outputs/*_backtest_trades.csv
outputs/*_news_sentiment.csv
charts/*_original_macd.png
models/*.joblib
```

## Notes On Accuracy

The system is built to improve prediction quality through stronger features,
cross-validation, hyperparameter tuning, and ensemble learning. It is also built
to reduce noisy trades through confirmation-based entries, confidence thresholds,
ATR stops, trailing stops, and position sizing. Actual accuracy and win rate
depend on ticker, timeframe, market regime, fees, and selected risk settings, so
the dashboard and CLI always show the measured values.
