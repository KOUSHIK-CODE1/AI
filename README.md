# AI Stock Analyzer

An advanced stock analysis project built from the MACD crossover philosophy in
[`jmoussa/macd-stock-analyzer`](https://github.com/jmoussa/macd-stock-analyzer).
The original 12/26 EMA MACD calculation, 9-period signal line, `buy`/`sell`
decision logic, and recent-days mode summary are preserved, then extended with
technical indicators, machine learning, backtesting, CSV exports, and a
Streamlit dashboard.

> This project is for education and research only. It is not financial advice.

## Features

- Download OHLCV market data with `yfinance`
- Preserve the original MACD system:
  - EMA 12 minus EMA 26
  - 9-period EMA signal line
  - `buy` when MACD is above signal, `sell` otherwise
  - bullish and bearish crossover detection
  - mode of recent MACD decisions
- Add RSI, SMA 20, SMA 50, EMA 12, EMA 26, Bollinger Bands, ATR, Stochastic RSI,
  OBV, ADI, volume ratios, momentum, returns, and volatility
- Generate `Strong Buy`, `Buy`, `Hold`, `Sell`, and `Strong Sell` signals
- Train ML models for next-day direction:
  - Random Forest
  - Logistic Regression
  - XGBoost when installed
- Report model accuracy, confusion matrix, bullish probability, and latest trend
- Backtest a long-only trading strategy with capital, fees, win rate, Sharpe
  ratio, max drawdown, and portfolio value
- Visualize price, MACD, RSI, predictions, and strategy performance with Plotly
- Export indicator values, signals, ML predictions, backtest trades, metrics, and
  charts
- Compare multiple tickers from the dashboard

## Folder Structure

```text
AI-Stock-Analyzer/
├── app/
│   ├── __init__.py
│   ├── analyzer.py
│   ├── backtest.py
│   ├── dashboard.py
│   ├── indicators.py
│   ├── ml_model.py
│   ├── signals.py
│   └── utils.py
├── charts/
├── data/
├── models/
├── notebooks/
├── outputs/
├── main.py
├── README.md
└── requirements.txt
```

## Installation

Open VS Code in the project folder:

```bash
cd "C:\Users\koushik\OneDrive\Desktop\SNEAKER WEBSITE\AI-Stock-Analyzer(gpt)\AI-Stock-Analyzer"
code .
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.\.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Streamlit Dashboard

```bash
streamlit run app/dashboard.py
```

Use the sidebar to enter a ticker, period, interval, initial capital, and whether
to train ML models. Results are saved automatically into `outputs/`, `charts/`,
`data/`, and `models/`.

## Run the CLI Pipeline

Analyze the default stock list:

```bash
python main.py
```

Analyze selected tickers:

```bash
python main.py --tickers AAPL MSFT NVDA --period 5y --initial-capital 10000
```

Skip ML training for a faster run:

```bash
python main.py --tickers AAPL --period 2y --skip-ml
```

## Example Outputs

After running the dashboard or CLI, the project generates files like:

```text
data/AAPL_raw.csv
outputs/AAPL_indicators_signals.csv
outputs/AAPL_ml_predictions.csv
outputs/AAPL_backtest_equity.csv
outputs/AAPL_backtest_trades.csv
outputs/AAPL_backtest_metrics.csv
outputs/AAPL_feature_importance.csv
charts/AAPL_original_macd.png
models/AAPL_Random_Forest.joblib
```

## Screenshots

Add dashboard screenshots here after your first run:

```text
screenshots/dashboard_overview.png
screenshots/macd_chart.png
screenshots/backtest_results.png
```

## Core Modules

- `app/indicators.py` keeps the original MACD math and adds advanced indicators.
- `app/signals.py` keeps the original MACD `buy`/`sell` decision and adds a
  multi-factor signal score.
- `app/ml_model.py` trains and evaluates classification models for next-day
  direction.
- `app/backtest.py` simulates a long-only trading strategy.
- `app/analyzer.py` orchestrates download, indicators, signals, ML, backtesting,
  exports, and chart generation.
- `app/dashboard.py` provides the interactive Streamlit interface.

## Future Improvements

- Add optional LSTM forecasting when TensorFlow is available
- Add news sentiment scoring from a market news API
- Add Telegram or Discord alerts for new strong signals
- Add paper-trading broker integration
- Add portfolio-level risk controls and position sizing
