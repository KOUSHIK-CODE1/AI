# System Design Document

# AI Stock Analyzer

## Project Type

AI-powered stock market analysis and prediction system

## Technology Stack

Python, Streamlit, Pandas, NumPy, yfinance, Plotly, Scikit-learn, XGBoost, LightGBM, technical analysis indicators, backtesting, and optional sentiment analysis.

## Intended Use

College project submission, viva explanation, internship portfolio, project report, and software engineering documentation.

---

## 1. Introduction

### 1.1 Project Description

AI Stock Analyzer is an AI-powered stock market analysis and prediction system designed to help users analyze historical stock price data, calculate technical indicators, generate buy/sell signals, predict future market direction, and evaluate trading strategies through backtesting.

The system is built using Python and Streamlit. It collects stock market data from financial APIs such as Yahoo Finance through the `yfinance` library. The data is cleaned, processed, enriched with technical indicators, transformed into machine learning features, and used to train prediction models. The final results are displayed in an interactive dashboard containing candlestick charts, technical indicator visualizations, prediction confidence, signal markers, and backtest statistics.

The project combines three major areas:

| Area | Role in Project |
|---|---|
| Technical Analysis | Uses indicators such as RSI, MACD, SMA, EMA, Bollinger Bands, ATR, VWAP, ADX, and Supertrend |
| Machine Learning | Predicts next-day or next-candle bullish/bearish stock movement |
| Backtesting | Tests the strategy on historical data to evaluate win rate, returns, drawdown, and risk |

### 1.2 Main Objective

The main objective of AI Stock Analyzer is to provide a professional stock analysis platform that reduces noisy trading signals and improves decision-making by combining technical indicators, machine learning predictions, sentiment analysis, and risk-managed backtesting.

The system aims to:

- Fetch historical stock data automatically.
- Support analysis of multiple tickers.
- Calculate advanced technical indicators.
- Generate confirmation-based buy/sell signals.
- Train machine learning models to predict market direction.
- Evaluate model performance using accuracy, precision, recall, F1-score, and ROC-AUC.
- Backtest trading strategies using historical data.
- Display results in a beginner-friendly but professional Streamlit dashboard.

### 1.3 Problem Statement

Stock market prediction is difficult because price movements are influenced by many factors such as market sentiment, economic conditions, news, institutional activity, volatility, and global events. Traditional single-indicator trading strategies often generate false buy/sell signals, especially in sideways or highly volatile markets.

The problem addressed by this project is:

> To design and implement an AI-powered stock analysis system that can collect stock market data, process it, calculate technical indicators, generate high-confidence trade signals, train machine learning models, and backtest strategies to support better market analysis and prediction.

### 1.4 Scope of the Project

The project focuses on analysis and research. It does not directly place real-money trades. The system can be extended later for paper trading or broker integration.

Included in scope:

- Historical stock data analysis
- Multi-timeframe analysis
- Technical indicator calculation
- ML-based bullish/bearish prediction
- Signal confidence scoring
- Backtesting
- Dashboard visualization
- Optional news sentiment scoring

Not included in current scope:

- Guaranteed prediction accuracy
- Real-time exchange-grade data feed
- Direct broker order placement
- Financial advisory decisions

---

## 2. System Overview

### 2.1 Overall System Summary

AI Stock Analyzer follows a layered architecture. Each layer has a specific responsibility, making the system modular, maintainable, and easy to extend.

The high-level workflow is:

1. User enters ticker symbol and configuration in the Streamlit dashboard or CLI.
2. System downloads stock data from Yahoo Finance using `yfinance`.
3. Data is cleaned and stored as raw and processed datasets.
4. Technical indicators are calculated.
5. Feature engineering prepares data for machine learning.
6. ML models are trained and evaluated.
7. Prediction engine generates bullish/bearish probability.
8. Signal engine combines technical confirmations into buy/sell/hold signals.
9. Backtesting engine simulates strategy performance on historical data.
10. Dashboard displays charts, metrics, predictions, and trade signals.

### 2.2 User Interaction

Users interact with the system through two interfaces:

| Interface | Description |
|---|---|
| Streamlit Dashboard | Interactive web dashboard for stock analysis, charts, prediction, and backtest metrics |
| CLI Pipeline | Command-line execution for batch analysis and CSV/model exports |

In the dashboard, the user can:

- Enter a stock ticker such as `AAPL`, `MSFT`, `NVDA`, or `TSLA`.
- Select period and timeframe.
- Enable or disable machine learning.
- Enable or disable sentiment analysis.
- Adjust risk settings such as confidence threshold and risk per trade.
- View candlestick charts, indicators, ML predictions, and backtest results.
- Download generated CSV outputs.

### 2.3 Stock Prediction Workflow

The prediction workflow converts historical stock data into a machine learning prediction.

```text
Stock Ticker
    |
    v
Download Historical OHLCV Data
    |
    v
Clean Missing Data and Normalize Columns
    |
    v
Calculate Technical Indicators
    |
    v
Generate ML Features
    |
    v
Create Target Variable
    |
    v
Train ML Models
    |
    v
Evaluate Models
    |
    v
Generate Prediction Probability
    |
    v
Display Bullish/Bearish Forecast
```

The target variable is usually:

```text
If next candle close > current candle close:
    Target = 1, Bullish
Else:
    Target = 0, Bearish
```

---

## 3. System Architecture

### 3.1 Architecture Style

The project uses a modular layered architecture. Each module performs a separate responsibility and communicates with other modules through structured Pandas DataFrames and result objects.

This design improves:

- Code readability
- Debugging
- Reusability
- Testability
- Extensibility

### 3.2 High-Level Architecture Diagram

```text
                         +----------------------+
                         |        User          |
                         | Streamlit / CLI      |
                         +----------+-----------+
                                    |
                                    v
                         +----------------------+
                         |  Application Layer   |
                         |  StockAnalyzer       |
                         +----------+-----------+
                                    |
            +-----------------------+-----------------------+
            |                       |                       |
            v                       v                       v
 +--------------------+   +--------------------+   +--------------------+
 | Data Collection    |   | Sentiment Analysis |   | Configuration      |
 | yfinance API       |   | News Headlines     |   | Risk / ML Settings |
 +---------+----------+   +---------+----------+   +--------------------+
           |                        |
           v                        v
 +--------------------------------------------------------------+
 |                    Data Processing Layer                     |
 | Cleaning, null handling, OHLCV normalization, caching         |
 +------------------------------+-------------------------------+
                                |
                                v
 +--------------------------------------------------------------+
 |                  Technical Analysis Layer                    |
 | RSI, MACD, SMA, EMA, Bollinger Bands, ATR, VWAP, ADX,        |
 | Supertrend, momentum, volatility, volume features            |
 +------------------------------+-------------------------------+
                                |
                  +-------------+-------------+
                  |                           |
                  v                           v
 +------------------------------+   +------------------------------+
 | Machine Learning Layer       |   | Signal Generation Layer      |
 | RF, XGBoost, LightGBM,       |   | Confirmation-based signals   |
 | Ensemble, feature selection  |   | Buy/Sell/Hold + confidence   |
 +--------------+---------------+   +--------------+---------------+
                |                                  |
                v                                  v
 +------------------------------+   +------------------------------+
 | Prediction Engine            |   | Backtesting Engine           |
 | Bullish/Bearish probability  |   | Win rate, Sharpe, drawdown   |
 +--------------+---------------+   +--------------+---------------+
                |                                  |
                +----------------+-----------------+
                                 |
                                 v
 +--------------------------------------------------------------+
 |                    Visualization/UI Layer                    |
 | Streamlit dashboard, Plotly charts, tables, exports           |
 +--------------------------------------------------------------+
```

### 3.3 Layer-Wise Explanation

#### 3.3.1 Data Collection Layer

The Data Collection Layer fetches historical stock price data using the `yfinance` library. The data includes open, high, low, close, adjusted close, and volume values.

Supported timeframes:

| Timeframe | Purpose |
|---|---|
| `5m` | Short-term intraday analysis |
| `15m` | Intraday trend confirmation |
| `1h` | Swing/intraday market structure |
| `1d` | Daily long-term analysis |

#### 3.3.2 Data Processing Layer

This layer cleans and standardizes stock data before it is used by technical indicators or machine learning models.

Processing tasks include:

- Removing duplicate timestamps
- Sorting by date
- Standardizing column names
- Converting values to numeric format
- Forward/backward filling missing OHLC values
- Replacing missing volume with zero
- Saving raw and processed datasets

#### 3.3.3 Technical Analysis Layer

This layer calculates market indicators used to understand momentum, trend, volatility, and volume behavior.

Examples:

- RSI for momentum and overbought/oversold detection
- MACD for trend momentum
- SMA and EMA for trend direction
- Bollinger Bands for volatility
- ATR for risk and stop-loss calculation
- VWAP for price-volume benchmark
- ADX for trend strength
- Supertrend for trend-following confirmation

#### 3.3.4 Machine Learning Layer

The ML layer transforms stock market data into features and trains classification models to predict whether the next candle is bullish or bearish.

Models include:

- Random Forest
- XGBoost
- LightGBM
- Optional LSTM for future sequence modeling

#### 3.3.5 Prediction Engine

The Prediction Engine generates:

- Bullish probability
- Bearish probability
- Final predicted class
- Prediction confidence

The prediction is displayed in the dashboard and exported as CSV.

#### 3.3.6 Backtesting Engine

The Backtesting Engine tests historical strategy performance. It simulates buy and sell decisions using generated signals and risk management logic.

It calculates:

- Total return
- Win rate
- Sharpe ratio
- Maximum drawdown
- Profit factor
- Average trade return
- Trade count

#### 3.3.7 Visualization/UI Layer

The UI layer is built using Streamlit and Plotly. It provides a clean dashboard where users can analyze market data interactively.

Main UI components:

- Candlestick chart
- Buy/sell markers
- Technical indicator charts
- Prediction confidence gauge
- ML performance tables
- Backtest statistics
- Live signal scanner

---

## 4. Data Flow Diagram

### 4.1 Level 0 DFD

The Level 0 DFD represents the system as a single process.

```text
 +----------------+
 |      User      |
 +--------+-------+
          |
          | Ticker, timeframe, settings
          v
 +----------------------------+
 |     AI Stock Analyzer      |
 | Stock analysis, ML,        |
 | prediction, backtesting    |
 +-------------+--------------+
               |
               | Stock data request
               v
 +----------------------------+
 | Stock Market API           |
 | Yahoo Finance / yfinance   |
 +-------------+--------------+
               |
               | Historical OHLCV data
               v
 +----------------------------+
 |     AI Stock Analyzer      |
 +-------------+--------------+
               |
               | Charts, predictions, signals, metrics
               v
 +----------------+
 |      User      |
 +----------------+
```

### 4.2 Level 1 DFD

The Level 1 DFD expands the internal system processes.

```text
 +----------------+
 |      User      |
 +--------+-------+
          |
          | Ticker, interval, period, risk settings
          v
 +------------------------+
 | 1. Data Collection     |
 | yfinance API           |
 +-----------+------------+
             |
             | Raw OHLCV data
             v
 +------------------------+
 | 2. Data Processing     |
 | clean, normalize,      |
 | handle missing values  |
 +-----------+------------+
             |
             | Clean stock dataset
             v
 +------------------------+
 | 3. Technical Analysis  |
 | indicators and signals |
 +-----------+------------+
             |
             | Indicator-enriched dataset
             v
 +------------------------+        +------------------------+
 | 4. Feature Engineering |------->| 5. ML Prediction       |
 | returns, momentum,     |        | train, evaluate,       |
 | volatility, volume     |        | predict probability    |
 +-----------+------------+        +-----------+------------+
             |                                 |
             | Indicator signals              | Prediction result
             v                                 v
 +------------------------+        +------------------------+
 | 6. Signal Generation   |<-------| Prediction Engine      |
 | Buy/Sell/Hold +        |        | bullish/bearish score  |
 | confidence             |        +------------------------+
 +-----------+------------+
             |
             | Trade signals
             v
 +------------------------+
 | 7. Backtesting Engine  |
 | simulate strategy      |
 +-----------+------------+
             |
             | Metrics and trade history
             v
 +------------------------+
 | 8. Dashboard/UI        |
 | charts, tables, export |
 +-----------+------------+
             |
             v
 +----------------+
 |      User      |
 +----------------+
```

### 4.3 Data Store View

```text
 +---------------------+
 | Raw Data Store      |
 | data/*_raw.csv      |
 +----------+----------+
            |
            v
 +---------------------+
 | Processed Data      |
 | data/processed/     |
 +----------+----------+
            |
            v
 +---------------------+
 | Output Reports      |
 | outputs/*.csv       |
 +----------+----------+
            |
            v
 +---------------------+
 | Saved Models        |
 | models/*.joblib     |
 +---------------------+
```

---

## 5. Modules Description

### 5.1 Data Collection Module

| Field | Description |
|---|---|
| Purpose | Collect historical stock market data from Yahoo Finance |
| Input | Stock ticker, period, interval |
| Process | Calls yfinance API, downloads OHLCV data, flattens columns |
| Output | Raw stock price DataFrame |

Detailed explanation:

The Data Collection Module is responsible for retrieving historical data for selected stock tickers. The user provides the ticker symbol and timeframe. The module sends a request to Yahoo Finance through the `yfinance` package and receives OHLCV data.

Example OHLCV fields:

| Column | Meaning |
|---|---|
| Open | Opening price of the candle |
| High | Highest price during the candle |
| Low | Lowest price during the candle |
| Close | Closing price of the candle |
| Volume | Number of shares traded |

### 5.2 Feature Engineering Module

| Field | Description |
|---|---|
| Purpose | Convert raw stock data into ML-ready features |
| Input | Clean OHLCV data and technical indicators |
| Process | Calculates returns, volatility, momentum, volume change, trend strength |
| Output | Feature matrix for ML model training |

Feature examples:

| Feature | Meaning |
|---|---|
| Daily_Return | Percentage change in close price |
| Momentum_5 | 5-period price momentum |
| Volatility_20 | 20-period rolling volatility |
| Volume_Change | Percentage change in volume |
| MA_Crossover_Distance | Distance between SMA20 and SMA50 |
| VWAP_Distance | Price distance from VWAP |
| ATR_Pct | ATR as a percentage of price |

### 5.3 Technical Indicator Module

| Field | Description |
|---|---|
| Purpose | Calculate technical analysis indicators |
| Input | Clean OHLCV data |
| Process | Applies mathematical formulas for trend, momentum, volatility, and volume |
| Output | Indicator-enriched DataFrame |

Indicators calculated:

- RSI
- MACD
- SMA20
- SMA50
- EMA
- Bollinger Bands
- ATR
- VWAP
- ADX
- Supertrend

### 5.4 ML Prediction Module

| Field | Description |
|---|---|
| Purpose | Predict next-candle bullish/bearish movement |
| Input | Engineered features and target variable |
| Process | Train/test split, GridSearchCV, feature selection, model training |
| Output | Prediction label, probabilities, evaluation metrics |

The ML module trains multiple models and selects the best model based on performance metrics such as F1-score, ROC-AUC, and accuracy.

### 5.5 Signal Generation Module

| Field | Description |
|---|---|
| Purpose | Generate reliable Buy/Sell/Hold signals |
| Input | Technical indicators, sentiment score, trend conditions |
| Process | Uses confirmation-based rules and confidence scoring |
| Output | Trade signal, confidence score, signal reason |

Instead of using a single indicator, the signal engine combines multiple conditions:

BUY confirmations:

- RSI recovering from oversold zone
- MACD bullish confirmation
- Price above SMA50
- Volume above average
- ADX confirms trend strength
- Supertrend is bullish
- Price is above VWAP

SELL confirmations:

- RSI overbought
- MACD bearish confirmation
- Price below SMA20
- Weak trend detected
- ADX bearish trend
- Supertrend bearish
- Price below VWAP

### 5.6 Backtesting Module

| Field | Description |
|---|---|
| Purpose | Test trading strategy on historical data |
| Input | Historical prices, trade signals, risk settings |
| Process | Simulates entries, exits, stops, take-profit, trailing stop |
| Output | Equity curve, trades, performance metrics |

The backtesting module helps check whether the strategy would have performed well historically.

### 5.7 Dashboard/UI Module

| Field | Description |
|---|---|
| Purpose | Provide interactive user interface |
| Input | Analysis result, predictions, backtest metrics |
| Process | Uses Streamlit and Plotly to display charts and tables |
| Output | Web dashboard |

Dashboard features:

- Ticker input
- Timeframe selection
- Candlestick chart
- Indicator charts
- Buy/sell markers
- Prediction confidence
- Backtest metrics
- Export buttons

---

## 6. Technologies Used

### 6.1 Frontend Technologies

| Technology | Purpose |
|---|---|
| Streamlit | Web dashboard framework |
| Plotly | Interactive charts |
| HTML/CSS through Streamlit | Layout and display |

### 6.2 Backend Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Joblib | Model saving/loading |
| pathlib | File and folder management |

### 6.3 Machine Learning Technologies

| Technology | Purpose |
|---|---|
| Scikit-learn | ML models, metrics, GridSearchCV, feature selection |
| Random Forest | Tree-based classification model |
| XGBoost | Gradient boosting classifier |
| LightGBM | Fast gradient boosting classifier |
| TensorFlow | Optional LSTM/deep learning extension |

### 6.4 Visualization Technologies

| Technology | Purpose |
|---|---|
| Plotly Candlestick | OHLC price chart |
| Plotly Scatter | Technical indicator lines |
| Plotly Bar | MACD histogram |
| Streamlit Metrics | KPI cards |
| Streamlit DataFrame | Tables and reports |

### 6.5 APIs

| API/Source | Purpose |
|---|---|
| Yahoo Finance | Historical stock price data |
| yfinance | Python wrapper for Yahoo Finance |
| Yahoo Finance News | Optional headline sentiment |

### 6.6 Libraries

| Library | Usage |
|---|---|
| pandas | DataFrame processing |
| numpy | Arrays and mathematical operations |
| yfinance | Stock data download |
| ta | Technical indicators |
| streamlit | Dashboard |
| plotly | Charts |
| scikit-learn | ML pipeline |
| xgboost | Advanced classifier |
| lightgbm | Advanced classifier |
| transformers | Optional FinBERT sentiment |
| backtrader | Optional backtesting engine |
| pyarrow | Efficient Parquet storage |

---

## 7. Machine Learning Pipeline

### 7.1 ML Pipeline Overview

The machine learning pipeline predicts whether the next stock candle will be bullish or bearish.

```text
Clean Stock Data
      |
      v
Technical Indicators
      |
      v
Feature Engineering
      |
      v
Target Variable Creation
      |
      v
Time-Series Train/Test Split
      |
      v
Feature Selection
      |
      v
Hyperparameter Tuning
      |
      v
Model Training
      |
      v
Evaluation
      |
      v
Prediction Probability
```

### 7.2 Data Preprocessing

Before training, the system performs preprocessing:

- Converts all features to numeric values.
- Replaces infinite values with missing values.
- Handles missing values using median imputation.
- Removes constant features.
- Sorts data chronologically.
- Creates a target variable from next-candle price movement.

### 7.3 Train-Test Split

Since stock market data is time-series data, random splitting is avoided. The model is trained on older data and tested on newer data.

```text
Historical Data Timeline

|---------------- Training Data ----------------|---- Testing Data ----|
Older data                                             Newer data
```

This prevents future information from leaking into the training data.

### 7.4 Feature Engineering

Important ML features include:

| Feature Category | Examples |
|---|---|
| Momentum | RSI, MACD histogram, Momentum_5, Momentum_10 |
| Trend | SMA20, SMA50, EMA20, EMA50, ADX |
| Volatility | ATR, ATR_Pct, Bollinger Band width, Volatility_20 |
| Volume | Volume_Ratio, Volume_Change |
| Price Position | Close_to_SMA20, Close_to_SMA50, VWAP_Distance |
| Sentiment | News_Sentiment, Headline_Count |

### 7.5 Model Training

The system trains multiple classification models.

#### Random Forest

Random Forest is an ensemble learning model that combines multiple decision trees. It is useful because it can handle non-linear relationships and noisy market data.

Advantages:

- Handles complex feature interactions
- Reduces overfitting compared to a single decision tree
- Provides feature importance

#### XGBoost

XGBoost is a gradient boosting algorithm that builds trees sequentially. Each new tree attempts to correct the errors of previous trees.

Advantages:

- High performance on structured data
- Handles non-linear patterns
- Often performs well in financial classification tasks

#### LightGBM

LightGBM is another gradient boosting model designed for speed and efficiency.

Advantages:

- Fast training
- Good performance on large datasets
- Supports feature importance

#### Optional LSTM

LSTM stands for Long Short-Term Memory. It is a recurrent neural network architecture suitable for sequence data.

Potential use in future:

- Learn temporal price patterns
- Use sequence windows instead of single-row features
- Predict next-candle movement using historical sequences

### 7.6 Hyperparameter Tuning

The system uses GridSearchCV with TimeSeriesSplit. This searches multiple parameter combinations and selects the best configuration.

Example parameters:

| Model | Tuned Parameters |
|---|---|
| Random Forest | number of trees, max depth, min samples per leaf |
| XGBoost | estimators, max depth, learning rate, subsample |
| LightGBM | estimators, learning rate, number of leaves |

### 7.7 Evaluation Metrics

| Metric | Meaning |
|---|---|
| Accuracy | Percentage of correct predictions |
| Precision | How many predicted bullish cases were actually bullish |
| Recall | How many actual bullish cases were detected |
| F1-score | Balance between precision and recall |
| ROC-AUC | Ability to separate bullish and bearish classes |
| Confusion Matrix | Shows true/false positive and negative predictions |

Confusion matrix format:

```text
                       Predicted Bearish    Predicted Bullish
Actual Bearish              TN                    FP
Actual Bullish              FN                    TP
```

---

## 8. Technical Indicators

### 8.1 RSI - Relative Strength Index

RSI measures momentum and identifies overbought or oversold conditions.

Formula:

```text
RS = Average Gain / Average Loss

RSI = 100 - (100 / (1 + RS))
```

Interpretation:

| RSI Value | Meaning |
|---|---|
| RSI < 30 | Oversold condition |
| RSI < 35 and recovering | Possible bullish reversal |
| RSI > 70 | Overbought condition |

Purpose in project:

- Detect momentum reversal
- Support buy/sell confirmation
- Provide ML feature

### 8.2 MACD - Moving Average Convergence Divergence

MACD measures trend momentum using two exponential moving averages.

Formula:

```text
EMA12 = 12-period exponential moving average
EMA26 = 26-period exponential moving average

MACD = EMA12 - EMA26
Signal Line = 9-period EMA of MACD
MACD Histogram = MACD - Signal Line
```

Interpretation:

| Condition | Meaning |
|---|---|
| MACD crosses above Signal Line | Bullish crossover |
| MACD crosses below Signal Line | Bearish crossover |
| Histogram rising | Momentum improving |
| Histogram falling | Momentum weakening |

Purpose in project:

- Generate momentum confirmation
- Preserve original MACD buy/sell logic
- Support signal confidence scoring

### 8.3 SMA - Simple Moving Average

SMA calculates the average closing price over a fixed period.

Formula:

```text
SMA = Sum of closing prices over N periods / N
```

Examples:

```text
SMA20 = 20-period average close
SMA50 = 50-period average close
```

Purpose in project:

- Detect trend direction
- Compare short-term and medium-term price behavior
- Confirm whether price is above or below trend

### 8.4 EMA - Exponential Moving Average

EMA gives more weight to recent prices.

Formula:

```text
EMA_today = Price_today * alpha + EMA_yesterday * (1 - alpha)

alpha = 2 / (N + 1)
```

Purpose in project:

- Used in MACD calculation
- Detect recent trend changes faster than SMA

### 8.5 Bollinger Bands

Bollinger Bands measure volatility around a moving average.

Formula:

```text
Middle Band = SMA20
Upper Band = SMA20 + 2 * Standard Deviation
Lower Band = SMA20 - 2 * Standard Deviation
```

Interpretation:

| Condition | Meaning |
|---|---|
| Price near upper band | Price may be overextended |
| Price near lower band | Price may be oversold |
| Bands expanding | Volatility increasing |
| Bands contracting | Volatility decreasing |

Purpose in project:

- Measure volatility
- Provide price-position feature
- Help identify overextended moves

### 8.6 ATR - Average True Range

ATR measures market volatility.

True Range:

```text
TR = max(
    High - Low,
    abs(High - Previous Close),
    abs(Low - Previous Close)
)

ATR = Average True Range over N periods
```

Purpose in project:

- Dynamic stop-loss calculation
- Trailing stop calculation
- Volatility-based position sizing

### 8.7 VWAP - Volume Weighted Average Price

VWAP calculates the average price weighted by volume.

Formula:

```text
Typical Price = (High + Low + Close) / 3

VWAP = Sum(Typical Price * Volume) / Sum(Volume)
```

Interpretation:

| Condition | Meaning |
|---|---|
| Price above VWAP | Bullish intraday bias |
| Price below VWAP | Bearish intraday bias |

Purpose in project:

- Add volume-aware trend confirmation
- Improve signal quality
- Provide ML feature

### 8.8 ADX - Average Directional Index

ADX measures trend strength.

Interpretation:

| ADX Value | Meaning |
|---|---|
| Below 20 | Weak or sideways trend |
| Above 20 | Developing trend |
| Above 25 | Strong trend |

Purpose in project:

- Avoid false signals in weak markets
- Confirm strong bullish or bearish trends

### 8.9 Supertrend

Supertrend is a trend-following indicator based on ATR.

Basic formula:

```text
HL2 = (High + Low) / 2

Upper Band = HL2 + Multiplier * ATR
Lower Band = HL2 - Multiplier * ATR
```

Purpose in project:

- Confirm bullish or bearish trend direction
- Support buy/sell signal validation

---

## 9. Backtesting System

### 9.1 Purpose of Backtesting

Backtesting evaluates how a trading strategy would have performed in the past. It helps determine whether a strategy has historical potential before considering live usage.

In AI Stock Analyzer, backtesting uses historical stock prices and generated trade signals to simulate buying, selling, stop-losses, take-profit exits, and trailing stops.

### 9.2 Backtesting Workflow

```text
Historical Data
      |
      v
Technical Indicators
      |
      v
Trade Signals
      |
      v
Risk Rules
      |
      v
Simulated Trades
      |
      v
Equity Curve
      |
      v
Performance Metrics
```

### 9.3 Trade Entry Logic

A buy trade is opened only when:

- Signal is Buy or Strong Buy
- Signal confidence is above threshold
- Trade cooldown period is satisfied
- Position is not already open
- Position size is allowed by risk rules

### 9.4 Trade Exit Logic

A trade can be closed by:

- Stop-loss
- Take-profit
- Trailing stop
- Sell or Strong Sell signal

### 9.5 Win Rate Calculation

Win rate shows the percentage of profitable closed trades.

Formula:

```text
Win Rate = Winning Trades / Total Closed Trades * 100
```

Example:

```text
If 12 trades are closed and 7 are profitable:

Win Rate = 7 / 12 * 100 = 58.33%
```

### 9.6 Sharpe Ratio

Sharpe ratio measures risk-adjusted return.

Formula:

```text
Sharpe Ratio = (Average Portfolio Return - Risk Free Rate) / Standard Deviation of Returns
```

Annualized form:

```text
Sharpe = Mean Period Return / Std Period Return * sqrt(Periods Per Year)
```

Interpretation:

| Sharpe Ratio | Meaning |
|---|---|
| Below 1 | Weak risk-adjusted performance |
| 1 to 2 | Good |
| Above 2 | Very good |

### 9.7 Maximum Drawdown

Maximum drawdown measures the largest decline from portfolio peak to trough.

Formula:

```text
Drawdown = Portfolio Value / Previous Peak - 1
```

Purpose:

- Shows worst historical loss period
- Helps measure strategy risk
- Important for real-world trading systems

### 9.8 Profit Factor

Profit factor compares total profit to total loss.

Formula:

```text
Profit Factor = Gross Profit / Gross Loss
```

Interpretation:

| Profit Factor | Meaning |
|---|---|
| Below 1 | Losing strategy |
| 1 to 1.5 | Slightly profitable |
| Above 1.5 | Stronger historical result |

### 9.9 Risk Management

Risk management features:

| Feature | Purpose |
|---|---|
| ATR Stop Loss | Dynamic stop based on volatility |
| Trailing Stop | Protects profit as price moves favorably |
| Take Profit | Locks profit at a defined risk-reward ratio |
| Risk Per Trade | Controls maximum capital risked per trade |
| Max Position Size | Prevents overexposure |
| Trade Cooldown | Prevents overtrading |

---

## 10. Database Design

The current project can work with CSV and Parquet files. However, a database can be added for production-level storage.

### 10.1 SQLite Design

SQLite is suitable for local desktop projects, college demonstrations, and lightweight deployments.

#### Table: stocks

| Column | Type | Description |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique stock ID |
| ticker | TEXT | Stock symbol |
| company_name | TEXT | Company name |
| exchange | TEXT | Stock exchange |
| created_at | DATETIME | Record creation time |

#### Table: stock_prices

| Column | Type | Description |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique record ID |
| ticker | TEXT | Stock symbol |
| timestamp | DATETIME | Candle time |
| interval | TEXT | Timeframe |
| open | REAL | Open price |
| high | REAL | High price |
| low | REAL | Low price |
| close | REAL | Close price |
| volume | REAL | Trading volume |

#### Table: indicators

| Column | Type | Description |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique indicator row |
| ticker | TEXT | Stock symbol |
| timestamp | DATETIME | Candle time |
| rsi | REAL | RSI value |
| macd | REAL | MACD value |
| signal_line | REAL | MACD signal line |
| sma20 | REAL | SMA20 |
| sma50 | REAL | SMA50 |
| atr | REAL | ATR |
| vwap | REAL | VWAP |
| adx | REAL | ADX |

#### Table: predictions

| Column | Type | Description |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique prediction ID |
| ticker | TEXT | Stock symbol |
| timestamp | DATETIME | Prediction time |
| model_name | TEXT | ML model used |
| prediction | TEXT | Bullish or Bearish |
| bullish_probability | REAL | Bullish probability |
| bearish_probability | REAL | Bearish probability |

#### Table: backtest_results

| Column | Type | Description |
|---|---|---|
| id | INTEGER PRIMARY KEY | Unique result ID |
| ticker | TEXT | Stock symbol |
| strategy_name | TEXT | Strategy name |
| total_return | REAL | Total return percentage |
| win_rate | REAL | Win rate percentage |
| sharpe_ratio | REAL | Sharpe ratio |
| max_drawdown | REAL | Maximum drawdown |
| profit_factor | REAL | Profit factor |

### 10.2 MongoDB Design

MongoDB is useful when storing flexible document-based data such as nested predictions, model metadata, or sentiment results.

#### Collection: stock_analysis

```json
{
  "ticker": "AAPL",
  "interval": "1d",
  "analysis_date": "2026-05-19",
  "latest_price": 297.45,
  "technical_indicators": {
    "rsi": 58.2,
    "macd": 2.14,
    "sma20": 289.7,
    "sma50": 281.3,
    "atr": 4.8,
    "adx": 24.5
  },
  "signal": {
    "trade_signal": "Hold",
    "confidence": 50.0,
    "reason": "MACD bullish confirmation, price above SMA50"
  },
  "prediction": {
    "model": "Random Forest",
    "label": "Bullish",
    "bullish_probability": 0.61
  },
  "backtest": {
    "win_rate": 55.2,
    "total_return": 8.7,
    "max_drawdown": -4.1,
    "profit_factor": 1.43
  }
}
```

### 10.3 File-Based Storage Used in Current Project

The current implementation stores results in project folders:

| Folder | Purpose |
|---|---|
| `data/` | Raw stock data |
| `data/processed/` | Clean processed datasets |
| `outputs/` | CSV reports |
| `charts/` | Generated charts |
| `models/` | Saved ML models |

---

## 11. User Interface Design

### 11.1 Dashboard Overview

The UI is built using Streamlit. It is designed for simple interaction and clear visualization.

Dashboard sections:

| Section | Description |
|---|---|
| Sidebar | User inputs and configuration |
| Overview | Latest price, signal, confidence, candlestick chart |
| Technicals | MACD, RSI, ADX, VWAP, Supertrend charts |
| ML | Model metrics, prediction probabilities, feature importance |
| Backtest | Strategy performance and trade history |
| Scanner | Multi-stock signal scanner |
| Exports | Downloadable CSV reports |

### 11.2 Candlestick Chart

The candlestick chart displays:

- Open price
- High price
- Low price
- Close price
- SMA20 and SMA50
- Bollinger Bands
- VWAP
- Supertrend
- Buy and sell markers

### 11.3 Buy/Sell Signal Visualization

Signals are shown using markers:

| Marker | Meaning |
|---|---|
| Up triangle | Buy or Strong Buy |
| Down triangle | Sell or Strong Sell |
| No marker | Hold |

### 11.4 Indicator Visualization

Technical charts include:

- MACD line
- Signal line
- MACD histogram
- RSI line with 30 and 70 zones
- ADX with trend strength threshold
- Positive and negative directional indicators

### 11.5 Prediction Confidence

The dashboard shows:

- Latest ML prediction
- Bullish/bearish probability
- Signal confidence gauge
- Model accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

### 11.6 UI Flow

```text
Open Dashboard
      |
      v
Enter Ticker and Settings
      |
      v
Click Analyze
      |
      v
View Price Chart and Signal
      |
      v
Check ML Prediction
      |
      v
Review Backtest Metrics
      |
      v
Export Reports
```

---

## 12. Security and Limitations

### 12.1 API Limitations

The project uses Yahoo Finance data through `yfinance`. This is useful for research and educational projects, but it has limitations:

- API response format may change.
- Historical intraday data has limited lookback.
- Data may be delayed.
- Rate limits may occur.
- Some tickers may not return complete data.

### 12.2 Market Unpredictability

Stock markets are highly uncertain. Price movement can be affected by:

- News events
- Earnings reports
- Interest rates
- Geopolitical events
- Institutional trading
- Market sentiment
- Unexpected volatility

Therefore, the system cannot guarantee profitable predictions.

### 12.3 Overfitting Risk

Machine learning models can overfit historical data. Overfitting means the model performs well on past data but poorly on unseen future data.

Methods used to reduce overfitting:

- Time-series train/test split
- Cross-validation
- Feature selection
- Hyperparameter tuning
- Multiple evaluation metrics
- Backtesting on unseen periods

### 12.4 Data Quality Issues

Potential data quality problems:

- Missing candles
- Incorrect volume
- Adjusted price differences
- Corporate actions such as splits and dividends
- Timezone differences
- API failures

The system handles common data issues through cleaning and null repair, but professional trading systems should use verified market data feeds.

### 12.5 Security Considerations

Since the current project does not place real trades, security risks are limited. For future production deployment, the following should be considered:

- Secure API key storage
- User authentication
- HTTPS deployment
- Rate limiting
- Input validation
- Broker permission control
- Logging and audit trails

---

## 13. Future Enhancements

### 13.1 Real-Time Trading

The system can be extended to connect with broker APIs for real-time trading. Before this, paper trading should be implemented to test live signals without risking real money.

Possible broker integrations:

- Zerodha Kite
- Alpaca
- Interactive Brokers
- Binance for crypto markets

### 13.2 AI Sentiment Analysis

Future versions can improve sentiment analysis using:

- FinBERT
- Transformer models
- Earnings call transcripts
- News APIs
- Social media sentiment
- SEC filings

### 13.3 Reinforcement Learning

Reinforcement learning can be used to train an agent that learns trading actions from rewards.

Possible actions:

- Buy
- Sell
- Hold
- Adjust position size

Reward examples:

- Profit
- Risk-adjusted return
- Drawdown penalty
- Transaction cost penalty

### 13.4 Transformer-Based Prediction

Transformer models can be used for time-series forecasting and sequence classification.

Possible models:

- Time Series Transformer
- Informer
- Temporal Fusion Transformer
- PatchTST

### 13.5 Telegram Alerts

Telegram alerts can notify users when strong signals occur.

Example alert:

```text
AAPL Strong Buy Signal
Confidence: 78%
RSI recovering, MACD bullish, ADX trend confirmed
```

### 13.6 Portfolio Management

The project can be extended to manage multiple stocks together.

Portfolio features:

- Allocation tracking
- Risk per sector
- Portfolio drawdown
- Correlation analysis
- Capital allocation optimization
- Rebalancing suggestions

### 13.7 Paper Trading Mode

Paper trading would simulate live trades using real-time data without placing actual orders.

Benefits:

- Test live strategy behavior
- Validate signal timing
- Monitor slippage assumptions
- Build confidence before real trading

---

## 14. Conclusion

AI Stock Analyzer is a complete AI-powered stock market analysis and prediction system that combines technical analysis, machine learning, backtesting, sentiment features, and interactive visualization.

The project solves the problem of noisy and unreliable single-indicator signals by using a confirmation-based strategy engine. It improves analysis quality by combining RSI, MACD, moving averages, Bollinger Bands, ATR, VWAP, ADX, Supertrend, volume behavior, and optional news sentiment. It also includes a machine learning pipeline that trains models such as Random Forest, XGBoost, and LightGBM to predict next-candle price direction.

The backtesting engine provides important performance metrics such as win rate, Sharpe ratio, maximum drawdown, profit factor, average trade return, and total return. These metrics help users understand whether a strategy has historically performed well and how much risk it carries.

The Streamlit dashboard makes the system easy to use by providing interactive charts, prediction confidence, signal explanations, backtest results, and downloadable reports.

Overall, AI Stock Analyzer is a strong software engineering and AI project because it demonstrates:

- Real-world data collection
- Data preprocessing
- Technical analysis
- Machine learning model training
- Prediction generation
- Strategy backtesting
- Risk management
- Dashboard development
- Modular Python architecture

This makes the project suitable for college submission, viva explanation, internship portfolio presentation, and further extension into a production-level financial analytics platform.

---

## Appendix A: Complete End-to-End Flowchart

```text
                 +---------------------+
                 | User Opens System   |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Enter Ticker        |
                 | Select Timeframe    |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Download Stock Data |
                 | yfinance API        |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Clean and Process   |
                 | OHLCV Data          |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Calculate Technical |
                 | Indicators          |
                 +----------+----------+
                            |
              +-------------+-------------+
              |                           |
              v                           v
 +-------------------------+   +-------------------------+
 | Generate Trade Signals  |   | Prepare ML Dataset      |
 | Confidence Scoring      |   | Feature Engineering     |
 +------------+------------+   +------------+------------+
              |                             |
              v                             v
 +-------------------------+   +-------------------------+
 | Backtest Strategy       |   | Train ML Models         |
 | Risk Management         |   | Evaluate and Predict    |
 +------------+------------+   +------------+------------+
              |                             |
              +-------------+---------------+
                            |
                            v
                 +---------------------+
                 | Streamlit Dashboard |
                 | Charts and Metrics  |
                 +----------+----------+
                            |
                            v
                 +---------------------+
                 | Export Reports      |
                 | CSV, Charts, Models |
                 +---------------------+
```

## Appendix B: Sample Viva Explanation

AI Stock Analyzer is a Python-based stock market analysis system. It collects historical stock data using yfinance, processes the data using Pandas and NumPy, calculates technical indicators such as RSI, MACD, moving averages, Bollinger Bands, ATR, VWAP, ADX, and Supertrend, and then generates confirmation-based trading signals.

The system also includes a machine learning pipeline. It creates features such as returns, momentum, volatility, volume change, trend strength, and moving average distance. It then trains models such as Random Forest, XGBoost, and LightGBM to classify whether the next candle is likely to be bullish or bearish. The model is evaluated using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.

After signal generation, the backtesting engine simulates trades on historical data. It applies risk management rules such as ATR stop-loss, take-profit, trailing stop, volatility-based position sizing, and trade cooldown. The system reports win rate, total return, Sharpe ratio, drawdown, profit factor, and average trade return.

Finally, all results are displayed in a Streamlit dashboard with candlestick charts, buy/sell markers, indicator charts, prediction probability, confidence gauge, backtest statistics, and export options.
