"""Streamlit dashboard for the AI Stock Analyzer."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.analyzer import StockAnalyzer, StockAnalysisResult
from app.backtest import BacktestConfig
from app.data_pipeline import SUPPORTED_TIMEFRAMES
from app.signals import SignalConfig
from app.utils import dataframe_to_csv_bytes


def price_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Price",
        )
    )
    overlays = [
        ("SMA_20", "#2563eb", 1.3),
        ("SMA_50", "#9333ea", 1.3),
        ("VWAP", "#0891b2", 1.1),
        ("Supertrend", "#f59e0b", 1.1),
    ]
    for column, color, width in overlays:
        if column in data:
            fig.add_trace(
                go.Scatter(
                    x=data.index,
                    y=data[column],
                    mode="lines",
                    name=column.replace("_", " "),
                    line={"color": color, "width": width},
                )
            )

    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["BB_Upper"],
            mode="lines",
            name="BB Upper",
            line={"color": "#94a3b8", "width": 1, "dash": "dot"},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["BB_Lower"],
            mode="lines",
            name="BB Lower",
            line={"color": "#94a3b8", "width": 1, "dash": "dot"},
            fill="tonexty",
            fillcolor="rgba(148, 163, 184, 0.12)",
        )
    )

    buys = data.dropna(subset=["Buy_Marker"])
    sells = data.dropna(subset=["Sell_Marker"])
    fig.add_trace(
        go.Scatter(
            x=buys.index,
            y=buys["Buy_Marker"],
            mode="markers",
            name="Buy",
            marker={"symbol": "triangle-up", "size": 12, "color": "#16a34a"},
            text=buys["Signal_Confidence"].round(1).astype(str) + "%",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sells.index,
            y=sells["Sell_Marker"],
            mode="markers",
            name="Sell",
            marker={"symbol": "triangle-down", "size": 12, "color": "#dc2626"},
            text=sells["Signal_Confidence"].round(1).astype(str) + "%",
        )
    )
    fig.update_layout(
        title=f"{ticker} Price and Signals",
        height=620,
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        xaxis_rangeslider_visible=False,
        legend_orientation="h",
    )
    return fig


def technical_chart(data: pd.DataFrame, ticker: str) -> go.Figure:
    colors = np.where(data["MACD_Histogram"] >= 0, "#16a34a", "#dc2626")
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.34, 0.24, 0.21, 0.21],
        vertical_spacing=0.04,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Close"],
            mode="lines",
            name="Close",
            line={"color": "#111827", "width": 1.3},
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=data.index,
            y=data["MACD_Histogram"],
            marker_color=colors,
            name="MACD Hist",
            opacity=0.45,
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["MACD"],
            mode="lines",
            name="MACD",
            line={"color": "#15803d", "width": 1.4},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["Signal_Line"],
            mode="lines",
            name="Signal",
            line={"color": "#b91c1c", "width": 1.2},
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["RSI"],
            mode="lines",
            name="RSI",
            line={"color": "#2563eb", "width": 1.4},
        ),
        row=3,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["ADX"],
            mode="lines",
            name="ADX",
            line={"color": "#7c2d12", "width": 1.3},
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["ADX_Pos"],
            mode="lines",
            name="+DI",
            line={"color": "#16a34a", "width": 1.0},
        ),
        row=4,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=data.index,
            y=data["ADX_Neg"],
            mode="lines",
            name="-DI",
            line={"color": "#dc2626", "width": 1.0},
        ),
        row=4,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#dc2626", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#16a34a", row=3, col=1)
    fig.add_hline(y=20, line_dash="dot", line_color="#64748b", row=4, col=1)
    fig.update_layout(
        title=f"{ticker} Technical Stack",
        height=780,
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        legend_orientation="h",
    )
    return fig


def portfolio_chart(result: StockAnalysisResult) -> go.Figure:
    curve = result.backtest.equity_curve
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=curve.index,
            y=curve["Portfolio_Value"],
            mode="lines",
            name="Strategy",
            line={"color": "#0f766e", "width": 2},
        )
    )
    benchmark = (
        result.data["Close"] / result.data["Close"].iloc[0]
    ) * result.backtest.metrics["initial_capital"]
    fig.add_trace(
        go.Scatter(
            x=result.data.index,
            y=benchmark,
            mode="lines",
            name="Buy and Hold",
            line={"color": "#64748b", "width": 1.4, "dash": "dot"},
        )
    )
    fig.update_layout(
        title="Portfolio Performance",
        height=420,
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        legend_orientation="h",
    )
    return fig


def prediction_chart(result: StockAnalysisResult) -> go.Figure:
    frame = result.ml.prediction_frame.tail(160) if result.ml else pd.DataFrame()
    fig = go.Figure()
    if not frame.empty:
        fig.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame["Bullish_Probability"] * 100,
                mode="lines+markers",
                name="Bullish Probability",
                line={"color": "#7c3aed", "width": 1.6},
            )
        )
    fig.add_hline(y=50, line_dash="dash", line_color="#64748b")
    fig.update_layout(
        title="Prediction Probabilities",
        height=360,
        margin={"l": 20, "r": 20, "t": 48, "b": 20},
        yaxis_title="Probability %",
        yaxis_range=[0, 100],
    )
    return fig


def confidence_gauge(value: float, title: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(value),
            title={"text": title},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0f766e"},
                "steps": [
                    {"range": [0, 50], "color": "#fee2e2"},
                    {"range": [50, 70], "color": "#fef3c7"},
                    {"range": [70, 100], "color": "#dcfce7"},
                ],
            },
        )
    )
    fig.update_layout(height=240, margin={"l": 16, "r": 16, "t": 42, "b": 12})
    return fig


def metric_value(value: float, suffix: str = "") -> str:
    return f"{value:,.2f}{suffix}"


st.set_page_config(page_title="AI Stock Analyzer", layout="wide")
st.title("AI Stock Analyzer")

with st.sidebar:
    ticker = st.text_input("Ticker", value="AAPL").strip().upper()
    period = st.selectbox("Period", ["60d", "6mo", "1y", "2y", "5y", "10y"], index=4)
    interval = st.selectbox("Interval", list(SUPPORTED_TIMEFRAMES), index=3)
    initial_capital = st.number_input(
        "Initial capital", min_value=1000.0, value=10_000.0, step=1000.0
    )
    min_confidence = st.slider("Minimum confidence", 40.0, 85.0, 55.0, 1.0)
    risk_per_trade = st.slider("Risk per trade", 0.0025, 0.03, 0.01, 0.0025)
    max_position_pct = st.slider("Max position", 0.10, 1.00, 0.35, 0.05)
    run_ml = st.toggle("Train ML models", value=True)
    enable_sentiment = st.toggle("News sentiment", value=True)
    use_finbert = st.toggle("FinBERT", value=False)
    analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)
    st.divider()
    scan_symbols = st.text_input("Scanner tickers", value="AAPL, MSFT, NVDA, AMZN")
    scan_timeframes = st.multiselect(
        "Scanner timeframes",
        list(SUPPORTED_TIMEFRAMES),
        default=["1d"],
    )
    scan_clicked = st.button("Run scanner", use_container_width=True)

signal_config = SignalConfig(min_signal_confidence=min_confidence)
backtest_config = BacktestConfig(
    initial_capital=initial_capital,
    risk_per_trade=risk_per_trade,
    max_position_pct=max_position_pct,
    min_confidence=min_confidence,
)
analyzer = StockAnalyzer(
    signal_config=signal_config,
    enable_sentiment=enable_sentiment,
    use_transformer_sentiment=use_finbert,
)

if scan_clicked:
    symbols = [symbol.strip() for symbol in scan_symbols.split(",") if symbol.strip()]
    with st.spinner("Scanning"):
        scanner = analyzer.scan_signals(
            symbols,
            intervals=scan_timeframes or ["1d"],
            period=period,
            initial_capital=initial_capital,
        )
    st.subheader("Live Signal Scanner")
    st.dataframe(scanner, use_container_width=True)

if analyze_clicked or "analysis_result" not in st.session_state:
    with st.spinner("Analyzing"):
        try:
            st.session_state.analysis_result = analyzer.analyze(
                ticker=ticker,
                period=period,
                interval=interval,
                initial_capital=initial_capital,
                run_ml=run_ml,
                export=True,
                backtest_config=backtest_config,
            )
        except Exception as exc:
            st.error(str(exc))
            st.stop()

result: StockAnalysisResult = st.session_state.analysis_result
data = result.data
latest = data.iloc[-1]
snapshot = result.latest_snapshot

cols = st.columns(6)
cols[0].metric("Close", f"${snapshot['close']:,.2f}", f"{snapshot['change_pct']:.2f}%")
cols[1].metric("Signal", str(latest["Trade_Signal"]), f"{latest['Signal_Confidence']:.0f}%")
cols[2].metric("Original MACD", result.macd_summary["latest_decision"].upper())
cols[3].metric("RSI", metric_value(float(latest["RSI"])))
cols[4].metric("ADX", metric_value(float(latest["ADX"])))
if result.ml:
    cols[5].metric(
        "ML Trend",
        result.ml.latest_prediction,
        f"{result.ml.latest_probability * 100:.1f}%",
    )
else:
    cols[5].metric("ML Trend", "Skipped")

overview_tab, technicals_tab, ml_tab, backtest_tab, scanner_tab, exports_tab = st.tabs(
    ["Overview", "Technicals", "ML", "Backtest", "Scanner", "Exports"]
)

with overview_tab:
    left, right = st.columns([0.68, 0.32])
    with left:
        st.plotly_chart(price_chart(data, result.ticker), use_container_width=True)
    with right:
        st.plotly_chart(
            confidence_gauge(float(latest["Signal_Confidence"]), "Signal Confidence"),
            use_container_width=True,
        )
        latest_table = pd.DataFrame(
            [
                {
                    "Ticker": result.ticker,
                    "Timeframe": result.timeframe,
                    "Close": latest["Close"],
                    "Signal": latest["Trade_Signal"],
                    "Confidence": latest["Signal_Confidence"],
                    "Bullish": latest["Bullish_Confirmations"],
                    "Bearish": latest["Bearish_Confirmations"],
                    "Sentiment": latest.get("News_Sentiment", 0.0),
                    "Reason": latest["Signal_Reason"],
                }
            ]
        )
        st.dataframe(latest_table, use_container_width=True, hide_index=True)
        st.write(str(latest["AI_Trade_Explanation"]))

with technicals_tab:
    st.plotly_chart(technical_chart(data, result.ticker), use_container_width=True)
    columns = [
        "Close",
        "RSI",
        "MACD",
        "Signal_Line",
        "ADX",
        "ADX_Pos",
        "ADX_Neg",
        "VWAP",
        "Supertrend",
        "ATR",
        "Volume_Ratio",
        "Trade_Signal",
        "Signal_Confidence",
    ]
    st.dataframe(data[columns].tail(30), use_container_width=True)

with ml_tab:
    if result.ml is None:
        st.info("ML was skipped or did not have enough clean rows.")
    else:
        mcols = st.columns(5)
        mcols[0].metric("Best Model", result.ml.model_name)
        mcols[1].metric("Accuracy", f"{result.ml.metrics['accuracy'] * 100:.2f}%")
        mcols[2].metric("Precision", f"{result.ml.metrics['precision'] * 100:.2f}%")
        mcols[3].metric("Recall", f"{result.ml.metrics['recall'] * 100:.2f}%")
        mcols[4].metric("F1", f"{result.ml.metrics['f1'] * 100:.2f}%")
        st.plotly_chart(prediction_chart(result), use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Model Scores")
            st.dataframe(result.ml.model_scores, use_container_width=True, hide_index=True)
            st.subheader("Confusion Matrix")
            st.dataframe(result.ml.confusion_matrix, use_container_width=True)
        with c2:
            st.subheader("Feature Importance")
            st.dataframe(result.ml.feature_importance.head(16), use_container_width=True)

with backtest_tab:
    metrics = result.backtest.metrics
    bcols = st.columns(6)
    bcols[0].metric("Final Value", f"${metrics['final_value']:,.2f}")
    bcols[1].metric("Total Return", f"{metrics['total_return_pct']:.2f}%")
    bcols[2].metric("Win Rate", f"{metrics['win_rate_pct']:.2f}%")
    bcols[3].metric("Profit Factor", f"{metrics['profit_factor']:.2f}")
    bcols[4].metric("Sharpe", f"{metrics['sharpe_ratio']:.2f}")
    bcols[5].metric("Max Drawdown", f"{metrics['max_drawdown_pct']:.2f}%")
    st.caption(f"Backtest engine: {result.backtest.engine}")
    st.plotly_chart(portfolio_chart(result), use_container_width=True)
    st.subheader("Trades")
    st.dataframe(result.backtest.trades, use_container_width=True)

with scanner_tab:
    symbols = [symbol.strip() for symbol in scan_symbols.split(",") if symbol.strip()]
    if st.button("Refresh scanner", use_container_width=True):
        with st.spinner("Scanning"):
            scanner = analyzer.scan_signals(
                symbols,
                intervals=scan_timeframes or ["1d"],
                period=period,
                initial_capital=initial_capital,
            )
        st.dataframe(scanner, use_container_width=True)

with exports_tab:
    st.subheader("Generated Files")
    export_table = pd.DataFrame(
        [{"Name": name, "Path": str(path)} for name, path in result.export_paths.items()]
    )
    st.dataframe(export_table, use_container_width=True, hide_index=True)

    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download analysis CSV",
        dataframe_to_csv_bytes(result.data),
        file_name=f"{result.ticker}_analysis.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download backtest CSV",
        dataframe_to_csv_bytes(result.backtest.equity_curve),
        file_name=f"{result.ticker}_backtest.csv",
        mime="text/csv",
        use_container_width=True,
    )
    if result.ml:
        d3.download_button(
            "Download predictions CSV",
            dataframe_to_csv_bytes(result.ml.prediction_frame),
            file_name=f"{result.ticker}_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
