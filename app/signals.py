"""Confirmation-based trading signal generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SignalConfig:
    """Thresholds for the smart signal engine."""

    macd_mode_days: int = 14
    rsi_buy_threshold: float = 35.0
    rsi_sell_threshold: float = 70.0
    adx_trend_threshold: float = 20.0
    adx_weak_threshold: float = 16.0
    volume_confirmation_ratio: float = 1.1
    volume_spike_ratio: float = 1.5
    sentiment_threshold: float = 0.15
    min_buy_confirmations: int = 4
    min_sell_confirmations: int = 3
    min_signal_confidence: float = 55.0
    min_signal_gap: int = 3


class SignalEngine:
    """Create original MACD decisions and richer multi-factor signals."""

    buy_weights = {
        "RSI_Recovering": 1.2,
        "MACD_Bullish": 1.5,
        "Price_Above_SMA50": 1.1,
        "Volume_Confirmed": 0.8,
        "ADX_Bullish": 1.2,
        "Supertrend_Bullish": 1.0,
        "VWAP_Bullish": 0.7,
        "Sentiment_Bullish": 0.5,
    }
    sell_weights = {
        "RSI_Overbought": 1.1,
        "MACD_Bearish": 1.5,
        "Price_Below_SMA20": 1.1,
        "Trend_Weak": 1.0,
        "ADX_Bearish": 1.1,
        "Supertrend_Bearish": 1.0,
        "VWAP_Bearish": 0.7,
        "Sentiment_Bearish": 0.5,
    }

    def __init__(self, config: SignalConfig | None = None) -> None:
        self.config = config or SignalConfig()

    def add_original_macd_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preserve the upstream buy/sell decision logic."""
        frame = data.copy()
        macd = frame["MACD"]
        signal = frame["Signal_Line"]

        frame["Original_MACD_Decision"] = np.where(macd > signal, "buy", "sell")

        bullish_cross = (macd > signal) & (macd.shift(1) <= signal.shift(1))
        bearish_cross = (macd < signal) & (macd.shift(1) >= signal.shift(1))
        frame["MACD_Crossover"] = np.select(
            [bullish_cross, bearish_cross],
            ["bullish", "bearish"],
            default="none",
        )
        frame["MACD_Signal"] = np.select(
            [bullish_cross, bearish_cross],
            ["Buy", "Sell"],
            default="Hold",
        )
        return frame

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate confirmation-based trade labels and confidence scores."""
        frame = self.add_original_macd_signals(data)
        confirmations = self._confirmation_frame(frame)

        for column in confirmations.columns:
            frame[column] = confirmations[column]

        bullish_score = self._weighted_score(confirmations, self.buy_weights)
        bearish_score = self._weighted_score(confirmations, self.sell_weights)
        bullish_total = sum(self.buy_weights.values())
        bearish_total = sum(self.sell_weights.values())

        frame["Bullish_Confirmations"] = confirmations[list(self.buy_weights)].sum(axis=1)
        frame["Bearish_Confirmations"] = confirmations[list(self.sell_weights)].sum(axis=1)
        frame["Bullish_Confidence"] = (bullish_score / bullish_total * 100).clip(0, 100)
        frame["Bearish_Confidence"] = (bearish_score / bearish_total * 100).clip(0, 100)
        frame["Signal_Score"] = (
            frame["Bullish_Confidence"] - frame["Bearish_Confidence"]
        ).fillna(0)

        buy_ready = (
            (frame["Bullish_Confirmations"] >= self.config.min_buy_confirmations)
            & (frame["Bullish_Confidence"] >= self.config.min_signal_confidence)
            & (frame["Bullish_Confidence"] > frame["Bearish_Confidence"])
            & frame["MACD_Bullish"]
            & frame["ADX_Bullish"]
        )
        sell_ready = (
            (frame["Bearish_Confirmations"] >= self.config.min_sell_confirmations)
            & (frame["Bearish_Confidence"] >= self.config.min_signal_confidence)
            & (frame["Bearish_Confidence"] >= frame["Bullish_Confidence"])
            & (frame["MACD_Bearish"] | frame["Trend_Weak"])
        )

        strong_buy = buy_ready & (frame["Bullish_Confidence"] >= 75)
        strong_sell = sell_ready & (frame["Bearish_Confidence"] >= 75)

        raw_signal = np.select(
            [strong_buy, buy_ready, strong_sell, sell_ready],
            ["Strong Buy", "Buy", "Strong Sell", "Sell"],
            default="Hold",
        )
        frame["Trade_Signal"] = self._apply_signal_gap(pd.Series(raw_signal, index=frame.index))
        frame["Signal_Action"] = np.select(
            [
                frame["Trade_Signal"].isin(["Strong Buy", "Buy"]),
                frame["Trade_Signal"].isin(["Strong Sell", "Sell"]),
            ],
            ["BUY", "SELL"],
            default="HOLD",
        )
        frame["Signal_Confidence"] = np.where(
            frame["Signal_Action"].eq("BUY"),
            frame["Bullish_Confidence"],
            np.where(
                frame["Signal_Action"].eq("SELL"),
                frame["Bearish_Confidence"],
                np.maximum(frame["Bullish_Confidence"], frame["Bearish_Confidence"]),
            ),
        )
        frame["Trend_Confirmed"] = np.select(
            [
                frame["ADX_Bullish"] & frame["Price_Above_SMA50"],
                frame["ADX_Bearish"] & frame["Price_Below_SMA20"],
            ],
            ["Uptrend", "Downtrend"],
            default="Mixed",
        )
        frame["Signal_Reason"] = frame.apply(self._build_reason, axis=1)
        frame["AI_Trade_Explanation"] = frame.apply(self._build_explanation, axis=1)
        frame["Buy_Marker"] = np.where(
            frame["Trade_Signal"].isin(["Strong Buy", "Buy"]), frame["Close"], np.nan
        )
        frame["Sell_Marker"] = np.where(
            frame["Trade_Signal"].isin(["Strong Sell", "Sell"]), frame["Close"], np.nan
        )
        return frame

    def original_macd_summary(self, data: pd.DataFrame) -> dict[str, Any]:
        """Return the same final decision idea used by the original repo."""
        if "Original_MACD_Decision" not in data.columns:
            data = self.add_original_macd_signals(data)

        lookback = max(1, self.config.macd_mode_days)
        recent = data["Original_MACD_Decision"].dropna().tail(lookback)
        if recent.empty:
            mode = "unknown"
            latest = "unknown"
        else:
            mode = str(recent.mode().iloc[0])
            latest = str(recent.iloc[-1])

        return {
            "lookback_days": lookback,
            "mode_decision": mode,
            "latest_decision": latest,
        }

    def _confirmation_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        config = self.config
        confirmations = pd.DataFrame(index=frame.index)

        rsi = frame["RSI"]
        confirmations["RSI_Recovering"] = (rsi <= config.rsi_buy_threshold) & (
            rsi.diff() > 0
        )
        confirmations["RSI_Overbought"] = (rsi >= config.rsi_sell_threshold) & (
            rsi.diff() <= 0
        )

        histogram = frame["MACD_Histogram"]
        confirmations["MACD_Bullish"] = (
            frame["MACD_Crossover"].eq("bullish")
            | ((frame["MACD"] > frame["Signal_Line"]) & (histogram.diff() > 0))
        )
        confirmations["MACD_Bearish"] = (
            frame["MACD_Crossover"].eq("bearish")
            | ((frame["MACD"] < frame["Signal_Line"]) & (histogram.diff() < 0))
        )

        confirmations["Price_Above_SMA50"] = frame["Close"] > frame["SMA_50"]
        confirmations["Price_Below_SMA20"] = frame["Close"] < frame["SMA_20"]
        confirmations["Volume_Confirmed"] = (
            frame.get("Volume_Ratio", 0) >= config.volume_confirmation_ratio
        )
        confirmations["ADX_Bullish"] = (
            (frame.get("ADX", 0) >= config.adx_trend_threshold)
            & (frame.get("ADX_Pos", 0) > frame.get("ADX_Neg", 0))
        )
        confirmations["ADX_Bearish"] = (
            (frame.get("ADX", 0) >= config.adx_trend_threshold)
            & (frame.get("ADX_Neg", 0) > frame.get("ADX_Pos", 0))
        )
        confirmations["Trend_Weak"] = (
            (frame.get("ADX", 0) <= config.adx_weak_threshold)
            | ((frame["Close"] < frame["SMA_20"]) & (frame["SMA_20"] < frame["SMA_50"]))
        )
        confirmations["Supertrend_Bullish"] = frame.get("Supertrend_Direction", 0) > 0
        confirmations["Supertrend_Bearish"] = frame.get("Supertrend_Direction", 0) < 0
        confirmations["VWAP_Bullish"] = frame["Close"] > frame.get("VWAP", frame["Close"])
        confirmations["VWAP_Bearish"] = frame["Close"] < frame.get("VWAP", frame["Close"])
        confirmations["Sentiment_Bullish"] = (
            frame.get("News_Sentiment", 0) >= config.sentiment_threshold
        )
        confirmations["Sentiment_Bearish"] = (
            frame.get("News_Sentiment", 0) <= -config.sentiment_threshold
        )

        return confirmations.fillna(False).astype(bool)

    def _apply_signal_gap(self, signals: pd.Series) -> pd.Series:
        filtered = signals.copy()
        last_by_side = {"BUY": -10_000, "SELL": -10_000}
        for position, (_, signal) in enumerate(signals.items()):
            side = "BUY" if signal in {"Buy", "Strong Buy"} else "SELL" if signal in {"Sell", "Strong Sell"} else None
            if side is None:
                continue
            if position - last_by_side[side] < self.config.min_signal_gap:
                filtered.iat[position] = "Hold"
            else:
                last_by_side[side] = position
        return filtered

    @staticmethod
    def _weighted_score(confirmations: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
        score = pd.Series(0.0, index=confirmations.index)
        for column, weight in weights.items():
            score += confirmations[column].astype(float) * weight
        return score

    @staticmethod
    def _build_reason(row: pd.Series) -> str:
        """Create a compact reason string for dashboards and CSV exports."""
        active: list[str] = []
        labels = {
            "RSI_Recovering": "RSI recovering from oversold",
            "RSI_Overbought": "RSI overbought",
            "MACD_Bullish": "MACD bullish confirmation",
            "MACD_Bearish": "MACD bearish confirmation",
            "Price_Above_SMA50": "price above SMA50",
            "Price_Below_SMA20": "price below SMA20",
            "Volume_Confirmed": "volume confirmation",
            "ADX_Bullish": "ADX bullish trend",
            "ADX_Bearish": "ADX bearish trend",
            "Trend_Weak": "trend weakness",
            "Supertrend_Bullish": "Supertrend bullish",
            "Supertrend_Bearish": "Supertrend bearish",
            "VWAP_Bullish": "above VWAP",
            "VWAP_Bearish": "below VWAP",
            "Sentiment_Bullish": "positive news sentiment",
            "Sentiment_Bearish": "negative news sentiment",
        }
        for column, label in labels.items():
            if bool(row.get(column, False)):
                active.append(label)
        return ", ".join(active[:6]) if active else "No high-confidence confirmation"

    @staticmethod
    def _build_explanation(row: pd.Series) -> str:
        signal = str(row.get("Trade_Signal", "Hold"))
        confidence = float(row.get("Signal_Confidence", 0.0))
        reason = str(row.get("Signal_Reason", ""))
        if signal == "Hold":
            return (
                f"Hold with {confidence:.0f}% strongest-side confidence because "
                "confirmations are not aligned enough for a new trade."
            )
        return f"{signal} with {confidence:.0f}% confidence: {reason}."
