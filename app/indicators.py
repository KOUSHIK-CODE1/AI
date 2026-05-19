"""Technical indicator calculations.

The MACD calculation intentionally mirrors the original repository:
12-period EMA minus 26-period EMA, followed by a 9-period EMA signal line.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.trend import ADXIndicator, EMAIndicator, SMAIndicator
from ta.volume import AccDistIndexIndicator, OnBalanceVolumeIndicator, VolumeWeightedAveragePrice
from ta.volatility import AverageTrueRange, BollingerBands


@dataclass(frozen=True)
class MACDConfig:
    """Classic MACD settings preserved from the source repository."""

    fast_span: int = 12
    slow_span: int = 26
    signal_span: int = 9


class TechnicalIndicatorCalculator:
    """Adds MACD and supporting technical indicators to OHLCV data."""

    def __init__(self, macd_config: MACDConfig | None = None) -> None:
        self.macd_config = macd_config or MACDConfig()

    def add_original_macd(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preserve the original repository's EMA-based MACD logic."""
        frame = data.copy()
        close = pd.to_numeric(frame["Close"], errors="coerce")

        # Original repo logic:
        # exp1 = close.ewm(span=12, adjust=False).mean()
        # exp2 = close.ewm(span=26, adjust=False).mean()
        # macd = exp1 - exp2
        # signal = macd.ewm(span=9, adjust=False).mean()
        frame["EMA_12"] = close.ewm(
            span=self.macd_config.fast_span, adjust=False
        ).mean()
        frame["EMA_26"] = close.ewm(
            span=self.macd_config.slow_span, adjust=False
        ).mean()
        frame["MACD"] = frame["EMA_12"] - frame["EMA_26"]
        frame["Signal_Line"] = frame["MACD"].ewm(
            span=self.macd_config.signal_span, adjust=False
        ).mean()
        frame["MACD_Histogram"] = frame["MACD"] - frame["Signal_Line"]
        frame["EMA_Diff"] = frame["EMA_12"] - frame["EMA_26"]
        return frame

    def add_all_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add advanced indicators used by signals, ML, and backtesting."""
        frame = self.add_original_macd(data)

        close = pd.to_numeric(frame["Close"], errors="coerce")
        high = pd.to_numeric(frame["High"], errors="coerce")
        low = pd.to_numeric(frame["Low"], errors="coerce")
        volume = pd.to_numeric(frame["Volume"], errors="coerce").fillna(0)

        frame["SMA_20"] = SMAIndicator(close=close, window=20).sma_indicator()
        frame["SMA_50"] = SMAIndicator(close=close, window=50).sma_indicator()
        frame["EMA_20"] = EMAIndicator(close=close, window=20).ema_indicator()
        frame["EMA_50"] = EMAIndicator(close=close, window=50).ema_indicator()
        frame["EMA_12_TA"] = EMAIndicator(close=close, window=12).ema_indicator()
        frame["EMA_26_TA"] = EMAIndicator(close=close, window=26).ema_indicator()
        frame["RSI"] = RSIIndicator(close=close, window=14).rsi()

        bollinger = BollingerBands(close=close, window=20, window_dev=2)
        frame["BB_Upper"] = bollinger.bollinger_hband()
        frame["BB_Middle"] = bollinger.bollinger_mavg()
        frame["BB_Lower"] = bollinger.bollinger_lband()
        frame["BB_Width"] = (
            (frame["BB_Upper"] - frame["BB_Lower"]) / frame["BB_Middle"]
        ).replace([np.inf, -np.inf], np.nan)

        frame["ATR"] = AverageTrueRange(
            high=high, low=low, close=close, window=14
        ).average_true_range()
        frame["ATR_Pct"] = (frame["ATR"] / close).replace([np.inf, -np.inf], np.nan)

        adx = ADXIndicator(high=high, low=low, close=close, window=14)
        frame["ADX"] = adx.adx()
        frame["ADX_Pos"] = adx.adx_pos()
        frame["ADX_Neg"] = adx.adx_neg()
        frame["Trend_Strength"] = frame["ADX"]

        frame["VWAP"] = VolumeWeightedAveragePrice(
            high=high,
            low=low,
            close=close,
            volume=volume,
            window=14,
        ).volume_weighted_average_price()
        frame["VWAP_Distance"] = (close / frame["VWAP"] - 1).replace(
            [np.inf, -np.inf], np.nan
        )

        stoch_rsi = StochRSIIndicator(close=close, window=14, smooth1=3, smooth2=3)
        frame["StochRSI"] = stoch_rsi.stochrsi_k() * 100

        frame["Volume_SMA_20"] = volume.rolling(window=20, min_periods=1).mean()
        frame["Volume_Ratio"] = (volume / frame["Volume_SMA_20"]).replace(
            [np.inf, -np.inf], np.nan
        )
        frame["Volume_Change"] = volume.pct_change().replace([np.inf, -np.inf], np.nan)
        frame["OBV"] = OnBalanceVolumeIndicator(close=close, volume=volume).on_balance_volume()
        frame["ADI"] = AccDistIndexIndicator(
            high=high, low=low, close=close, volume=volume
        ).acc_dist_index()

        frame["Daily_Return"] = close.pct_change()
        frame["Return_3"] = close.pct_change(periods=3)
        frame["Return_5"] = close.pct_change(periods=5)
        frame["Log_Return"] = np.log(close / close.shift(1)).replace(
            [np.inf, -np.inf], np.nan
        )
        frame["Momentum_5"] = close.pct_change(periods=5)
        frame["Momentum_10"] = close.pct_change(periods=10)
        frame["Price_Change"] = close.diff()
        frame["Volatility_20"] = frame["Daily_Return"].rolling(window=20).std()
        frame["Volatility_50"] = frame["Daily_Return"].rolling(window=50).std()
        frame["Close_to_SMA20"] = (close / frame["SMA_20"] - 1).replace(
            [np.inf, -np.inf], np.nan
        )
        frame["Close_to_SMA50"] = (close / frame["SMA_50"] - 1).replace(
            [np.inf, -np.inf], np.nan
        )
        frame["MA_Crossover_Distance"] = (
            (frame["SMA_20"] - frame["SMA_50"]) / close
        ).replace([np.inf, -np.inf], np.nan)
        frame["BB_Position"] = (
            (close - frame["BB_Lower"]) / (frame["BB_Upper"] - frame["BB_Lower"])
        ).replace([np.inf, -np.inf], np.nan)

        frame = self._add_supertrend(frame, multiplier=3.0)

        return frame.replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _add_supertrend(data: pd.DataFrame, multiplier: float = 3.0) -> pd.DataFrame:
        """Calculate Supertrend from the existing ATR column."""
        frame = data.copy()
        high = pd.to_numeric(frame["High"], errors="coerce")
        low = pd.to_numeric(frame["Low"], errors="coerce")
        close = pd.to_numeric(frame["Close"], errors="coerce")
        atr = pd.to_numeric(frame["ATR"], errors="coerce")

        hl2 = (high + low) / 2
        basic_upper = hl2 + multiplier * atr
        basic_lower = hl2 - multiplier * atr
        final_upper = basic_upper.copy()
        final_lower = basic_lower.copy()

        for index in range(1, len(frame)):
            previous_close = close.iat[index - 1]
            previous_upper = final_upper.iat[index - 1]
            previous_lower = final_lower.iat[index - 1]

            if pd.isna(previous_upper) or basic_upper.iat[index] < previous_upper or previous_close > previous_upper:
                final_upper.iat[index] = basic_upper.iat[index]
            else:
                final_upper.iat[index] = previous_upper

            if pd.isna(previous_lower) or basic_lower.iat[index] > previous_lower or previous_close < previous_lower:
                final_lower.iat[index] = basic_lower.iat[index]
            else:
                final_lower.iat[index] = previous_lower

        supertrend = pd.Series(np.nan, index=frame.index, dtype="float64")
        direction = pd.Series(1, index=frame.index, dtype="int64")

        if len(frame):
            supertrend.iat[0] = final_lower.iat[0]

        for index in range(1, len(frame)):
            previous_supertrend = supertrend.iat[index - 1]
            current_close = close.iat[index]

            if pd.isna(previous_supertrend):
                bullish = current_close >= final_lower.iat[index]
            elif previous_supertrend == final_upper.iat[index - 1]:
                bullish = current_close > final_upper.iat[index]
            else:
                bullish = current_close >= final_lower.iat[index]

            if bullish:
                supertrend.iat[index] = final_lower.iat[index]
                direction.iat[index] = 1
            else:
                supertrend.iat[index] = final_upper.iat[index]
                direction.iat[index] = -1

        frame["Supertrend"] = supertrend
        frame["Supertrend_Direction"] = direction
        return frame
