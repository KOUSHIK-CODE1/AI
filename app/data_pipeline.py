"""Market data download, cleaning, multi-timeframe support, and caching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf

from app.utils import (
    DATA_DIR,
    export_dataframe,
    flatten_yfinance_columns,
    logger,
    normalize_ticker,
    safe_filename,
    standardize_ohlcv_columns,
)


SUPPORTED_TIMEFRAMES = ("5m", "15m", "1h", "1d")
PROCESSED_DIR = DATA_DIR / "processed"


@dataclass(frozen=True)
class DataRequest:
    """A normalized request for yfinance historical OHLCV data."""

    ticker: str
    period: str = "5y"
    interval: str = "1d"


class MarketDataPipeline:
    """Download and prepare market data for analysis modules.

    The pipeline keeps raw downloads for auditability and stores cleaned datasets
    in a compact processed folder. Parquet is preferred when available; the code
    falls back to gzip CSV so the app remains usable on lean Python installs.
    """

    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.processed_dir = data_dir / "processed"
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def download(
        self,
        ticker: str,
        period: str = "5y",
        interval: str = "1d",
        save_raw: bool = True,
        save_processed: bool = True,
    ) -> pd.DataFrame:
        request = DataRequest(
            ticker=normalize_ticker(ticker),
            period=self.resolve_period_for_interval(period, interval),
            interval=interval,
        )
        self._validate_interval(request.interval)
        logger.info(
            "Downloading %s data: period=%s interval=%s",
            request.ticker,
            request.period,
            request.interval,
        )

        raw = yf.download(
            request.ticker,
            period=request.period,
            interval=request.interval,
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if raw.empty:
            raise ValueError(f"No data returned for ticker '{request.ticker}'.")

        flattened = flatten_yfinance_columns(raw, request.ticker)
        standardized = standardize_ohlcv_columns(flattened)
        cleaned = self.clean_ohlcv(standardized)

        if save_raw:
            export_dataframe(
                standardized,
                self.data_dir
                / f"{safe_filename(request.ticker)}_{safe_filename(request.interval)}_raw.csv",
            )

        if save_processed:
            self.save_processed(cleaned, request)

        return cleaned

    def download_many(
        self,
        tickers: Iterable[str],
        period: str = "5y",
        interval: str = "1d",
    ) -> dict[str, pd.DataFrame]:
        """Download one timeframe for many tickers."""
        frames: dict[str, pd.DataFrame] = {}
        for ticker in tickers:
            symbol = normalize_ticker(ticker)
            frames[symbol] = self.download(symbol, period=period, interval=interval)
        return frames

    def download_timeframes(
        self,
        ticker: str,
        intervals: Iterable[str] = SUPPORTED_TIMEFRAMES,
        period: str = "5y",
    ) -> dict[str, pd.DataFrame]:
        """Download 5m/15m/1h/1d style datasets for one ticker."""
        symbol = normalize_ticker(ticker)
        frames: dict[str, pd.DataFrame] = {}
        for interval in intervals:
            self._validate_interval(interval)
            frames[interval] = self.download(symbol, period=period, interval=interval)
        return frames

    def clean_ohlcv(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicate bars and repair common null gaps in OHLCV data."""
        if data.empty:
            raise ValueError("Cannot clean an empty market dataset.")

        frame = data.copy()
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()

        numeric_columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        for column in numeric_columns:
            if column in frame.columns:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")

        price_columns = ["Open", "High", "Low", "Close"]
        frame[price_columns] = frame[price_columns].ffill().bfill()
        if "Adj Close" in frame.columns:
            frame["Adj Close"] = frame["Adj Close"].ffill().bfill()
        if "Volume" not in frame.columns:
            frame["Volume"] = 0
        frame["Volume"] = frame["Volume"].fillna(0).clip(lower=0)

        frame = frame.dropna(subset=price_columns)
        frame.index = pd.to_datetime(frame.index)
        frame.index.name = "Date"
        return frame

    def save_processed(self, data: pd.DataFrame, request: DataRequest) -> Path:
        """Persist cleaned data efficiently and return the saved path."""
        stem = (
            f"{safe_filename(request.ticker)}_"
            f"{safe_filename(request.interval)}_"
            f"{safe_filename(request.period)}_processed"
        )
        parquet_path = self.processed_dir / f"{stem}.parquet"
        try:
            data.to_parquet(parquet_path, index=True, compression="snappy")
            return parquet_path
        except Exception as exc:
            logger.debug("Parquet save skipped for %s: %s", request.ticker, exc)

        csv_path = self.processed_dir / f"{stem}.csv.gz"
        data.to_csv(csv_path, index=True, index_label=data.index.name or "Date", compression="gzip")
        return csv_path

    @staticmethod
    def resolve_period_for_interval(period: str, interval: str) -> str:
        """Keep yfinance intraday requests inside supported lookback windows."""
        long_periods = {"3mo", "6mo", "1y", "2y", "5y", "10y", "max", "ytd"}
        if interval in {"1m", "2m", "5m", "15m", "30m", "90m"} and period in long_periods:
            return "60d"
        if interval in {"60m", "1h"} and period in {"2y", "5y", "10y", "max"}:
            return "730d"
        return period

    @staticmethod
    def _validate_interval(interval: str) -> None:
        if interval not in SUPPORTED_TIMEFRAMES:
            raise ValueError(
                f"Unsupported interval '{interval}'. Supported values: "
                f"{', '.join(SUPPORTED_TIMEFRAMES)}."
            )
