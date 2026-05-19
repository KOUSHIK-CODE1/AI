"""Financial news sentiment features for signals and ML models."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from app.utils import logger, normalize_ticker

try:  # Optional: keeps the project usable without a local transformer runtime.
    from transformers import pipeline
except Exception:  # pragma: no cover - optional dependency
    pipeline = None


POSITIVE_TERMS = {
    "beat",
    "beats",
    "bullish",
    "buy",
    "growth",
    "higher",
    "outperform",
    "profit",
    "profits",
    "record",
    "raises",
    "raised",
    "rally",
    "strong",
    "surge",
    "upside",
    "upgrade",
}
NEGATIVE_TERMS = {
    "bearish",
    "cut",
    "cuts",
    "decline",
    "downgrade",
    "falls",
    "fear",
    "loss",
    "losses",
    "miss",
    "misses",
    "probe",
    "risk",
    "sell",
    "slump",
    "weak",
    "warning",
}


@dataclass
class SentimentResult:
    """Headline-level sentiment output."""

    ticker: str
    score: float
    label: str
    headline_count: int
    headlines: pd.DataFrame
    model_name: str


class NewsSentimentAnalyzer:
    """Score recent financial headlines with FinBERT when available.

    If the optional transformer stack is not installed or model loading fails,
    a small finance-oriented lexicon is used instead. The fallback is deliberately
    simple but deterministic, which is useful for backtests and offline demos.
    """

    def __init__(
        self,
        use_transformer: bool = False,
        model_name: str = "ProsusAI/finbert",
        max_headlines: int = 20,
    ) -> None:
        self.use_transformer = use_transformer
        self.model_name = model_name
        self.max_headlines = max_headlines
        self._classifier: Any | None = None

    def analyze(self, ticker: str) -> SentimentResult:
        symbol = normalize_ticker(ticker)
        headlines = self.fetch_yfinance_news(symbol, limit=self.max_headlines)
        if headlines.empty:
            return SentimentResult(
                ticker=symbol,
                score=0.0,
                label="Neutral",
                headline_count=0,
                headlines=headlines,
                model_name="none",
            )

        scored = headlines.copy()
        scored["Sentiment_Score"] = [
            self.score_text(text) for text in scored["Title"].fillna("")
        ]
        score = float(scored["Sentiment_Score"].mean()) if not scored.empty else 0.0
        return SentimentResult(
            ticker=symbol,
            score=score,
            label=self.label_score(score),
            headline_count=int(len(scored)),
            headlines=scored,
            model_name=self.model_name if self._classifier is not None else "lexicon",
        )

    def add_sentiment_features(
        self,
        data: pd.DataFrame,
        sentiment: SentimentResult,
        carry_days: int = 3,
    ) -> pd.DataFrame:
        """Attach no-leakage headline features to bars by publication date."""
        frame = data.copy()
        frame["News_Sentiment"] = 0.0
        frame["Headline_Count"] = 0.0

        if sentiment.headlines.empty:
            frame["News_Sentiment_Label"] = "Neutral"
            return frame

        news = sentiment.headlines.dropna(subset=["Published"]).copy()
        if news.empty:
            frame.loc[frame.index[-1], "News_Sentiment"] = sentiment.score
            frame.loc[frame.index[-1], "Headline_Count"] = sentiment.headline_count
            frame["News_Sentiment_Label"] = frame["News_Sentiment"].apply(self.label_score)
            return frame

        published = pd.to_datetime(news["Published"], utc=True, errors="coerce")
        news["News_Date"] = published.dt.tz_convert(None).dt.normalize()
        by_date = news.groupby("News_Date").agg(
            News_Sentiment=("Sentiment_Score", "mean"),
            Headline_Count=("Sentiment_Score", "size"),
        )

        bar_dates = pd.to_datetime(frame.index, utc=True).tz_convert(None).normalize()
        aligned = pd.DataFrame(index=frame.index)
        aligned["News_Date"] = bar_dates
        aligned = aligned.join(by_date, on="News_Date")

        sentiment_series = aligned["News_Sentiment"].ffill(limit=carry_days).fillna(0.0)
        count_series = aligned["Headline_Count"].fillna(0.0)
        frame["News_Sentiment"] = sentiment_series.to_numpy()
        frame["Headline_Count"] = count_series.to_numpy()
        frame["News_Sentiment_Label"] = frame["News_Sentiment"].apply(self.label_score)
        return frame

    def fetch_yfinance_news(self, ticker: str, limit: int = 20) -> pd.DataFrame:
        """Fetch recent Yahoo Finance headlines without failing the pipeline."""
        try:
            items = yf.Ticker(ticker).news or []
        except Exception as exc:
            logger.warning("News sentiment skipped for %s: %s", ticker, exc)
            items = []

        records: list[dict[str, Any]] = []
        for item in items[:limit]:
            record = self._parse_news_item(item)
            if record["Title"]:
                records.append(record)
        return pd.DataFrame(records)

    def score_text(self, text: str) -> float:
        clean = text.strip()
        if not clean:
            return 0.0
        if self.use_transformer and pipeline is not None:
            try:
                return self._score_with_transformer(clean)
            except Exception as exc:
                logger.debug("Transformer sentiment fell back to lexicon: %s", exc)
        return self._score_with_lexicon(clean)

    def _score_with_transformer(self, text: str) -> float:
        if self._classifier is None:
            self._classifier = pipeline("sentiment-analysis", model=self.model_name)

        result = self._classifier(text, truncation=True)[0]
        label = str(result.get("label", "")).lower()
        score = float(result.get("score", 0.0))
        if "positive" in label:
            return score
        if "negative" in label:
            return -score
        return 0.0

    @staticmethod
    def _score_with_lexicon(text: str) -> float:
        words = re.findall(r"[A-Za-z']+", text.lower())
        if not words:
            return 0.0
        positive = sum(word in POSITIVE_TERMS for word in words)
        negative = sum(word in NEGATIVE_TERMS for word in words)
        raw = positive - negative
        if raw == 0:
            return 0.0
        return float(np.clip(raw / math.sqrt(len(words)), -1.0, 1.0))

    @staticmethod
    def label_score(score: float) -> str:
        if score >= 0.15:
            return "Positive"
        if score <= -0.15:
            return "Negative"
        return "Neutral"

    @staticmethod
    def _parse_news_item(item: dict[str, Any]) -> dict[str, Any]:
        content = item.get("content", {}) if isinstance(item.get("content"), dict) else {}
        title = item.get("title") or content.get("title") or ""
        publisher = item.get("publisher") or content.get("provider", {}).get("displayName") or ""
        link = item.get("link") or content.get("canonicalUrl", {}).get("url") or ""

        published: datetime | None = None
        timestamp = item.get("providerPublishTime")
        if timestamp:
            published = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        elif content.get("pubDate"):
            try:
                published = pd.to_datetime(content["pubDate"], utc=True).to_pydatetime()
            except Exception:
                published = None

        return {
            "Title": str(title),
            "Publisher": str(publisher),
            "Link": str(link),
            "Published": published,
        }
