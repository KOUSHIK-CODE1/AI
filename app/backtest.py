"""Risk-aware strategy backtesting utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from app.utils import logger

try:
    import backtrader as bt
except Exception:  # pragma: no cover - optional dependency
    bt = None


@dataclass(frozen=True)
class BacktestConfig:
    """Backtest and risk-management settings."""

    initial_capital: float = 10_000.0
    fee_rate: float = 0.001
    risk_free_rate: float = 0.0
    risk_per_trade: float = 0.01
    max_position_pct: float = 0.35
    stop_loss_atr_multiplier: float = 1.2
    take_profit_risk_reward: float = 1.0
    trailing_stop_atr_multiplier: float = 1.4
    min_confidence: float = 55.0
    min_bars_between_trades: int = 5
    min_hold_bars: int = 2
    engine: str = "auto"


@dataclass
class BacktestResult:
    """Backtest outputs used by the CLI and dashboard."""

    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    metrics: dict[str, float]
    engine: str = "pandas"


class StrategyBacktester:
    """Simulate a long-only confirmation strategy with risk controls."""

    buy_signals = {"Buy", "Strong Buy"}
    sell_signals = {"Sell", "Strong Sell"}

    def __init__(self, config: BacktestConfig | None = None) -> None:
        self.config = config or BacktestConfig()

    def run(self, data: pd.DataFrame, signal_col: str = "Trade_Signal") -> BacktestResult:
        if data.empty:
            raise ValueError("Cannot backtest an empty DataFrame.")
        if signal_col not in data.columns:
            raise ValueError(f"Signal column '{signal_col}' not found.")

        if self.config.engine in {"auto", "backtrader"} and bt is not None:
            try:
                return self._run_backtrader(data, signal_col)
            except Exception as exc:
                logger.warning("Backtrader engine failed; using pandas fallback: %s", exc)
                if self.config.engine == "backtrader":
                    raise

        return self._run_pandas(data, signal_col)

    def _run_pandas(self, data: pd.DataFrame, signal_col: str) -> BacktestResult:
        frame = self._prepare_frame(data, signal_col)
        cash = float(self.config.initial_capital)
        shares = 0.0
        entry_date: Any | None = None
        entry_price = 0.0
        entry_cost = 0.0
        entry_fee = 0.0
        entry_bar = -1
        last_exit_bar = -10_000
        stop_price = 0.0
        take_profit_price = 0.0
        highest_price = 0.0
        trades: list[dict[str, Any]] = []
        curve: list[dict[str, Any]] = []

        for bar_index, (date, row) in enumerate(frame.iterrows()):
            close = float(row["Close"])
            high = float(row["High"])
            low = float(row["Low"])
            atr = self._safe_atr(row, close)
            signal = str(row[signal_col])
            confidence = float(row.get("Signal_Confidence", 0.0))

            if close <= 0 or np.isnan(close):
                continue

            exit_reason = ""
            exit_price = close

            if shares > 0:
                highest_price = max(highest_price, high)
                trailing_stop = highest_price - atr * self.config.trailing_stop_atr_multiplier
                stop_price = max(stop_price, trailing_stop)

                if low <= stop_price:
                    exit_reason = "STOP_LOSS"
                    exit_price = stop_price
                elif high >= take_profit_price:
                    exit_reason = "TAKE_PROFIT"
                    exit_price = take_profit_price
                elif (
                    signal in self.sell_signals
                    and confidence >= self.config.min_confidence
                    and bar_index - entry_bar >= self.config.min_hold_bars
                ):
                    exit_reason = "SIGNAL_EXIT"
                    exit_price = close

                if exit_reason:
                    gross_value = shares * exit_price
                    exit_fee = gross_value * self.config.fee_rate
                    exit_cash = gross_value - exit_fee
                    cash += exit_cash
                    pnl = exit_cash - entry_cost
                    return_pct = pnl / entry_cost if entry_cost else 0.0
                    trades.append(
                        {
                            "Entry_Date": entry_date,
                            "Exit_Date": date,
                            "Entry_Price": entry_price,
                            "Exit_Price": exit_price,
                            "Shares": shares,
                            "Entry_Fee": entry_fee,
                            "Exit_Fee": exit_fee,
                            "PnL": pnl,
                            "Return_Pct": return_pct * 100,
                            "Holding_Bars": bar_index - entry_bar,
                            "Exit_Reason": exit_reason,
                            "Signal": signal,
                            "Confidence": confidence,
                        }
                    )
                    shares = 0.0
                    entry_date = None
                    entry_price = 0.0
                    entry_cost = 0.0
                    entry_fee = 0.0
                    entry_bar = -1
                    stop_price = 0.0
                    take_profit_price = 0.0
                    highest_price = 0.0
                    last_exit_bar = bar_index

            if (
                shares == 0
                and signal in self.buy_signals
                and confidence >= self.config.min_confidence
                and bar_index - last_exit_bar >= self.config.min_bars_between_trades
                and cash > 0
            ):
                stop_distance = max(
                    atr * self.config.stop_loss_atr_multiplier,
                    close * 0.005,
                )
                risk_cash = cash * self.config.risk_per_trade
                risk_sized_shares = risk_cash / stop_distance
                capped_shares = (cash * self.config.max_position_pct) / (
                    close * (1 + self.config.fee_rate)
                )
                target_shares = max(min(risk_sized_shares, capped_shares), 0.0)
                gross_cost = target_shares * close
                fee = gross_cost * self.config.fee_rate
                total_cost = gross_cost + fee

                if total_cost > cash and close > 0:
                    target_shares = cash / (close * (1 + self.config.fee_rate))
                    gross_cost = target_shares * close
                    fee = gross_cost * self.config.fee_rate
                    total_cost = gross_cost + fee

                if target_shares > 0 and total_cost > 1:
                    shares = target_shares
                    cash -= total_cost
                    entry_date = date
                    entry_price = close
                    entry_cost = total_cost
                    entry_fee = fee
                    entry_bar = bar_index
                    highest_price = high
                    stop_price = close - stop_distance
                    take_profit_price = close + stop_distance * self.config.take_profit_risk_reward

            portfolio_value = cash + shares * close
            curve.append(
                {
                    "Date": date,
                    "Close": close,
                    "Signal": signal,
                    "Confidence": confidence,
                    "Cash": cash,
                    "Shares": shares,
                    "Position_Value": shares * close,
                    "Portfolio_Value": portfolio_value,
                    "Stop_Price": stop_price if shares > 0 else np.nan,
                    "Take_Profit": take_profit_price if shares > 0 else np.nan,
                }
            )

        equity_curve = pd.DataFrame(curve).set_index("Date")
        trades_frame = pd.DataFrame(trades)
        metrics = self._calculate_metrics(frame, equity_curve, trades_frame)
        return BacktestResult(
            equity_curve=equity_curve,
            trades=trades_frame,
            metrics=metrics,
            engine="pandas",
        )

    def _run_backtrader(self, data: pd.DataFrame, signal_col: str) -> BacktestResult:
        """Run the same strategy through backtrader when the dependency exists."""
        if bt is None:
            raise RuntimeError("backtrader is not installed.")

        frame = self._prepare_frame(data, signal_col)
        frame["Signal_Code"] = np.select(
            [frame[signal_col].isin(self.buy_signals), frame[signal_col].isin(self.sell_signals)],
            [1, -1],
            default=0,
        )

        class SignalData(bt.feeds.PandasData):
            lines = ("signal_code", "signal_confidence", "atr")
            params = (
                ("signal_code", "Signal_Code"),
                ("signal_confidence", "Signal_Confidence"),
                ("atr", "ATR"),
            )

        config = self.config

        class RiskStrategy(bt.Strategy):
            params = (("config", config),)

            def __init__(self) -> None:
                self.order = None
                self.entry_bar = -1
                self.last_exit_bar = -10_000
                self.stop_price = 0.0
                self.take_profit = 0.0
                self.highest_price = 0.0
                self.entry_price = 0.0
                self.entry_cost = 0.0
                self.entry_fee = 0.0
                self.entry_date = None
                self.equity_log: list[dict[str, Any]] = []
                self.trade_log: list[dict[str, Any]] = []

            def next(self) -> None:
                close = float(self.data.close[0])
                high = float(self.data.high[0])
                low = float(self.data.low[0])
                atr = float(self.data.atr[0]) if not np.isnan(float(self.data.atr[0])) else close * 0.02
                signal_code = int(self.data.signal_code[0])
                confidence = float(self.data.signal_confidence[0])
                date = self.data.datetime.datetime(0)

                if self.order:
                    return

                if self.position:
                    self.highest_price = max(self.highest_price, high)
                    trailing_stop = self.highest_price - atr * self.p.config.trailing_stop_atr_multiplier
                    self.stop_price = max(self.stop_price, trailing_stop)
                    exit_reason = ""
                    if low <= self.stop_price:
                        exit_reason = "STOP_LOSS"
                    elif high >= self.take_profit:
                        exit_reason = "TAKE_PROFIT"
                    elif (
                        signal_code < 0
                        and confidence >= self.p.config.min_confidence
                        and len(self) - self.entry_bar >= self.p.config.min_hold_bars
                    ):
                        exit_reason = "SIGNAL_EXIT"

                    if exit_reason:
                        self.order = self.close()
                        self.pending_exit_reason = exit_reason

                elif (
                    signal_code > 0
                    and confidence >= self.p.config.min_confidence
                    and len(self) - self.last_exit_bar >= self.p.config.min_bars_between_trades
                ):
                    cash = self.broker.getcash()
                    stop_distance = max(
                        atr * self.p.config.stop_loss_atr_multiplier,
                        close * 0.005,
                    )
                    risk_shares = cash * self.p.config.risk_per_trade / stop_distance
                    capped_shares = cash * self.p.config.max_position_pct / close
                    size = min(risk_shares, capped_shares)
                    if size > 0:
                        self.entry_bar = len(self)
                        self.entry_date = date
                        self.entry_price = close
                        self.entry_fee = size * close * self.p.config.fee_rate
                        self.entry_cost = size * close + self.entry_fee
                        self.stop_price = close - stop_distance
                        self.take_profit = close + stop_distance * self.p.config.take_profit_risk_reward
                        self.highest_price = high
                        self.order = self.buy(size=size)

                self.equity_log.append(
                    {
                        "Date": date,
                        "Close": close,
                        "Signal": signal_code,
                        "Confidence": confidence,
                        "Cash": self.broker.getcash(),
                        "Shares": float(self.position.size),
                        "Position_Value": float(self.position.size) * close,
                        "Portfolio_Value": self.broker.getvalue(),
                        "Stop_Price": self.stop_price if self.position else np.nan,
                        "Take_Profit": self.take_profit if self.position else np.nan,
                    }
                )

            def notify_order(self, order: Any) -> None:
                if order.status not in [order.Completed, order.Canceled, order.Margin, order.Rejected]:
                    return
                if order.status == order.Completed and order.issell():
                    exit_price = float(order.executed.price)
                    exit_fee = float(order.executed.comm)
                    cash = float(order.executed.value - exit_fee)
                    pnl = cash - self.entry_cost
                    self.trade_log.append(
                        {
                            "Entry_Date": self.entry_date,
                            "Exit_Date": self.data.datetime.datetime(0),
                            "Entry_Price": self.entry_price,
                            "Exit_Price": exit_price,
                            "Shares": abs(float(order.executed.size)),
                            "Entry_Fee": self.entry_fee,
                            "Exit_Fee": exit_fee,
                            "PnL": pnl,
                            "Return_Pct": pnl / self.entry_cost * 100 if self.entry_cost else 0.0,
                            "Holding_Bars": len(self) - self.entry_bar,
                            "Exit_Reason": getattr(self, "pending_exit_reason", "SIGNAL_EXIT"),
                            "Signal": "SELL",
                            "Confidence": float(self.data.signal_confidence[0]),
                        }
                    )
                    self.last_exit_bar = len(self)
                self.order = None

        cerebro = bt.Cerebro()
        cerebro.adddata(SignalData(dataname=frame))
        cerebro.addstrategy(RiskStrategy)
        cerebro.broker.setcash(self.config.initial_capital)
        cerebro.broker.setcommission(commission=self.config.fee_rate)
        strategies = cerebro.run()
        strategy = strategies[0]

        equity_curve = pd.DataFrame(strategy.equity_log).set_index("Date")
        trades_frame = pd.DataFrame(strategy.trade_log)
        metrics = self._calculate_metrics(frame, equity_curve, trades_frame)
        return BacktestResult(
            equity_curve=equity_curve,
            trades=trades_frame,
            metrics=metrics,
            engine="backtrader",
        )

    def _calculate_metrics(
        self,
        data: pd.DataFrame,
        equity_curve: pd.DataFrame,
        trades: pd.DataFrame,
    ) -> dict[str, float]:
        final_value = (
            float(equity_curve["Portfolio_Value"].iloc[-1])
            if not equity_curve.empty
            else self.config.initial_capital
        )
        total_return = final_value / self.config.initial_capital - 1

        first_close = float(data["Close"].iloc[0])
        last_close = float(data["Close"].iloc[-1])
        benchmark_return = last_close / first_close - 1 if first_close else 0.0

        returns = equity_curve["Portfolio_Value"].pct_change().dropna()
        periods_per_year = self._periods_per_year(equity_curve.index)
        if returns.std(ddof=0) > 0:
            period_rf = self.config.risk_free_rate / periods_per_year
            sharpe = (
                (returns - period_rf).mean()
                / returns.std(ddof=0)
                * np.sqrt(periods_per_year)
            )
        else:
            sharpe = 0.0

        rolling_peak = equity_curve["Portfolio_Value"].cummax()
        drawdown = equity_curve["Portfolio_Value"] / rolling_peak - 1
        max_drawdown = float(drawdown.min()) if not drawdown.empty else 0.0

        closed_trades = trades.copy()
        wins = closed_trades[closed_trades["PnL"] > 0] if not closed_trades.empty else closed_trades
        losses = closed_trades[closed_trades["PnL"] < 0] if not closed_trades.empty else closed_trades
        gross_profit = float(wins["PnL"].sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses["PnL"].sum())) if not losses.empty else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss else (np.inf if gross_profit else 0.0)
        win_rate = len(wins) / len(closed_trades) if len(closed_trades) else 0.0
        avg_trade_return = (
            float(closed_trades["Return_Pct"].mean()) if not closed_trades.empty else 0.0
        )
        exposure = (
            float((equity_curve["Position_Value"] > 0).mean() * 100)
            if not equity_curve.empty
            else 0.0
        )

        days = max((data.index[-1] - data.index[0]).days, 1)
        annualized_return = (1 + total_return) ** (365 / days) - 1

        return {
            "initial_capital": float(self.config.initial_capital),
            "final_value": final_value,
            "total_return_pct": total_return * 100,
            "annualized_return_pct": annualized_return * 100,
            "benchmark_return_pct": benchmark_return * 100,
            "sharpe_ratio": float(sharpe),
            "max_drawdown_pct": max_drawdown * 100,
            "trade_count": float(len(closed_trades)),
            "winning_trade_count": float(len(wins)),
            "win_rate_pct": win_rate * 100,
            "profit_factor": float(profit_factor),
            "average_trade_return_pct": avg_trade_return,
            "exposure_pct": exposure,
        }

    @staticmethod
    def _prepare_frame(data: pd.DataFrame, signal_col: str) -> pd.DataFrame:
        frame = data.copy()
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        if "Signal_Confidence" not in frame.columns:
            frame["Signal_Confidence"] = 0.0
        if "ATR" not in frame.columns:
            frame["ATR"] = frame["Close"].abs() * 0.02
        frame["ATR"] = frame["ATR"].replace([np.inf, -np.inf], np.nan)
        frame["ATR"] = frame["ATR"].fillna(frame["Close"].abs() * 0.02)
        frame[signal_col] = frame[signal_col].fillna("Hold")
        return frame

    @staticmethod
    def _safe_atr(row: pd.Series, close: float) -> float:
        atr = float(row.get("ATR", close * 0.02))
        if np.isnan(atr) or atr <= 0:
            return close * 0.02
        return atr

    @staticmethod
    def _periods_per_year(index: pd.Index) -> float:
        if len(index) < 3:
            return 252.0
        deltas = pd.Series(index).diff().dropna()
        if deltas.empty:
            return 252.0
        seconds = deltas.median().total_seconds()
        if seconds <= 5 * 60:
            return 252.0 * 78
        if seconds <= 15 * 60:
            return 252.0 * 26
        if seconds <= 60 * 60:
            return 252.0 * 6.5
        if seconds <= 36 * 60 * 60:
            return 252.0
        return 52.0
