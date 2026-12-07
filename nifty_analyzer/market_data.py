from __future__ import annotations

from datetime import datetime, time
from typing import Protocol
from zoneinfo import ZoneInfo

import pandas as pd

from .config import MarketSnapshot, TIMEFRAMES


class MarketDataAdapter(Protocol):
    """Interface for delayed public data or a future authorized data provider."""

    name: str

    def history(self, ticker: str, interval: str, period: str) -> pd.DataFrame: ...


class YahooFinanceAdapter:
    name = "Yahoo Finance (delayed; not exchange-authoritative)"

    def history(self, ticker: str, interval: str, period: str) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:
            raise RuntimeError(
                "Yahoo Finance support is not installed. Install requirements.txt."
            ) from exc

        try:
            frame = yf.Ticker(ticker).history(
                period=period, interval=interval, auto_adjust=False
            )
        except Exception as exc:
            raise RuntimeError(f"Yahoo Finance request failed: {exc}") from exc
        if frame.empty:
            raise RuntimeError("The data provider returned no historical bars.")

        frame.columns = [str(column).title() for column in frame.columns]
        required = {"Open", "High", "Low", "Close"}
        if not required.issubset(frame.columns):
            raise RuntimeError("The data provider response is missing OHLC fields.")
        return frame


def market_session_status(now: datetime | None = None) -> str:
    india = ZoneInfo("Asia/Kolkata")
    local_now = (now or datetime.now(india)).astimezone(india)
    if local_now.weekday() > 4:
        return "Closed · weekend"
    if time(9, 15) <= local_now.time() <= time(15, 30):
        return "Open · holiday calendar not checked"
    return "Closed · outside regular hours"


def previous_session_close(frame: pd.DataFrame, timeframe: str) -> float | None:
    if "Close" not in frame or len(frame) < 2:
        return None
    if timeframe == "Daily":
        return float(frame["Close"].iloc[-2])
    if not isinstance(frame.index, pd.DatetimeIndex):
        return None
    index = (
        frame.index.tz_convert("Asia/Kolkata")
        if frame.index.tz is not None
        else frame.index
    )
    latest_session = index[-1].date()
    previous_positions = [
        position for position, timestamp in enumerate(index)
        if timestamp.date() < latest_session
    ]
    if not previous_positions:
        return None
    return float(frame["Close"].iloc[previous_positions[-1]])


def load_market_data(
    adapter: MarketDataAdapter,
    ticker: str,
    timeframe: str,
    now: datetime | None = None,
) -> tuple[pd.DataFrame, MarketSnapshot]:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    interval, period = TIMEFRAMES[timeframe]
    frame = adapter.history(ticker, interval, period)
    frame = frame.dropna(subset=["Open", "High", "Low", "Close"]).copy()
    if frame.empty:
        raise RuntimeError("No complete OHLC bars are available.")

    india = ZoneInfo("Asia/Kolkata")
    current = (now or datetime.now(india)).astimezone(india)
    last_timestamp = pd.Timestamp(frame.index[-1])
    if last_timestamp.tzinfo is None:
        last_timestamp = last_timestamp.tz_localize(india)
    else:
        last_timestamp = last_timestamp.tz_convert(india)
    age_minutes = max(0.0, (current - last_timestamp.to_pydatetime()).total_seconds() / 60)
    intraday = timeframe != "Daily"
    if intraday and market_session_status(current).startswith("Open") and age_minutes > 30:
        status = "Stale"
        message = "Latest intraday bar is over 30 minutes old during scheduled market hours."
    elif not intraday and age_minutes > 3 * 24 * 60:
        status = "Stale"
        message = "Latest daily bar is over three days old."
    else:
        status = "Delayed"
        message = "Yahoo Finance timestamps are provider-reported; real-time delivery is not verified."

    snapshot = MarketSnapshot(
        ticker=ticker,
        timeframe=timeframe,
        source=adapter.name,
        fetched_at=current.isoformat(timespec="seconds"),
        last_bar_at=last_timestamp.isoformat(timespec="seconds"),
        status=status,
        message=message,
    )
    return frame, snapshot
