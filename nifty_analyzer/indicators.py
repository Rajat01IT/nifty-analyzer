from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"High", "Low", "Close"}
    if not required.issubset(frame.columns):
        raise ValueError("Indicator calculations require High, Low, and Close columns.")
    if frame.empty:
        raise ValueError("At least one OHLC row is required.")

    result = frame.copy()
    close, high, low = result["Close"], result["High"], result["Low"]
    for period in (9, 20, 50, 200):
        result[f"EMA {period}"] = close.ewm(span=period, adjust=False, min_periods=period).mean()
    for period in (20, 50):
        result[f"SMA {period}"] = close.rolling(period, min_periods=period).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = -delta.clip(upper=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain.div(loss.replace(0, np.nan))
    result["RSI 14"] = 100 - 100 / (1 + rs)
    result.loc[(loss == 0) & (gain > 0), "RSI 14"] = 100
    result.loc[(gain == 0) & (loss == 0), "RSI 14"] = 50

    result["MACD"] = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    result["MACD Signal"] = result["MACD"].ewm(span=9, adjust=False).mean()
    result["MACD Histogram"] = result["MACD"] - result["MACD Signal"]

    middle = close.rolling(20, min_periods=20).mean()
    deviation = close.rolling(20, min_periods=20).std(ddof=0)
    result["BB Middle"] = middle
    result["BB Upper"] = middle + 2 * deviation
    result["BB Lower"] = middle - 2 * deviation

    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    result["ATR 14"] = true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = result["ATR 14"].replace(0, np.nan)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / atr
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    result["ADX 14"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    intraday_index = (
        isinstance(result.index, pd.DatetimeIndex)
        and len(result.index) > 1
        and result.index.to_series().diff().dropna().median() < pd.Timedelta(days=1)
    )
    if (
        intraday_index
        and "Volume" in result.columns
        and result["Volume"].fillna(0).gt(0).any()
    ):
        typical = (high + low + close) / 3
        usable_volume = result["Volume"].fillna(0).clip(lower=0)
        session_dates = (
            result.index.tz_convert("Asia/Kolkata").date
            if result.index.tz is not None
            else result.index.date
        )
        weighted_price = (typical * usable_volume).groupby(session_dates).cumsum()
        cumulative_volume = usable_volume.groupby(session_dates).cumsum().replace(0, np.nan)
        result["VWAP"] = weighted_price / cumulative_volume
    return result
