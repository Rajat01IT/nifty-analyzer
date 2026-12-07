from __future__ import annotations

import pandas as pd


PATTERN_HELP = {
    "Bullish candle": ("Close above open: buyers finished the period stronger.", "One candle alone does not establish a trend."),
    "Bearish candle": ("Close below open: sellers finished the period stronger.", "One candle alone does not establish a trend."),
    "Doji": ("Open and close are close together, showing indecision in this period.", "A doji is not automatically a reversal; context and confirmation matter."),
    "Hammer": ("A small body near the high and a long lower wick can show rejection of lower prices.", "The shape is only a candidate reversal pattern; confirm with later price action."),
    "Shooting Star": ("A small body near the low and a long upper wick can show rejection of higher prices.", "The shape is only a candidate reversal pattern; confirm with later price action."),
    "Bullish Engulfing": ("The latest bullish body covers the prior bearish body.", "Body relationships do not guarantee follow-through and ignore broader context."),
    "Bearish Engulfing": ("The latest bearish body covers the prior bullish body.", "Body relationships do not guarantee follow-through and ignore broader context."),
    "Morning Star": ("A three-candle pause followed by a strong bullish candle can signal improving sentiment.", "Gap behavior varies by market; this is a simplified OHLC pattern."),
    "Evening Star": ("A three-candle pause followed by a strong bearish candle can signal weakening sentiment.", "Gap behavior varies by market; this is a simplified OHLC pattern."),
}


def detect_candlestick_patterns(frame: pd.DataFrame) -> list[dict[str, str]]:
    if not {"Open", "High", "Low", "Close"}.issubset(frame.columns):
        raise ValueError("Pattern detection requires OHLC columns.")
    if frame.empty:
        return []

    found: list[dict[str, str]] = []
    for position in range(len(frame)):
        row = frame.iloc[position]
        open_, high, low, close = (float(row[key]) for key in ("Open", "High", "Low", "Close"))
        body = abs(close - open_)
        span = max(high - low, 1e-12)
        upper = high - max(open_, close)
        lower = min(open_, close) - low
        names: list[str] = []
        if body / span <= 0.1:
            names.append("Doji")
        else:
            names.append("Bullish candle" if close > open_ else "Bearish candle")
            if lower >= 2 * body and upper <= 0.35 * span and close >= low + 0.6 * span:
                names.append("Hammer")
            if upper >= 2 * body and lower <= 0.35 * span and close <= low + 0.4 * span:
                names.append("Shooting Star")

        if position >= 1:
            prior = frame.iloc[position - 1]
            prior_open, prior_close = float(prior["Open"]), float(prior["Close"])
            if prior_close < prior_open < close and open_ <= prior_close and close >= prior_open:
                names.append("Bullish Engulfing")
            if prior_close > prior_open > close and open_ >= prior_close and close <= prior_open:
                names.append("Bearish Engulfing")
        if position >= 2:
            first, middle = frame.iloc[position - 2], frame.iloc[position - 1]
            first_open, first_close = float(first["Open"]), float(first["Close"])
            middle_open, middle_close = float(middle["Open"]), float(middle["Close"])
            midpoint = (first_open + first_close) / 2
            middle_small = abs(middle_close - middle_open) <= abs(first_close - first_open) * 0.5
            if first_close < first_open and middle_small and close > open_ and close > midpoint:
                names.append("Morning Star")
            if first_close > first_open and middle_small and close < open_ and close < midpoint:
                names.append("Evening Star")

        if names:
            timestamp = str(frame.index[position])
            for name in names:
                meaning, limitation = PATTERN_HELP[name]
                found.append(
                    {"timestamp": timestamp, "pattern": name, "meaning": meaning, "limitation": limitation}
                )
    return found
