from __future__ import annotations

from typing import Any

import pandas as pd


def _levels(frame: pd.DataFrame) -> tuple[float | None, float | None]:
    if len(frame) < 10:
        return None, None
    recent = frame.tail(60)
    pivots_low = recent["Low"][(recent["Low"] < recent["Low"].shift(1)) & (recent["Low"] <= recent["Low"].shift(-1))]
    pivots_high = recent["High"][(recent["High"] > recent["High"].shift(1)) & (recent["High"] >= recent["High"].shift(-1))]
    price = float(recent["Close"].iloc[-1])
    supports = pivots_low[pivots_low < price]
    resistances = pivots_high[pivots_high > price]
    support = float(supports.iloc[-1]) if not supports.empty else float(recent["Low"].min())
    resistance = float(resistances.iloc[-1]) if not resistances.empty else float(recent["High"].max())
    return support, resistance


def _market_structure(frame: pd.DataFrame) -> str:
    recent = frame.tail(60)
    highs = recent["High"][
        (recent["High"] > recent["High"].shift(1))
        & (recent["High"] >= recent["High"].shift(-1))
    ].tolist()
    lows = recent["Low"][
        (recent["Low"] < recent["Low"].shift(1))
        & (recent["Low"] <= recent["Low"].shift(-1))
    ].tolist()
    if len(highs) < 2 or len(lows) < 2:
        return "Insufficient swing points"
    higher_highs, higher_lows = highs[-1] > highs[-2], lows[-1] > lows[-2]
    lower_highs, lower_lows = highs[-1] < highs[-2], lows[-1] < lows[-2]
    if higher_highs and higher_lows:
        return "Higher highs and higher lows"
    if lower_highs and lower_lows:
        return "Lower highs and lower lows"
    return "Mixed swing structure"


def analyze_trend(frame: pd.DataFrame) -> dict[str, Any]:
    if frame.empty:
        raise ValueError("Trend analysis requires market bars.")
    latest = frame.iloc[-1]
    close = float(latest["Close"])
    ema20, ema50 = latest.get("EMA 20"), latest.get("EMA 50")
    rsi, macd, signal = latest.get("RSI 14"), latest.get("MACD"), latest.get("MACD Signal")
    support, resistance = _levels(frame)
    structure = _market_structure(frame)

    evidence: list[str] = []
    bullish, bearish = 0, 0
    if pd.notna(ema20):
        if close > ema20:
            bullish += 1
            evidence.append("Close is above EMA 20.")
        else:
            bearish += 1
            evidence.append("Close is below EMA 20.")
    if pd.notna(ema20) and pd.notna(ema50):
        if ema20 > ema50:
            bullish += 1
            evidence.append("EMA 20 is above EMA 50.")
        else:
            bearish += 1
            evidence.append("EMA 20 is below EMA 50.")
    if pd.notna(rsi):
        if rsi > 55:
            bullish += 1
            evidence.append(f"RSI 14 is {rsi:.1f}, above 55.")
        elif rsi < 45:
            bearish += 1
            evidence.append(f"RSI 14 is {rsi:.1f}, below 45.")
        else:
            evidence.append(f"RSI 14 is {rsi:.1f}, in the 45–55 middle range.")
    if pd.notna(macd) and pd.notna(signal):
        if macd > signal:
            bullish += 1
            evidence.append("MACD is above its signal line.")
        else:
            bearish += 1
            evidence.append("MACD is below its signal line.")
    if structure == "Higher highs and higher lows":
        bullish += 1
        evidence.append("Recent swing structure shows higher highs and higher lows.")
    elif structure == "Lower highs and lower lows":
        bearish += 1
        evidence.append("Recent swing structure shows lower highs and lower lows.")
    else:
        evidence.append(f"Recent swing structure: {structure.lower()}.")

    prior = frame.iloc[-21:-1] if len(frame) > 20 else frame.iloc[:-1]
    breakout = bool(not prior.empty and close > float(prior["High"].max()))
    breakdown = bool(not prior.empty and close < float(prior["Low"].min()))
    if breakout:
        bullish += 1
        evidence.append("Latest close is above the previous 20-bar high (breakout condition; confirmation is not assured).")
    elif breakdown:
        bearish += 1
        evidence.append("Latest close is below the previous 20-bar low (breakdown condition; confirmation is not assured).")
    else:
        evidence.append("No close beyond the previous 20-bar range.")

    if bullish >= 3 and bullish > bearish:
        overall = "BULLISH"
    elif bearish >= 3 and bearish > bullish:
        overall = "BEARISH"
    elif bullish == bearish:
        overall = "SIDEWAYS" if bullish + bearish >= 2 else "UNCERTAIN"
    else:
        overall = "UNCERTAIN"

    short_term = "Bullish" if bullish > bearish else "Bearish" if bearish > bullish else "Mixed"
    medium = "Bullish" if pd.notna(ema50) and close > ema50 else "Bearish" if pd.notna(ema50) else "Insufficient history"
    atr = latest.get("ATR 14")
    volatility = "Unavailable"
    if pd.notna(atr) and close:
        volatility = "Elevated" if float(atr) / close > 0.015 else "Moderate/low"
    return {
        "overall": overall,
        "short_term": short_term,
        "medium_term": medium,
        "momentum": (
            "RSI overbought zone" if pd.notna(rsi) and rsi >= 70
            else "RSI oversold zone" if pd.notna(rsi) and rsi <= 30
            else "Neutral/mixed" if pd.isna(rsi) or 45 <= rsi <= 55
            else "Positive" if rsi > 55 else "Negative"
        ),
        "volatility": volatility,
        "structure": structure,
        "support": support,
        "resistance": resistance,
        "breakout": breakout,
        "breakdown": breakdown,
        "bullish_evidence": bullish,
        "bearish_evidence": bearish,
        "evidence": evidence,
    }


def assess_market(
    frame: pd.DataFrame,
    trend: dict[str, Any],
    stale: bool,
    pattern_names: list[str],
    real_options_context: str | None = None,
) -> dict[str, Any]:
    if stale:
        return {"assessment": "NO TRADE", "why": ["Market data is stale."], "invalidates": "Refresh with a fresh, successful feed before reassessing."}
    if len(frame) < 50 or pd.isna(frame.iloc[-1].get("ATR 14")):
        return {"assessment": "NO TRADE", "why": ["At least 50 bars and a valid ATR are required."], "invalidates": "Collect a sufficient, current price history."}

    side = trend["overall"]
    strength = max(trend["bullish_evidence"], trend["bearish_evidence"])
    if side not in {"BULLISH", "BEARISH"} or strength < 3:
        return {
            "assessment": "SIDEWAYS MARKET",
            "why": trend["evidence"],
            "invalidates": "A decisive close beyond the recent range accompanied by independent confirming evidence would change this assessment.",
        }

    latest = frame.iloc[-1]
    price = float(latest["Close"])
    atr = float(latest["ATR 14"])
    direction = 1 if side == "BULLISH" else -1
    stop = price - direction * 1.2 * atr
    target = price + direction * 2.0 * 1.2 * atr
    risk = abs(price - stop)
    rr = abs(target - price) / risk if risk else 0
    why = list(trend["evidence"])
    matching_patterns = [name for name in pattern_names if ("Bullish" in name if direction > 0 else "Bearish" in name)]
    if matching_patterns:
        why.append("Recent candle context includes: " + ", ".join(matching_patterns[:3]) + ".")
    else:
        why.append("No matching detected reversal/engulfing pattern; candle evidence is limited.")
    why.append("Options-chain metrics were not used; the available chain is demo-only.")
    if real_options_context:
        why.append("An authorized options provider supplied additional context: " + real_options_context)
    return {
        "assessment": "BULLISH SETUP" if direction > 0 else "BEARISH SETUP",
        "direction": "CE" if direction > 0 else "PE",
        "entry_condition": f"Educational underlying-index condition: wait for a fresh bar close {'above' if direction > 0 else 'below'} {price:.2f}; this is not an option premium.",
        "invalidation": f"A move through {stop:.2f} invalidates this example. This is an ATR-based index-point illustration.",
        "stop": stop,
        "target": target,
        "rr": rr,
        "confidence": round(min(90, 50 + 10 * min(strength, 4)), 0),
        "why": why,
        "invalidates": "A close beyond the example invalidation level, stale data, or materially conflicting new evidence. The score is a rule count, not a calibrated probability.",
    }


def explain_with_optional_llm(
    assessment: dict[str, Any],
    indicators: dict[str, float],
    enabled: bool,
) -> str | None:
    if not enabled:
        return None
    import json
    import os
    from urllib.request import Request, urlopen

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return "LLM explanation is enabled, but OPENAI_API_KEY is not set; only the local transparent rule-based assessment is available."
    endpoint = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions").rstrip("/")
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "messages": [
            {
                "role": "system",
                "content": "Explain this educational market assessment to a beginner in 3 short sentences. Do not give financial advice or certainty; mention limitations. Never invent data.",
            },
            {"role": "user", "content": json.dumps({"assessment": assessment, "indicators": indicators})},
        ],
        "temperature": 0.2,
    }
    request = Request(
        endpoint,
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=15) as response:
            response_body = json.loads(response.read().decode())
        return str(response_body["choices"][0]["message"]["content"])
    except Exception as exc:
        return f"Optional LLM request failed ({exc}); the local assessment above remains available."
