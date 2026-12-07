import unittest

import numpy as np
import pandas as pd

from nifty_analyzer.analysis import analyze_trend, assess_market
from nifty_analyzer.indicators import calculate_indicators
from nifty_analyzer.market_data import previous_session_close
from nifty_analyzer.patterns import detect_candlestick_patterns


class IndicatorTests(unittest.TestCase):
    def make_frame(self, count=240):
        close = pd.Series(np.linspace(100, 200, count))
        return pd.DataFrame(
            {
                "Open": close.to_numpy() - 0.4,
                "High": close.to_numpy() + 1,
                "Low": close.to_numpy() - 1,
                "Close": close.to_numpy(),
                "Volume": np.full(count, 1000),
            },
            index=pd.date_range("2025-01-01", periods=count, freq="D"),
        )

    def test_indicators_calculate_expected_averages_and_vwap(self):
        frame = self.make_frame()
        frame.index = pd.date_range("2025-01-01", periods=len(frame), freq="5min")
        result = calculate_indicators(frame)
        self.assertAlmostEqual(result["SMA 20"].iloc[-1], 196.0251046, places=5)
        self.assertTrue(np.isfinite(result["EMA 200"].iloc[-1]))
        self.assertTrue(np.isfinite(result["RSI 14"].iloc[-1]))
        self.assertTrue(np.isfinite(result["MACD"].iloc[-1]))
        self.assertTrue(np.isfinite(result["ATR 14"].iloc[-1]))
        self.assertTrue(np.isfinite(result["ADX 14"].iloc[-1]))
        self.assertTrue(np.isfinite(result["VWAP"].iloc[-1]))

    def test_vwap_is_not_reported_for_daily_bars(self):
        frame = self.make_frame(40)
        result = calculate_indicators(frame)
        self.assertNotIn("VWAP", result.columns)

    def test_intraday_vwap_resets_at_each_session(self):
        frame = self.make_frame(4)
        frame.index = pd.DatetimeIndex([
            "2025-01-01 09:15", "2025-01-01 09:20",
            "2025-01-02 09:15", "2025-01-02 09:20",
        ])
        result = calculate_indicators(frame)
        typical = (frame["High"] + frame["Low"] + frame["Close"]) / 3
        self.assertAlmostEqual(result["VWAP"].iloc[2], typical.iloc[2])

    def test_flat_prices_have_neutral_rsi(self):
        frame = self.make_frame(40)
        frame.loc[:, ["Open", "High", "Low", "Close"]] = 100.0
        result = calculate_indicators(frame)
        self.assertEqual(result["RSI 14"].iloc[-1], 50)

    def test_intraday_previous_close_uses_prior_session_not_prior_candle(self):
        frame = pd.DataFrame(
            {"Close": [9.0, 10.0, 11.0]},
            index=pd.DatetimeIndex([
                "2025-01-01 15:30", "2025-01-02 09:15", "2025-01-02 09:30",
            ]),
        )
        self.assertEqual(previous_session_close(frame, "15 minute"), 9.0)
        self.assertEqual(previous_session_close(frame, "Daily"), 10.0)

    def test_pattern_detector_finds_engulfing_and_doji(self):
        frame = pd.DataFrame(
            [
                {"Open": 10, "High": 11, "Low": 8, "Close": 9},
                {"Open": 8.5, "High": 12, "Low": 8, "Close": 11},
                {"Open": 10, "High": 12, "Low": 8, "Close": 10.02},
            ],
            index=pd.date_range("2025-01-01", periods=3),
        )
        found = detect_candlestick_patterns(frame)
        names = {item["pattern"] for item in found}
        self.assertIn("Bullish Engulfing", names)
        self.assertIn("Doji", names)
        self.assertTrue(all(item["limitation"] for item in found))

    def test_assessment_suppresses_stale_data(self):
        frame = calculate_indicators(self.make_frame())
        trend = analyze_trend(frame)
        result = assess_market(frame, trend, True, [])
        self.assertEqual(result["assessment"], "NO TRADE")
        self.assertIn("stale", result["why"][0].lower())

    def test_trend_evidence_is_exposed(self):
        result = analyze_trend(calculate_indicators(self.make_frame()))
        self.assertIn(result["overall"], {"BULLISH", "BEARISH", "SIDEWAYS", "UNCERTAIN"})
        self.assertGreater(len(result["evidence"]), 0)
        self.assertIsNotNone(result["support"])
        self.assertIsNotNone(result["resistance"])


if __name__ == "__main__":
    unittest.main()
