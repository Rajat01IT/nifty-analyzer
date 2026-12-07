import unittest
from datetime import date, datetime

from nifty_analyzer.options import black_scholes, build_demo_chain, summarize_chain


class OptionsTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 1, 1, 10, 0)
        self.expiry = date(2026, 2, 1)

    def test_greeks_have_correct_signs_and_put_call_parity(self):
        call = black_scholes(100, 100, self.expiry, 0.2, 0.05, "CE", now=self.now)
        put = black_scholes(100, 100, self.expiry, 0.2, 0.05, "PE", now=self.now)
        self.assertGreater(call["delta"], 0)
        self.assertLess(put["delta"], 0)
        self.assertGreater(call["gamma"], 0)
        self.assertLess(call["theta_per_day"], 0)
        self.assertGreater(call["vega_per_1pct"], 0)
        self.assertAlmostEqual(
            call["theoretical_price"] - put["theoretical_price"],
            100 - 100 * (2.718281828459045 ** (-0.05 * 31 / 365)),
            delta=0.03,
        )

    def test_rejects_expired_contract_and_invalid_option(self):
        with self.assertRaisesRegex(ValueError, "future"):
            black_scholes(100, 100, date(2025, 1, 1), 0.2, 0.05, "CE", now=self.now)
        with self.assertRaisesRegex(ValueError, "CE or PE"):
            black_scholes(100, 100, self.expiry, 0.2, 0.05, "XX", now=self.now)

    def test_demo_chain_is_labeled_synthetic_and_metrics_are_computable(self):
        chain = build_demo_chain(24000, strikes_each_side=4)
        self.assertEqual(len(chain), 9)
        self.assertIn("CE OI (synthetic)", chain.columns)
        metrics = summarize_chain(chain, 24000)
        self.assertEqual(metrics["atm"], 24000)
        self.assertGreater(metrics["pcr"], 0)
        self.assertIsInstance(metrics["max_pain"], int)

    def test_rejects_unavailable_underlying(self):
        with self.assertRaisesRegex(ValueError, "valid observed"):
            build_demo_chain(0)


if __name__ == "__main__":
    unittest.main()
