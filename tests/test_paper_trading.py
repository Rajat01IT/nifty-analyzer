import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from nifty_analyzer import storage


class PaperTradingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "paper.sqlite3"
        self.db_patch = patch.object(storage, "DB_PATH", self.db_path)
        self.db_patch.start()
        storage.initialize_database()

    def tearDown(self):
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def configure_lot(self, lot_size="25", effective=None):
        storage.update_settings(
            {
                "lot_size": lot_size,
                "lot_effective_date": (effective or date.today()).isoformat() if lot_size else "",
            }
        )

    def test_requires_user_verified_effective_lot_size(self):
        with self.assertRaisesRegex(ValueError, "Set and verify"):
            storage.open_paper_trade(
                "CE", 24000, date.today() + timedelta(days=7), 100, 1, "test", "test"
            )

    def test_open_close_pnl_and_portfolio_use_contract_units_and_fees(self):
        self.configure_lot()
        trade_id = storage.open_paper_trade(
            "CE", 24000, date.today() + timedelta(days=7), 100, 2,
            "Defined entry", "Bullish illustration",
        )
        trade = storage.list_trades()[0]
        self.assertEqual(trade["id"], trade_id)
        self.assertEqual(trade["contract_quantity"], 50)
        self.assertEqual(trade["lot_size"], 25)
        self.assertEqual(trade["lot_effective_date"], date.today().isoformat())
        portfolio = storage.portfolio_summary({trade_id: 120})
        self.assertEqual(portfolio["open_positions"], 1)
        self.assertLess(portfolio["available_cash"], 100000)
        self.assertGreater(portfolio["unrealized_pnl"], 0)

        pnl = storage.close_paper_trade(trade_id, 120, "Target reached", "Follow plan")
        self.assertAlmostEqual(pnl, 954.5, places=2)
        closed = storage.list_trades()[0]
        self.assertEqual(closed["status"], "CLOSED")
        self.assertEqual(closed["exit_reason"], "Target reached")
        self.assertEqual(closed["lessons_learned"], "Follow plan")
        self.assertAlmostEqual(storage.portfolio_summary()["realized_pnl"], pnl)

    def test_insufficient_virtual_cash_and_bad_inputs_are_rejected(self):
        self.configure_lot()
        with self.assertRaisesRegex(ValueError, "Insufficient virtual cash"):
            storage.open_paper_trade(
                "PE", 24000, date.today() + timedelta(days=7), 100000, 1,
                "Too expensive", "Demo",
            )
        with self.assertRaisesRegex(ValueError, "CE or PE"):
            storage.open_paper_trade(
                "XX", 24000, date.today() + timedelta(days=7), 100, 1,
                "Bad type", "Demo",
            )

    def test_future_lot_effective_date_blocks_trades(self):
        self.configure_lot(effective=date.today() + timedelta(days=1))
        with self.assertRaisesRegex(ValueError, "not effective"):
            storage.open_paper_trade(
                "CE", 24000, date.today() + timedelta(days=7), 100, 1,
                "Not yet", "Demo",
            )


if __name__ == "__main__":
    unittest.main()
