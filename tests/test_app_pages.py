import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from nifty_analyzer import storage
from nifty_analyzer.config import PAGES
from nifty_analyzer.market_data import YahooFinanceAdapter


class AppPageSmokeTests(unittest.TestCase):
    def test_all_navigation_pages_render_with_a_controlled_market_feed(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(storage, "DB_PATH", Path(temporary_directory) / "app.sqlite3"):
                storage.initialize_database()
                count = 240
                x = np.arange(count)
                close = 24000 + 0.6 * x + 12 * np.sin(x / 6)
                frame = pd.DataFrame(
                    {
                        "Open": close - 0.4,
                        "High": close + 2,
                        "Low": close - 2,
                        "Close": close,
                        "Volume": np.full(count, 1000),
                    },
                    index=pd.date_range(
                        end=datetime.now(ZoneInfo("Asia/Kolkata")),
                        periods=count,
                        freq="5min",
                    ),
                )
                with patch.object(YahooFinanceAdapter, "history", return_value=frame):
                    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=20)
                    app.run()
                    self.assertEqual(len(app.exception), 0)
                    for page in PAGES:
                        app.sidebar.radio[0].set_value(page)
                        app.run()
                        self.assertEqual(
                            len(app.exception),
                            0,
                            f"{page} raised: {[item.message for item in app.exception]}",
                        )


if __name__ == "__main__":
    unittest.main()
