from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.getenv("PAPER_TRADING_DB", str(ROOT / "paper_trading.sqlite3")))
DEFAULT_TICKER = os.getenv("NIFTY_TICKER", "^NSEI")
STARTING_BALANCE = 100_000.0
TIMEFRAMES = {
    "5 minute": ("5m", "5d"),
    "15 minute": ("15m", "5d"),
    "30 minute": ("30m", "1mo"),
    "1 hour": ("60m", "1mo"),
    "Daily": ("1d", "1y"),
}
PAGES = (
    "Dashboard",
    "Chart Analysis",
    "Options Chain",
    "Greeks Calculator",
    "AI Market Analyst",
    "Paper Trading",
    "Trade Journal",
    "Learning Center",
    "Settings",
)


@dataclass(frozen=True)
class MarketSnapshot:
    ticker: str
    timeframe: str
    source: str
    fetched_at: str
    last_bar_at: str
    status: str
    message: str


def env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
