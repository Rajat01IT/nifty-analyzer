from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime
import json
import math
import sqlite3
from typing import Any, Iterator

from .config import DB_PATH, STARTING_BALANCE


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _session() -> Iterator[sqlite3.Connection]:
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_database() -> None:
    with _session() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                direction TEXT NOT NULL CHECK (direction IN ('LONG')),
                option_type TEXT NOT NULL CHECK (option_type IN ('CE', 'PE')),
                strike REAL NOT NULL CHECK (strike > 0),
                expiry TEXT NOT NULL,
                lot_effective_date TEXT NOT NULL,
                entry_premium REAL NOT NULL CHECK (entry_premium > 0),
                exit_premium REAL,
                lots INTEGER NOT NULL CHECK (lots > 0),
                lot_size INTEGER NOT NULL CHECK (lot_size > 0),
                contract_quantity INTEGER NOT NULL CHECK (contract_quantity > 0),
                entry_charges REAL NOT NULL CHECK (entry_charges >= 0),
                exit_charges REAL NOT NULL DEFAULT 0 CHECK (exit_charges >= 0),
                status TEXT NOT NULL CHECK (status IN ('OPEN', 'CLOSED')),
                realized_pnl REAL,
                entry_reason TEXT NOT NULL,
                exit_reason TEXT NOT NULL DEFAULT '',
                market_conditions TEXT NOT NULL,
                lessons_learned TEXT NOT NULL DEFAULT '',
                entry_time TEXT NOT NULL,
                exit_time TEXT
            );
            """
        )
        trade_columns = {
            row["name"] for row in connection.execute("PRAGMA table_info(trades)")
        }
        if "lot_effective_date" not in trade_columns:
            connection.execute(
                "ALTER TABLE trades ADD COLUMN lot_effective_date TEXT NOT NULL DEFAULT ''"
            )
        defaults = {
            "starting_balance": STARTING_BALANCE,
            "brokerage_per_order": 20.0,
            "charge_rate_percent": 0.05,
            "lot_size": "",
            "lot_effective_date": "",
        }
        for key, value in defaults.items():
            connection.execute(
                "INSERT OR IGNORE INTO settings (key, value) VALUES (?, ?)",
                (key, str(value)),
            )


def get_settings() -> dict[str, str]:
    with _session() as connection:
        return {row["key"]: row["value"] for row in connection.execute("SELECT key, value FROM settings")}


def update_settings(values: dict[str, str | int | float]) -> None:
    with _session() as connection:
        connection.executemany(
            "INSERT INTO settings (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            [(key, str(value)) for key, value in values.items()],
        )


def _finite_positive(value: float, name: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{name} must be a finite number greater than zero.")
    return number


def _charges(premium: float, quantity: int, settings: dict[str, str]) -> float:
    rate = float(settings["charge_rate_percent"]) / 100
    brokerage = float(settings["brokerage_per_order"])
    if rate < 0 or brokerage < 0:
        raise ValueError("Brokerage and charge rate cannot be negative.")
    return brokerage + premium * quantity * rate


def open_paper_trade(
    option_type: str,
    strike: float,
    expiry: date,
    entry_premium: float,
    lots: int,
    reason: str,
    market_conditions: str,
    *,
    now: datetime | None = None,
) -> int:
    side = option_type.upper()
    if side not in {"CE", "PE"}:
        raise ValueError("Choose CE or PE.")
    strike = _finite_positive(strike, "Strike")
    premium = _finite_positive(entry_premium, "Entry premium")
    if not isinstance(lots, int) or isinstance(lots, bool) or lots < 1:
        raise ValueError("Number of lots must be a positive whole number.")
    if expiry <= (now or datetime.now()).date():
        raise ValueError("Expiry must be a future date.")
    if not reason.strip():
        raise ValueError("Enter a reason for the trade.")

    timestamp = (now or datetime.now()).isoformat(timespec="seconds")
    with _session() as connection:
        settings = {row["key"]: row["value"] for row in connection.execute("SELECT key, value FROM settings")}
        lot_value, effective = settings["lot_size"], settings["lot_effective_date"]
        if not lot_value or not effective:
            raise ValueError("Set and verify the NIFTY lot size and its effective date in Settings before paper trading.")
        lot_size = int(lot_value)
        if lot_size < 1 or date.fromisoformat(effective) > (now or datetime.now()).date():
            raise ValueError("The configured lot size is not effective as of today.")
        quantity = lots * lot_size
        charges = _charges(premium, quantity, settings)
        starting = float(settings["starting_balance"])
        closed_pnl = connection.execute(
            "SELECT COALESCE(SUM(realized_pnl), 0) AS value FROM trades WHERE status = 'CLOSED'"
        ).fetchone()["value"]
        committed = connection.execute(
            "SELECT COALESCE(SUM(entry_premium * contract_quantity + entry_charges), 0) AS value "
            "FROM trades WHERE status = 'OPEN'"
        ).fetchone()["value"]
        available = starting + float(closed_pnl) - float(committed)
        debit = premium * quantity + charges
        if debit > available:
            raise ValueError(f"Insufficient virtual cash: required ₹{debit:,.2f}; available ₹{available:,.2f}.")
        cursor = connection.execute(
            """
            INSERT INTO trades (
                created_at, direction, option_type, strike, expiry, entry_premium,
                lot_effective_date, lots, lot_size, contract_quantity, entry_charges, status, entry_reason,
                market_conditions, entry_time
            ) VALUES (?, 'LONG', ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?, ?)
            """,
            (
                timestamp,
                side,
                strike,
                expiry.isoformat(),
                premium,
                effective,
                lots,
                lot_size,
                quantity,
                charges,
                reason.strip(),
                market_conditions.strip(),
                timestamp,
            ),
        )
        return int(cursor.lastrowid)


def close_paper_trade(
    trade_id: int,
    exit_premium: float,
    exit_reason: str,
    lessons_learned: str,
    *,
    now: datetime | None = None,
) -> float:
    premium = _finite_positive(exit_premium, "Exit premium")
    if not exit_reason.strip():
        raise ValueError("Enter a reason for closing the trade.")
    timestamp = (now or datetime.now()).isoformat(timespec="seconds")
    with _session() as connection:
        row = connection.execute(
            "SELECT * FROM trades WHERE id = ? AND status = 'OPEN'", (trade_id,)
        ).fetchone()
        if row is None:
            raise ValueError("Open paper trade was not found.")
        settings = {item["key"]: item["value"] for item in connection.execute("SELECT key, value FROM settings")}
        exit_charges = _charges(premium, row["contract_quantity"], settings)
        pnl = (
            (premium - row["entry_premium"]) * row["contract_quantity"]
            - row["entry_charges"]
            - exit_charges
        )
        connection.execute(
            """
            UPDATE trades SET exit_premium = ?, exit_charges = ?, status = 'CLOSED',
                realized_pnl = ?, exit_reason = ?, lessons_learned = ?, exit_time = ?
            WHERE id = ? AND status = 'OPEN'
            """,
            (premium, exit_charges, pnl, exit_reason.strip(), lessons_learned.strip(), timestamp, trade_id),
        )
        return pnl


def list_trades() -> list[dict[str, Any]]:
    with _session() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM trades ORDER BY id DESC")]


def portfolio_summary(mark_premiums: dict[int, float] | None = None) -> dict[str, float | int]:
    settings = get_settings()
    trades = list_trades()
    initial = float(settings["starting_balance"])
    realized = sum(float(trade["realized_pnl"] or 0) for trade in trades if trade["status"] == "CLOSED")
    cash_committed = sum(
        float(trade["entry_premium"]) * int(trade["contract_quantity"]) + float(trade["entry_charges"])
        for trade in trades
        if trade["status"] == "OPEN"
    )
    unrealized = 0.0
    market_value = 0.0
    open_positions = 0
    peak_loss = 0.0
    equity_curve = [initial]
    for trade in reversed(trades):
        if trade["status"] == "CLOSED":
            equity_curve.append(equity_curve[-1] + float(trade["realized_pnl"] or 0))
    peak = equity_curve[0]
    for equity in equity_curve[1:]:
        peak = max(peak, equity)
        peak_loss = max(peak_loss, (peak - equity) / peak if peak > 0 else 0)

    for trade in trades:
        if trade["status"] != "OPEN":
            continue
        open_positions += 1
        entry = float(trade["entry_premium"])
        quantity = int(trade["contract_quantity"])
        current = float((mark_premiums or {}).get(trade["id"], entry))
        estimated_exit_charges = _charges(current, quantity, settings)
        market_value += current * quantity
        unrealized += (current - entry) * quantity - float(trade["entry_charges"]) - estimated_exit_charges

    available_cash = initial + realized - cash_committed
    closed = [trade for trade in trades if trade["status"] == "CLOSED"]
    wins = sum(1 for trade in closed if float(trade["realized_pnl"] or 0) > 0)
    return {
        "starting_balance": initial,
        "available_cash": available_cash,
        "realized_pnl": realized,
        "unrealized_pnl": unrealized,
        "market_value": market_value,
        "portfolio_value": available_cash + market_value,
        "total_pnl": realized + unrealized,
        "win_rate": wins / len(closed) * 100 if closed else 0.0,
        "closed_trades": len(closed),
        "open_positions": open_positions,
        "max_drawdown_percent": peak_loss * 100,
    }


def export_journal_json() -> str:
    return json.dumps(list_trades(), indent=2, ensure_ascii=False)
