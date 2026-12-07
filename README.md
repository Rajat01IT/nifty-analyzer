# NIFTY 50 Learning Terminal

An educational Streamlit application for exploring NIFTY 50 market data, chart patterns, technical indicators, option mechanics and Greeks. Its paper-trading ledger is virtual only: **the application never connects to broker order-execution APIs and never places real orders**. No analysis promises returns or is financial advice.

## Requirements and run

- Python 3.11 or newer
- Internet access for the Yahoo Finance historical-index-data adapter. If a request fails, market-dependent pages show an explicit no-data/error state; they do not substitute fake index prices.

From the project directory:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

In environments where the `py` launcher is unavailable, create the environment with the installed Python 3.11 executable instead. Open the local Streamlit URL printed by the command (normally `http://localhost:8501`).

Optional environment settings are listed in `.env.example`. Copy values into the process environment yourself; the application does not automatically load `.env` files or commit credentials. `PAPER_TRADING_DB` selects the local SQLite database. Set `OPENAI_API_KEY` only if you choose to enable the optional LLM explanation in Settings. The LLM is disabled by default; enabling it sends a compact computed market summary to the configured external API.

## Pages and capabilities

1. **Dashboard** — observed index OHLC, previous close, change, approximate market session, source/fetch/bar timestamps, and an interactive chart.
2. **Chart Analysis** — candlesticks, optional EMA/SMA/Bollinger/VWAP overlays, candle-pattern explanations and limitations, approximate support/resistance, range break conditions and indicator readings.
3. **Options Chain** — unmistakably labeled illustrative chain, Black–Scholes model premiums, synthetic OI, PCR, max pain, ATM and synthetic OI extrema. This is **not exchange data**; change-in-OI, IV and bid/ask are unavailable as real market observations.
4. **Greeks Calculator** — Black–Scholes theoretical premium and delta, gamma, daily theta, vega per one IV point and rho per one rate point.
5. **AI Market Analyst** — freshness/history-gated rule-based educational assessment, evidence, illustrative ATR risk/target levels, and optional explicitly enabled external LLM explanation.
6. **Paper Trading** — virtual long CE/PE positions, quantity in lots × recorded lot size, configurable simple charges, cash/portfolio estimates, manual option marks, maximum-loss estimate and close workflow.
7. **Trade Journal** — SQLite-persisted trade details, user notes, realized results, performance summaries and JSON export.
8. **Learning Center** — 16 beginner lessons, NIFTY illustrations, schematic Plotly visualizations, local quizzes and exercises.
9. **Settings** — ticker, lot size and its effective date, illustrative fees and optional LLM toggle.

### Tests

```powershell
python -m unittest discover -s tests -v
```

## Data integrity and safety

- The only implemented market adapter retrieves Yahoo Finance **historical** index bars. Source timestamps are shown, but delivery delay and real-time status are not independently certified. NSE holiday status is not checked; the displayed open/closed state uses regular weekday session hours only.
- An exchange-authorized options-chain provider is **not configured**. The options page is a deterministic synthetic teaching illustration; it is not allowed into the market analyst's evidence.
- The illustrative chain uses model assumptions (constant 18% volatility, six-percent rate, seven calendar days), not a verified listed expiry. Max pain/PCR from its synthetic OI has no forecasting value.
- No live option premium feed exists. Paper-trade entry and exit premiums and any open-position marks are supplied manually by the user and are not broker/exchange fills.
- The user must verify the applicable NIFTY lot size and effective date against an authoritative current contract specification before paper trading. The application stores that user-entered lot size and effective date with every trade; it does not guess an outdated lot size or validate exchange circulars.
- Brokerage/charges use configurable simple assumptions, not a complete tax/fee schedule. Expiry selection requires the user to verify a valid listed contract date.
- The Black–Scholes calculator uses simplified European-option assumptions and must not be interpreted as a tradable quote.
- Indicator thresholds, pattern labels, trend counts, support/resistance, ATR examples and confidence score are transparent educational heuristics, not calibrated forecasts or guaranteed signals.
- SQLite is a local learning journal, not a hardened production multi-user trading ledger. Back up `paper_trading.sqlite3` if its contents matter.

## Architecture

- `app.py` — Streamlit pages and UI.
- `nifty_analyzer/market_data.py` — provider protocol and Yahoo historical-data adapter.
- `nifty_analyzer/indicators.py`, `patterns.py`, `analysis.py` — descriptive analytics.
- `nifty_analyzer/options.py` — Black–Scholes and explicitly synthetic educational chain.
- `nifty_analyzer/storage.py` — validated SQLite paper ledger and journal.
- `nifty_analyzer/lessons.py` — beginner curriculum.
- `tests/` — deterministic offline unit tests.
