from __future__ import annotations

from datetime import date, timedelta
import logging
import sqlite3

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from nifty_analyzer.analysis import analyze_trend, assess_market, explain_with_optional_llm
from nifty_analyzer.config import DB_PATH, DEFAULT_TICKER, PAGES, TIMEFRAMES, MarketSnapshot
from nifty_analyzer.indicators import calculate_indicators
from nifty_analyzer.lessons import LESSONS
from nifty_analyzer.market_data import (
    YahooFinanceAdapter,
    load_market_data,
    market_session_status,
    previous_session_close,
)
from nifty_analyzer.options import black_scholes, build_demo_chain, summarize_chain
from nifty_analyzer.patterns import PATTERN_HELP, detect_candlestick_patterns
from nifty_analyzer.storage import (
    close_paper_trade,
    export_journal_json,
    get_settings,
    initialize_database,
    list_trades,
    open_paper_trade,
    portfolio_summary,
    update_settings,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nifty_analyzer")

st.set_page_config(
    page_title="NIFTY 50 Learning Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #0a101a; color: #e7edf5; }
    [data-testid="stSidebar"] {
        background: #101927;
        border-right: 1px solid #253246;
        width: 17rem !important;
        min-width: 17rem !important;
        max-width: 17rem !important;
    }
    [data-testid="stMetric"] { background: #121c2a; border: 1px solid #253246; padding: 14px; border-radius: 12px; }
    div[data-testid="stMetricValue"] { color: #f2f6fb; }
    .notice { padding: .8rem 1rem; border: 1px solid #34445a; border-radius: 10px; background: #111b29; margin-bottom: .8rem; }
    .small-muted { color: #9aa9bc; font-size: .9rem; }
    h1, h2, h3 { letter-spacing: -.02em; }
    h1 { font-size: clamp(1.7rem, 3.2vw, 2.4rem) !important; }
    @media (max-width: 700px) {
        [data-testid="stSidebar"] {
            width: min(82vw, 17rem) !important;
            min-width: min(82vw, 17rem) !important;
            max-width: min(82vw, 17rem) !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

WARNING = (
    "Educational analysis only — not financial advice or a recommendation. "
    "Market data may be delayed or unavailable. No real orders are placed."
)


@st.cache_data(ttl=300, show_spinner=False)
def cached_market_data(ticker: str, timeframe: str) -> tuple[pd.DataFrame, MarketSnapshot]:
    return load_market_data(YahooFinanceAdapter(), ticker, timeframe)


def rupees(value: float | int | None, decimals: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"₹{value:,.{decimals}f}"


def make_chart(
    frame: pd.DataFrame,
    visible_indicators: list[str] | None = None,
    title: str = "NIFTY 50 · OHLC",
    levels: dict[str, object] | None = None,
) -> go.Figure:
    if frame.empty:
        raise ValueError("No market bars are available for the chart.")
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=frame.index,
                open=frame["Open"],
                high=frame["High"],
                low=frame["Low"],
                close=frame["Close"],
                name="NIFTY 50",
                increasing_line_color="#35c98b",
                decreasing_line_color="#f06876",
            )
        ]
    )
    selected = visible_indicators or []
    palette = {
        "EMA 9": "#f7b84a",
        "EMA 20": "#54a8ff",
        "EMA 50": "#b388ff",
        "EMA 200": "#f276c5",
        "SMA 20": "#58d2c2",
        "SMA 50": "#8fa7c5",
        "BB Upper": "#65748b",
        "BB Lower": "#65748b",
        "VWAP": "#ff9558",
    }
    for column in selected:
        if column in frame and frame[column].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=frame.index,
                    y=frame[column],
                    mode="lines",
                    name=column,
                    line={"width": 1.2, "color": palette.get(column, "#9aa9bc")},
                )
            )
    if levels:
        for key, label, color in (
            ("support", "Approx. support", "#35c98b"),
            ("resistance", "Approx. resistance", "#f06876"),
        ):
            value = levels.get(key)
            if value is not None:
                fig.add_hline(
                    y=float(value),
                    line_dash="dot",
                    line_color=color,
                    annotation_text=label,
                    annotation_position="right",
                )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        height=570,
        margin={"l": 8, "r": 8, "t": 48, "b": 12},
        paper_bgcolor="#0a101a",
        plot_bgcolor="#0a101a",
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.08},
        hovermode="x unified",
    )
    return fig


def get_market(
    ticker: str, timeframe: str
) -> tuple[pd.DataFrame | None, MarketSnapshot | None]:
    try:
        frame, snapshot = cached_market_data(ticker, timeframe)
        return calculate_indicators(frame), snapshot
    except Exception as exc:
        logger.warning("Market data unavailable for %s/%s: %s", ticker, timeframe, exc)
        st.error(f"Market data unavailable: {exc}")
        return None, None


def show_data_notice(snapshot: MarketSnapshot | None) -> None:
    if snapshot is None:
        st.error("NO DATA · No market value or analysis is available until a feed returns usable bars.")
        return
    st.caption(
        f"Source: {snapshot.source} · Last successful fetch: {snapshot.fetched_at} · "
        f"Latest bar: {snapshot.last_bar_at} · {snapshot.status} · "
        f"Session: {market_session_status()}"
    )
    st.caption(snapshot.message)


def render_market_summary(frame: pd.DataFrame | None, snapshot: MarketSnapshot | None) -> None:
    if frame is None or frame.empty:
        show_data_notice(None)
        return
    latest = frame.iloc[-1]
    previous_close = previous_session_close(frame, snapshot.timeframe) if snapshot else None
    change = float(latest["Close"] - previous_close) if previous_close is not None else np.nan
    change_pct = change / previous_close * 100 if previous_close else np.nan
    columns = st.columns(4)
    columns[0].metric("NIFTY 50", f"{latest['Close']:,.2f}", f"{change:+,.2f}" if pd.notna(change) else None)
    columns[1].metric("Change %", f"{change_pct:+.2f}%" if pd.notna(change_pct) else "—")
    columns[2].metric("Session", market_session_status())
    columns[3].metric("Previous close", f"{previous_close:,.2f}" if previous_close is not None else "—")
    show_data_notice(snapshot)


def draw_indicator_panel(frame: pd.DataFrame) -> None:
    latest = frame.iloc[-1]
    st.subheader("Indicator readings")
    descriptions = {
        "EMA 9": "Shorter-term exponentially weighted average; reacts relatively quickly.",
        "EMA 20": "A shorter trend reference that weights recent closes more heavily.",
        "EMA 50": "A medium-term exponentially weighted trend reference.",
        "EMA 200": "A longer-term exponentially weighted trend reference.",
        "SMA 20": "Average close across the last 20 bars, with equal weighting.",
        "SMA 50": "Average close across the last 50 bars, with equal weighting.",
        "RSI 14": "Momentum oscillator from 0 to 100; common 70/30 labels are context, not forecasts.",
        "MACD": "Difference between 12- and 26-period exponential averages.",
        "MACD Signal": "Nine-period EMA of MACD; crossovers are descriptive, not guaranteed signals.",
        "ATR 14": "Average true range, a measure of recent price movement rather than direction.",
        "ADX 14": "Approximate trend-strength reading; it does not identify trend direction.",
        "BB Upper": "Upper two-standard-deviation Bollinger reference, not a price ceiling.",
        "BB Lower": "Lower two-standard-deviation Bollinger reference, not a price floor.",
        "VWAP": "Volume-weighted average price when the provider supplies usable volume.",
    }
    columns = st.columns(3)
    for number, (name, description) in enumerate(descriptions.items()):
        if name not in frame.columns:
            continue
        value = latest[name]
        if pd.isna(value):
            continue
        digits = 2
        columns[number % 3].metric(name, f"{value:,.{digits}f}")
        columns[number % 3].caption(description)


def render_dashboard(frame: pd.DataFrame | None, snapshot: MarketSnapshot | None) -> None:
    st.title("NIFTY 50 · Market dashboard")
    st.markdown(f'<div class="notice">{WARNING}</div>', unsafe_allow_html=True)
    render_market_summary(frame, snapshot)
    if frame is None:
        return
    current = frame.iloc[-1]
    ohlc = st.columns(4)
    for column, key in zip(ohlc, ("Open", "High", "Low", "Close")):
        column.metric(key, f"{current[key]:,.2f}")
    volume = current.get("Volume", np.nan)
    st.caption(f"Volume: {f'{volume:,.0f}' if pd.notna(volume) and volume else 'not provided by this index feed'}")
    st.plotly_chart(make_chart(frame), width="stretch", key="dashboard_chart")
    st.subheader("How to read this")
    trend = analyze_trend(frame)
    st.write(f"**Descriptive trend:** {trend['overall']} · Short term: {trend['short_term']} · Medium term: {trend['medium_term']}")
    st.caption("Trend labels summarize observed indicators; they do not forecast the next move.")
    draw_indicator_panel(frame)


def render_chart_analysis(frame: pd.DataFrame | None, snapshot: MarketSnapshot | None) -> None:
    st.title("Chart & candlestick analysis")
    if frame is None:
        show_data_notice(None)
        return
    render_market_summary(frame, snapshot)
    indicator_choices = [
        "EMA 9", "EMA 20", "EMA 50", "EMA 200", "SMA 20", "SMA 50",
        "BB Upper", "BB Lower", "VWAP",
    ]
    selected = st.multiselect("Overlay indicators", indicator_choices, default=["EMA 20", "EMA 50"])
    trend = analyze_trend(frame)
    st.plotly_chart(
        make_chart(frame, selected, levels=trend),
        width="stretch",
        key="analysis_chart",
    )
    left, right = st.columns(2)
    left.subheader("Market structure")
    left.write(f"**Classification:** {trend['overall']}")
    left.write(f"**Short / medium trend:** {trend['short_term']} / {trend['medium_term']}")
    left.write(f"**Swing structure:** {trend['structure']}")
    left.write(f"**Momentum:** {trend['momentum']} · **Volatility:** {trend['volatility']}")
    left.write(f"**Support area:** {trend['support']:,.2f}" if trend["support"] is not None else "**Support:** insufficient history")
    left.write(f"**Resistance area:** {trend['resistance']:,.2f}" if trend["resistance"] is not None else "**Resistance:** insufficient history")
    for item in trend["evidence"]:
        left.caption("• " + item)
    right.subheader("Recent candlestick patterns")
    patterns = detect_candlestick_patterns(frame).copy()
    patterns.reverse()
    if not patterns:
        right.info("No recognized candidate patterns in the available bars.")
    for item in patterns[:12]:
        right.markdown(f"**{item['pattern']}** · {item['timestamp']}")
        right.write(item["meaning"])
        right.caption("Limitation: " + item["limitation"])
    st.markdown("#### Indicator reference")
    draw_indicator_panel(frame)
    st.caption("Support/resistance, pattern names, breakouts and breakdowns are approximate descriptions—not confirmations or guarantees.")


def render_options_chain(frame: pd.DataFrame | None, snapshot: MarketSnapshot | None) -> None:
    st.title("Options chain · educational demo")
    st.warning(
        "DEMO DATA ONLY. This workspace has no configured exchange-authorized options feed. "
        "The model-generated option premiums and synthetic OI are not quotes, volume, bids, asks, "
        "or market sentiment. No options-chain metrics are supplied to the analyst."
    )
    if frame is None or snapshot is None or snapshot.status == "Stale":
        show_data_notice(snapshot)
        st.info("A successful, non-stale observed NIFTY spot is needed for an illustrative chain. No chain has been fabricated.")
        return
    spot = float(frame["Close"].iloc[-1])
    try:
        chain = build_demo_chain(spot)
        summary = summarize_chain(chain, spot)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(f"Underlying spot comes from {snapshot.source}: {spot:,.2f} at bar {snapshot.last_bar_at}.")
    st.caption("Demo option premiums use a constant 18% volatility, 7-calendar-day model expiry and 6% model rate. OI is deterministic synthetic illustration. Listed expiry is not verified.")
    cols = st.columns(5)
    cols[0].metric("Demo PCR", f"{summary['pcr']:.2f}")
    cols[1].metric("Demo max-pain strike", f"{summary['max_pain']:,}")
    cols[2].metric("ATM strike", f"{summary['atm']:,}")
    cols[3].metric("Highest synthetic CE OI", f"{summary['highest_ce_oi']:,}")
    cols[4].metric("Highest synthetic PE OI", f"{summary['highest_pe_oi']:,}")
    st.dataframe(
        chain.style.format({
            column: "{:,.2f}"
            for column in chain.columns
            if pd.api.types.is_numeric_dtype(chain[column]) and column != "Strike"
        }),
        width="stretch",
        hide_index=True,
    )
    st.markdown(
        "**Method notes:** PCR = sum of put OI ÷ sum of call OI in this illustrative strike range. "
        "Max pain is the displayed strike with the lowest aggregate intrinsic settlement payout under "
        "the synthetic OI. Both depend on complete, authentic chain data in real analysis; these demo "
        "values have no predictive value."
    )
    st.caption("ITM / OTM: calls are intrinsically ITM below spot; puts are ITM above spot; near-spot is ATM. Demo change-in-OI labels are synthetic, so no real buildup or unwinding is identified.")


def render_greeks() -> None:
    st.title("Black–Scholes Greeks calculator")
    st.write("Explore a simplified European-option model. These inputs are yours to supply; the calculator does not silently substitute a market quote.")
    with st.form("greeks_form"):
        col1, col2, col3 = st.columns(3)
        spot = col1.number_input("Underlying price (index points)", min_value=0.01, value=1.0, step=1.0)
        strike = col2.number_input("Strike price (index points)", min_value=0.01, value=1.0, step=50.0)
        expiry = col3.date_input("Expiry date", value=date.today() + timedelta(days=7), min_value=date.today())
        col4, col5, col6 = st.columns(3)
        iv = col4.number_input("Implied volatility (%)", min_value=0.01, max_value=500.0, value=18.0, step=0.5)
        rate = col5.number_input("Risk-free interest rate (%)", min_value=-100.0, max_value=100.0, value=6.0, step=0.25)
        side = col6.selectbox("Option", ["CE", "PE"], format_func=lambda value: "CALL · CE" if value == "CE" else "PUT · PE")
        submitted = st.form_submit_button("Calculate model values", type="primary")
    if submitted:
        try:
            result = black_scholes(spot, strike, expiry, iv / 100, rate / 100, side)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.caption("The model assumes European exercise, constant volatility/rates and no dividends. Expiry is treated as 15:30 IST by the simplified model.")
        metrics = st.columns(6)
        labels = [
            ("Model premium", "theoretical_price", "₹"),
            ("Delta", "delta", ""),
            ("Gamma", "gamma", ""),
            ("Theta / day", "theta_per_day", ""),
            ("Vega / 1 IV point", "vega_per_1pct", ""),
            ("Rho / 1 rate point", "rho_per_1pct", ""),
        ]
        for column, (label, key, prefix) in zip(metrics, labels):
            column.metric(label, f"{prefix}{result[key]:.4f}")
        with st.expander("What do the Greeks mean?"):
            st.markdown(
                "- **Delta:** approximate option-price change per 1-point underlying move.\n"
                "- **Gamma:** how quickly delta changes when the underlying moves.\n"
                "- **Theta:** modelled daily time decay, holding other inputs constant.\n"
                "- **Vega:** modelled premium change for a 1-percentage-point IV change.\n"
                "- **Rho:** modelled premium change for a 1-percentage-point rate change.\n\n"
                "Greeks and theoretical premium can differ substantially from traded values, especially near expiry, "
                "during volatility changes, or when market assumptions are violated. The values are not exchange quotes."
            )


def render_analyst(frame: pd.DataFrame | None, snapshot: MarketSnapshot | None, llm_enabled: bool) -> None:
    st.title("AI market analyst · transparent rules")
    st.info("The base assessment is an explainable rule-based educational summary. The optional LLM only explains already-calculated evidence; it does not make an independent prediction.")
    if frame is None or snapshot is None:
        show_data_notice(snapshot)
        st.warning("NO TRADE · Current market data is unavailable. No setup is generated.")
        return
    render_market_summary(frame, snapshot)
    trend = analyze_trend(frame)
    patterns = detect_candlestick_patterns(frame)
    assessment = assess_market(
        frame, trend, snapshot.status == "Stale",
        [pattern["pattern"] for pattern in patterns[-20:]],
    )
    if assessment["assessment"] in {"BULLISH SETUP", "BEARISH SETUP"}:
        st.subheader(assessment["assessment"])
        st.write(f"**Potential educational direction:** {assessment['direction']} · Underlying-index illustration only—not an option premium.")
        st.write("**Entry condition:** " + assessment["entry_condition"])
        st.write("**Invalidation / stop concept:** " + assessment["invalidation"])
        st.write(f"**Illustrative target zone:** {assessment['target']:,.2f} index points · **Risk/reward:** {assessment['rr']:.2f}:1")
        st.metric("Rule-evidence score (not probability)", f"{assessment['confidence']:.0f}/100")
    else:
        st.warning(assessment["assessment"])
    st.markdown("#### Why this assessment")
    for reason in assessment["why"]:
        st.write("• " + reason)
    st.markdown("#### What could invalidate it")
    st.write(assessment["invalidates"])
    if snapshot.status == "Stale":
        st.error("NO TRADE · Data is stale, so directional setups are suppressed.")
    st.caption("Example stop uses 1.2 × ATR; the target uses 2.4 × ATR from the current close. The resulting ratio is illustrative, not back-tested or calibrated. Potential index levels are not option entry/exit prices.")
    if llm_enabled:
        latest = frame.iloc[-1]
        values = {
            key: float(latest[key])
            for key in ("Close", "RSI 14", "EMA 20", "EMA 50", "MACD", "ATR 14")
            if key in frame and pd.notna(latest[key])
        }
        explanation = explain_with_optional_llm(assessment, values, True)
        if explanation:
            st.markdown("#### Optional LLM explanation")
            st.write(explanation)
            st.caption("A compact indicator summary was sent to the configured LLM provider; do not include sensitive data.")


def render_paper_trading() -> None:
    st.title("Paper trading · virtual money only")
    st.warning("SIMULATED ONLY. No broker connection, live execution, or real orders. Premiums and closing marks are manually entered.")
    trades = list_trades()
    open_trades = [trade for trade in trades if trade["status"] == "OPEN"]
    mark_inputs = {}
    with st.expander("Update manual marks for open positions", expanded=bool(open_trades)):
        if not open_trades:
            st.caption("There are no open paper positions.")
        for trade in open_trades:
            mark_inputs[trade["id"]] = st.number_input(
                f"Trade #{trade['id']} · {trade['option_type']} {trade['strike']:,.0f} · current manual premium (₹)",
                min_value=0.01,
                value=float(trade["entry_premium"]),
                key=f"mark_{trade['id']}",
                help="User-entered educational mark; not a live quote.",
            )
    metrics = portfolio_summary(mark_inputs)
    columns = st.columns(4)
    columns[0].metric("Virtual portfolio value", rupees(metrics["portfolio_value"]))
    columns[1].metric("Available virtual cash", rupees(metrics["available_cash"]))
    columns[2].metric("Realized / unrealized P&L", f"{rupees(metrics['realized_pnl'])} / {rupees(metrics['unrealized_pnl'])}")
    columns[3].metric("Win rate · closed trades", f"{metrics['win_rate']:.1f}%", f"{metrics['closed_trades']} closed · {metrics['max_drawdown_percent']:.1f}% max drawdown")
    settings = get_settings()
    st.caption(f"Starting balance: {rupees(metrics['starting_balance'])} · Configured lot: {settings['lot_size'] or 'not set'} · Lots × lot size = actual contract quantity; premium is per contract unit.")
    if not settings["lot_size"] or not settings["lot_effective_date"]:
        st.info("Configure and verify the current effective NIFTY lot size in Settings before opening a paper trade.")
    else:
        with st.form("open_paper_position"):
            st.subheader("Open long option · virtual")
            a, b, c = st.columns(3)
            side = a.selectbox("Contract side", ["CE", "PE"])
            strike = b.number_input("Strike (index points)", min_value=0.01, value=24000.0, step=50.0)
            expiry = c.date_input("Expiry (verify exchange calendar)", value=date.today() + timedelta(days=7), min_value=date.today() + timedelta(days=1))
            d, e = st.columns(2)
            premium = d.number_input("Entry premium per unit (₹)", min_value=0.01, value=100.0)
            lots = e.number_input("Number of lots", min_value=1, value=1, step=1)
            reason = st.text_input("Reason for entry", max_chars=500)
            market_conditions = st.text_input(
                "Market conditions at entry (trend, volatility, etc.)",
                max_chars=500,
            )
            submit = st.form_submit_button("Open virtual position", type="primary")
        if submit:
            try:
                trade_id = open_paper_trade(
                    side, strike, expiry, premium, int(lots), reason,
                    market_conditions or "Not recorded",
                )
                st.success(f"Paper position #{trade_id} opened. The database records its configured lot size and effective date.")
                st.rerun()
            except (ValueError, sqlite3.Error) as exc:
                st.error(f"Could not open paper trade: {exc}")
    st.subheader("Open positions")
    if not open_trades:
        st.info("No open virtual positions.")
    for trade in open_trades:
        with st.expander(f"#{trade['id']} · {trade['option_type']} {trade['strike']:,.0f} · {trade['lots']} lot(s) × {trade['lot_size']}"):
            max_loss = trade["entry_premium"] * trade["contract_quantity"] + trade["entry_charges"]
            st.write(f"Entry: {rupees(trade['entry_premium'])} per unit · {trade['contract_quantity']:,} units · maximum long-option loss about {rupees(max_loss)} including entry charges.")
            with st.form(f"close_{trade['id']}"):
                exit_premium = st.number_input("Exit premium per unit (manual, ₹)", min_value=0.01, value=float(trade["entry_premium"]), key=f"exit_{trade['id']}")
                exit_reason = st.text_input("Reason for exit", key=f"exit_reason_{trade['id']}")
                lesson = st.text_input("Lesson learned", key=f"lesson_{trade['id']}")
                close = st.form_submit_button("Close virtual position")
            if close:
                try:
                    realized = close_paper_trade(trade["id"], exit_premium, exit_reason, lesson)
                    st.success(f"Closed virtual position. Net realized P&L after configured charges: {rupees(realized)}.")
                    st.rerun()
                except (ValueError, sqlite3.Error) as exc:
                    st.error(f"Could not close paper trade: {exc}")


def render_journal() -> None:
    st.title("Trading journal & review")
    trades = list_trades()
    if not trades:
        st.info("Your journal is empty. Closed paper positions and entry notes will appear here.")
        return
    frame = pd.DataFrame(trades)
    display_columns = [
        "id", "entry_time", "exit_time", "market_conditions", "option_type", "strike", "expiry",
        "entry_premium", "exit_premium", "lots", "lot_size", "lot_effective_date", "contract_quantity",
        "realized_pnl", "status", "entry_reason", "exit_reason", "lessons_learned",
    ]
    shown = frame[display_columns].copy()
    shown = shown.rename(columns={
        "id": "Trade", "entry_time": "Entry time", "exit_time": "Exit time",
        "market_conditions": "Market conditions", "option_type": "CE/PE", "strike": "Strike",
        "expiry": "Expiry", "entry_premium": "Entry premium (₹)", "exit_premium": "Exit premium (₹)",
        "lots": "Lots", "lot_size": "Units / lot",
        "lot_effective_date": "Lot-size effective date", "contract_quantity": "Units",
        "realized_pnl": "Net realized P&L (₹)", "status": "Status",
        "entry_reason": "Entry reason", "exit_reason": "Exit reason",
        "lessons_learned": "Lessons learned",
    })
    st.dataframe(shown, width="stretch", hide_index=True)
    closed = frame[frame["status"] == "CLOSED"]
    if not closed.empty:
        st.subheader("Performance review")
        positive = int((closed["realized_pnl"] > 0).sum())
        negative = int((closed["realized_pnl"] < 0).sum())
        col1, col2, col3 = st.columns(3)
        col1.metric("Closed trades", len(closed))
        col2.metric("Profitable / losing", f"{positive} / {negative}")
        col3.metric("Net realized result", rupees(closed["realized_pnl"].sum()))
        if not closed["lessons_learned"].fillna("").str.strip().eq("").all():
            st.caption("Review the recorded lessons above. A winning outcome does not establish a sound process, and a loss is not necessarily a mistake.")
    st.download_button("Download journal as JSON", export_journal_json(), file_name="nifty_paper_trading_journal.json", mime="application/json")


def render_lesson_visual(index: int, title: str) -> None:
    fig = go.Figure()
    fig.update_layout(
        title=f"{title} · illustrative concept (not market data)",
        template="plotly_dark",
        height=245,
        paper_bgcolor="#0a101a",
        plot_bgcolor="#0a101a",
        margin={"l": 12, "r": 12, "t": 45, "b": 12},
        showlegend=False,
    )
    if index in (7, 8):
        fig.add_trace(go.Candlestick(
            x=["Illustration A", "Illustration B", "Illustration C"],
            open=[4, 6, 5], high=[7, 8, 8], low=[2, 4, 3], close=[6, 5, 7],
            increasing_line_color="#35c98b", decreasing_line_color="#f06876",
        ))
        fig.update_xaxes(title="Schematic periods")
        fig.update_yaxes(title="Illustrative units")
    elif index == 9:
        fig.add_hline(y=4, line_dash="dash", line_color="#35c98b", annotation_text="Schematic support zone")
        fig.add_hline(y=8, line_dash="dash", line_color="#f06876", annotation_text="Schematic resistance zone")
        fig.add_trace(go.Scatter(x=[0, 1, 2, 3, 4], y=[5, 4, 6, 7, 6], mode="lines+markers", line_color="#54a8ff"))
        fig.update_xaxes(title="Illustrative sequence")
        fig.update_yaxes(title="Illustrative units")
    elif index in (10, 13):
        x = np.arange(20)
        line = 5 + np.sin(x / 2) + x * 0.1
        fig.add_trace(go.Scatter(x=x, y=line, mode="lines", name="Illustrative level", line_color="#54a8ff"))
        fig.add_trace(go.Scatter(x=x, y=np.full(20, 5), mode="lines", name="Reference", line_dash="dash", line_color="#f7b84a"))
        fig.update_xaxes(title="Schematic periods")
        fig.update_yaxes(title="Illustrative units")
    elif index in (14, 15, 6, 11, 12):
        x = np.arange(-5, 6)
        fig.add_trace(go.Bar(x=x, y=np.maximum(0, x + 5), marker_color=["#f06876" if value < 0 else "#35c98b" for value in x]))
        fig.update_xaxes(title="Illustrative scenarios")
        fig.update_yaxes(title="Schematic relative value")
    else:
        fig.add_trace(go.Bar(
            x=["Concept A", "Concept B", "Concept C"],
            y=[3, 6, 4],
            marker_color=["#54a8ff", "#35c98b", "#f7b84a"],
        ))
        fig.update_yaxes(title="Illustrative comparison")
    st.plotly_chart(fig, width="stretch", key=f"lesson_visual_{index}")


def render_learning_center() -> None:
    st.title("Beginner learning center")
    st.caption("The charts below are schematics made for teaching. They do not contain or imply actual NIFTY prices.")
    titles = [lesson["title"] for lesson in LESSONS]
    selected = st.selectbox("Choose a lesson", titles)
    index = titles.index(selected)
    lesson = LESSONS[index]
    st.subheader(lesson["title"])
    st.write(lesson["simple"])
    st.info("NIFTY example: " + lesson["example"])
    render_lesson_visual(index, lesson["title"])
    with st.form(f"quiz_{index}"):
        st.markdown("**Quick quiz**")
        question, choices, answer = lesson["quiz"]
        response = st.radio(question, choices, key=f"answer_{index}")
        submitted = st.form_submit_button("Check my answer")
    if submitted:
        if choices.index(response) == answer:
            st.success("Correct. Use the explanation above as a starting point, not trading advice.")
        else:
            st.error("Not quite. Re-read the lesson explanation and try another lesson.")
    st.markdown("**Practice exercise**")
    st.write(lesson["exercise"])
    st.caption(f"Lesson {index + 1} of {len(LESSONS)} · quizzes are local and are not saved.")


def render_settings() -> None:
    st.title("Settings & data sources")
    settings = get_settings()
    st.markdown("#### Market-data source")
    st.write("Yahoo Finance historical index data (delayed; not exchange-authoritative). No exchange-authorized options provider is configured.")
    st.caption("The market-data adapter interface is modular for a future authorized provider. Do not treat Yahoo's index bars as verified real-time prices.")
    with st.form("settings_form"):
        ticker = st.text_input("Yahoo Finance ticker", value=settings.get("ticker", DEFAULT_TICKER), max_chars=32)
        lot_raw = st.text_input("NIFTY lot size (positive whole units)", value=settings.get("lot_size", ""))
        effective_raw = st.date_input(
            "Lot-size effective date",
            value=date.fromisoformat(settings["lot_effective_date"]) if settings.get("lot_effective_date") else date.today(),
        )
        brokerage = st.number_input(
            "Illustrative brokerage per order (₹)",
            min_value=0.0, max_value=10000.0,
            value=float(settings.get("brokerage_per_order", 20.0)),
            step=1.0,
        )
        charges = st.number_input(
            "Additional charge assumption (% of premium turnover per order)",
            min_value=0.0, max_value=100.0,
            value=float(settings.get("charge_rate_percent", 0.05)),
            step=0.01, format="%.2f",
        )
        llm_enabled = st.checkbox(
            "Enable optional external LLM explanation",
            value=settings.get("llm_enabled", "false").lower() == "true",
            help="When enabled and a key exists, a compact indicator summary and computed assessment are sent to the configured API. Disabled by default.",
        )
        saved = st.form_submit_button("Save settings", type="primary")
    if saved:
        try:
            if not ticker.strip() or any(char.isspace() for char in ticker):
                raise ValueError("Enter a valid ticker without whitespace.")
            lot_value = lot_raw.strip()
            if lot_value:
                if not lot_value.isdigit() or int(lot_value) < 1:
                    raise ValueError("Lot size must be a positive whole number.")
            elif effective_raw:
                effective_raw = date.today()
            update_settings({
                "ticker": ticker.strip(),
                "lot_size": lot_value,
                "lot_effective_date": effective_raw.isoformat() if lot_value else "",
                "brokerage_per_order": brokerage,
                "charge_rate_percent": charges,
                "llm_enabled": str(llm_enabled).lower(),
            })
            cached_market_data.clear()
            st.success("Settings saved.")
            st.rerun()
        except (ValueError, sqlite3.Error) as exc:
            st.error(f"Settings were not saved: {exc}")
    st.markdown("#### Important configuration notes")
    st.write("Lot sizes change. Verify the current instrument lot size and applicable date against an authoritative exchange/broker contract specification before using the simulator. The app records the configured lot size on each paper trade; it does not fetch or certify lot-size circulars.")
    st.write(f"SQLite journal path: `{DB_PATH}` · Starting virtual balance: ₹100,000.")
    st.write("Charges are simple configurable assumptions, not a complete Indian tax/fee schedule. Never interpret the virtual account as a brokerage account.")
    st.markdown("#### Optional LLM configuration")
    st.write("Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL` / `OPENAI_MODEL`) in the process environment. The LLM is off by default. When explicitly enabled, only a compact summary of indicator values and the rule assessment is sent. Requests can fail; the local analysis remains visible.")


def main() -> None:
    initialize_database()
    settings = get_settings()
    st.sidebar.title("NIFTY 50 · Learning terminal")
    st.sidebar.caption("Analysis & virtual trading")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    timeframe = st.sidebar.selectbox("Market chart timeframe", list(TIMEFRAMES), index=1)
    st.sidebar.markdown("---")
    st.sidebar.warning("Education only · delayed data · no real orders")
    ticker = settings.get("ticker", DEFAULT_TICKER)
    needs_market = page in {"Dashboard", "Chart Analysis", "Options Chain", "AI Market Analyst"}
    frame, snapshot = get_market(ticker, timeframe) if needs_market else (None, None)

    if page == "Dashboard":
        render_dashboard(frame, snapshot)
    elif page == "Chart Analysis":
        render_chart_analysis(frame, snapshot)
    elif page == "Options Chain":
        render_options_chain(frame, snapshot)
    elif page == "Greeks Calculator":
        render_greeks()
    elif page == "AI Market Analyst":
        render_analyst(frame, snapshot, settings.get("llm_enabled", "false").lower() == "true")
    elif page == "Paper Trading":
        render_paper_trading()
    elif page == "Trade Journal":
        render_journal()
    elif page == "Learning Center":
        render_learning_center()
    elif page == "Settings":
        render_settings()


if __name__ == "__main__":
    main()
