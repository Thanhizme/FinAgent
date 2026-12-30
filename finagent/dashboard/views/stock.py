"""Deep dive into one stock."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from finagent.dashboard import components as ui
from finagent.dashboard import data, formatting as f, theme, universe
from finagent.dashboard.charts import fundamentals as fundamental_charts
from finagent.dashboard.charts import risk as risk_charts
from finagent.dashboard.charts import technical
from finagent.dashboard.views import dcf
from finagent.analysis import analytics

RANGES = ["1M", "3M", "6M", "YTD", "1Y", "All"]


def render() -> None:
    header = st.container()
    asked = ui.linked_tickers("ticker")[:1]
    demo = data.is_demo()
    if asked and (asked[0] in data.loaded_tickers() or demo and universe.is_listed(asked[0])):
        st.session_state["active_ticker"] = asked[0]
        ui.save("active_ticker")
    elif asked:
        st.warning(f"{asked[0]} from the link is not available here, so another stock is shown.")
    ticker = ui.ticker_picker(any_listed=demo)
    if ticker is None:
        with header:
            ui.page_header("Stock", "Price action, risk and fundamentals for one company")
        ui.empty_workspace()
        return
    ui.share_link("ticker", [ticker])
    if ui.fetch_missing([ticker]):
        with header:
            ui.page_header(ticker, "No data for this stock")
        return

    market = universe.market_of(ticker)
    symbol = universe.currency_symbol(market)
    frame = data.prices(ticker)
    if frame is None:
        st.warning(f"{ticker} has no prices up to {data.as_of():%d %b %Y}. Pick a later day." if data.as_of() else
                   f"The price file for {ticker} is empty. Reload it from the Data page.")
        return
    closes = analytics.close_series(frame)
    with header:
        ui.page_header(
            ticker, f"Daily data to {closes.index[-1]:%d %b %Y}", [market, data.sector_label(ticker)]
        )

    returns = analytics.trailing_returns(closes)
    day_change = closes.pct_change().iloc[-1]
    low, high = analytics.year_range(frame)
    latest = frame.iloc[-1]
    ui.metric_row([
        ("Close", f.price(closes.iloc[-1], symbol), None, f.signed_percent(day_change, 2)),
        ("1 month", f.signed_percent(returns["1M"])),
        ("Year to date", f.signed_percent(returns["YTD"])),
        ("52-week range", f.percent((closes.iloc[-1] - low) / (high - low) if high > low else None, 0),
         f"Position between the 52-week low ({low:,.2f}) at 0% and high ({high:,.2f}) at 100%."),
        ("RSI 14", f.number(latest.get("rsi_14"), 0),
         "Above 70 is often read as overbought, below 30 as oversold."),
        ("Beta (60D)", f.number(latest.get("beta")),
         f"Sensitivity to {data.benchmark_name(market)} over 60 sessions."),
    ])

    technical_tab, risk_tab, fundamental_tab, dcf_tab, data_tab = st.tabs(
        ["Technical", "Risk & returns", "Fundamentals", "DCF model", "Data"]
    )
    with technical_tab:
        _technical(ticker, frame, (low, high))
    with risk_tab:
        _risk(ticker, market, closes)
    with fundamental_tab:
        _fundamentals(ticker, symbol, closes)
    with dcf_tab:
        dcf.render(ticker, symbol, closes)
    with data_tab:
        _raw_data(ticker, frame)


def _technical(ticker: str, frame: pd.DataFrame, year_range: tuple[float, float]) -> None:
    a, b, c = st.columns([2.5, 3.3, 3.4])
    timeframe = a.segmented_control("Bars", ["Daily", "Weekly", "Monthly"], required=True,
                                    **ui.kept("stock_bars", "Daily"))
    period = b.segmented_control("Range", RANGES, required=True, **ui.kept("stock_range", "6M"))
    marked = c.multiselect("Mark events", list(technical.EVENTS), **ui.kept("stock_events", []),
                           format_func=lambda c: technical.EVENTS[c][0], disabled=timeframe != "Daily",
                           placeholder="None", help="Available on daily bars.")
    d, e, g = st.columns([3.4, 3.2, 2.6], vertical_alignment="bottom")
    overlays = d.multiselect("Overlays", [*technical.OVERLAYS, "Bollinger Bands"],
                             **ui.kept("stock_overlays", ["MA 20", "MA 50"]))
    panels = e.multiselect("Panels", technical.PANELS, **ui.kept("stock_panels", ["Volume", "RSI"]))
    show_levels = g.toggle("Show 52-week high and low", **ui.kept("stock_levels", False))

    bars = analytics.add_indicators(analytics.resample_ohlcv(frame, timeframe))
    window = analytics.slice_period(bars.set_index("date"), period).reset_index()
    events = marked if timeframe == "Daily" else []
    fig = None
    if len(window) >= 2:
        fig = technical.price_chart(window, overlays, panels, events, timeframe == "Daily",
                                    year_range if show_levels else None)
    ui.chart_card(f"{ticker} price", fig, key="stock_price",
                  empty="This range has fewer than two bars. Pick a longer range.")

    last = bars.iloc[-1]
    st.subheader("Price against moving averages", anchor=False)
    cards = []
    for label, (column, _) in technical.OVERLAYS.items():
        average = last[column]
        if pd.isna(average):
            cards.append((label, f.MISSING, "Not enough history for this average."))
        else:
            cards.append((label, f.number(average), f"Average close over {label[3:]} bars.",
                          f"{f.signed_percent(last['close'] / average - 1)} price against average"))
    ui.metric_row(cards)

    matrix = technical.indicator_matrix(frame)
    ui.chart_card(
        "Indicator correlation", risk_charts.correlation_heatmap(matrix) if len(matrix) > 1 else None,
        key="stock_indicator_corr", wide=True, table=matrix.round(3),
        caption="Indicators that move together repeat the same information.",
    )


def _risk(ticker: str, market: str, closes: pd.Series) -> None:
    a, b, _ = st.columns([2.2, 1, 2])
    period = a.segmented_control("Period", ["3M", "6M", "YTD", "1Y", "All"], required=True,
                                 **ui.kept("risk_period", "All"))
    rf = b.number_input("Risk-free rate (%)", 0.0, 20.0, step=0.25,
                        **ui.kept(data.dated(f"risk_free_{market}"), data.risk_free_default(market))) / 100
    window = analytics.slice_period(closes, period)
    m = analytics.performance_metrics(window, rf)
    ui.metric_row([
        ("Total return", f.signed_percent(m["total_return"])),
        ("Volatility", f.percent(m["volatility"]), "Annualised standard deviation of daily returns."),
        ("Sharpe", f.number(m["sharpe"]), "Excess return over the risk-free rate per unit of volatility."),
        ("Sortino", f.number(m["sortino"]), "Like Sharpe, but only counts downside volatility."),
        ("Max drawdown", f.percent(m["max_drawdown"]), "Largest fall from a previous peak."),
        ("CVaR 95%", f.percent(m["cvar_95"]), "Average loss on the worst 5% of days."),
    ])

    benchmark_frame = data.benchmark(market)
    name = data.benchmark_name(market)
    lines = window.to_frame(ticker)
    note = f"{name} is not loaded. Reload this ticker on the Data page to compare."
    if benchmark_frame is not None:
        lines[name] = analytics.align_benchmark(analytics.close_series(benchmark_frame), window.index)
        lines = lines.dropna()
        note = None
        if len(lines) < len(window):
            note = (f"Shows only the dates {name} covers, not the whole period. "
                    "Reload this ticker to fill the gap.")
    note = " ".join(filter(None, [note, data.benchmark_note(market)])) or None
    lines = lines / lines.iloc[0] - 1 if not lines.empty else lines
    fig = risk_charts.multi_line(lines, {ticker: theme.ACCENT}, baseline=0) if len(lines) > 1 else None
    ui.chart_card(f"Cumulative return against {name}", fig, key="stock_cumulative",
                  caption=note)

    left, right = st.columns(2)
    with left:
        ui.chart_card("Drawdown", risk_charts.drawdown_area(window) if len(window) > 2 else None,
                      key="stock_drawdown", caption="Distance below the highest close so far.")
    with right:
        daily = window.pct_change().dropna()
        ui.chart_card(
            "Daily return distribution",
            risk_charts.return_histogram(daily, m["var_95"], m["cvar_95"]) if len(daily) > 20 else None,
            key="stock_distribution",
            caption=f"Skew {f.number(m['skew'])}, excess kurtosis {f.number(m['kurtosis'])}, "
                    f"positive days {f.percent(m['win_rate'], 0)}.",
        )
    table = risk_charts.monthly_table(closes)
    ui.chart_card(
        "Monthly returns", risk_charts.returns_heatmap(table), key="stock_monthly", wide=True,
        caption="Full history. The first and last months can be partial.",
        table=table.map(lambda v: "" if pd.isna(v) else f"{v:+.2%}"),
    )


def _fundamentals(ticker: str, symbol: str, closes: pd.Series) -> None:
    frame = data.fundamentals(ticker)
    if frame is None:
        st.info(f"No statements of {ticker} on file were public by {data.as_of():%d %b %Y}." if data.as_of() else
                f"No financial statements were found for {ticker}.")
        return
    s = data.snapshot(ticker)
    statement_symbol = data.statement_symbol(ticker, symbol)
    if statement_symbol != symbol:
        st.info(f"{ticker} reports in {statement_symbol} but trades in {symbol}, so P/B, P/S, FCF yield "
                "and DCF are hidden instead of mixing the two currencies.")
    st.caption(
        f"Latest quarter ends {frame['date'].iloc[-1]:%d %b %Y}. Revenue, margins, ROE and cash "
        "flow in the cards cover the trailing twelve months and need four consecutive quarters."
    )
    ui.short_history_note([ticker])
    ui.metric_row([
        ("Market cap", f.compact(s["market_cap"], symbol)),
        ("P/E", f.multiple(s["pe"]), "Price to trailing twelve-month earnings."),
        ("P/B", f.multiple(s["pb"])),
        ("P/S", f.multiple(s["ps"]), "Market cap to trailing twelve-month revenue."),
        ("FCF yield", f.percent(s["fcf_yield"]), "Trailing free cash flow divided by market cap."),
        ("DCF upside", f.signed_percent(s["dcf_upside"]),
         "Result of the DCF model tab with its starting assumptions. Change them there."),
    ])
    if pd.isna(s["revenue_growth"]):
        st.caption("Revenue growth is N/A because the source has no figure for the same quarter last year.")
    ui.metric_row([
        ("Revenue growth", f.signed_percent(s["revenue_growth"]),
         "Latest quarter against the same quarter last year."),
        ("Net margin", f.percent(s["net_margin"])),
        ("ROE", f.percent(s["roe"])),
        ("Current ratio", f.number(s["current_ratio"]), "Current assets divided by current liabilities."),
        ("Debt / equity", f.number(s["debt_to_equity"]),
         "Total debt divided by equity. N/A when equity is negative."),
        ("Interest cover", f.multiple(s["interest_coverage"]), "Operating profit divided by interest expense."),
    ])

    left, right = st.columns(2)
    with left:
        ui.chart_card(f"Revenue and profit by quarter ({statement_symbol})", fundamental_charts.revenue_profit(frame),
                      key="fund_revenue")
        ui.chart_card(f"Cash flow by quarter ({statement_symbol})", fundamental_charts.cash_flow(frame),
                      key="fund_cash")
    with right:
        ui.chart_card("Margins by quarter", fundamental_charts.margins(frame), key="fund_margins")
        ui.chart_card("Financial health", fundamental_charts.health_radars(
            {ticker: analytics.health_scores(s)}, {ticker: theme.ACCENT}), key="fund_health",
            caption=HEALTH_NOTE)
    _sector_valuation(ticker, s)


HEALTH_NOTE = (
    "Each axis runs 0 to 100 on a fixed scale: growth -10% to 30%, net margin and ROE 0% to 30%, "
    "current ratio 0.5 to 2.5, debt/equity 2 to 0, interest cover 1x to 15x. "
    "Missing metrics are left out, and leverage and liquidity are skipped for financial firms."
)


def _sector_valuation(ticker: str, snapshot: dict[str, float]) -> None:
    sector = universe.sector_of(ticker)
    loaded = set(data.loaded_tickers())
    peers = {
        t: data.snapshot(t)
        for t in universe.sector_peers(ticker)
        if t in loaded and data.fundamentals(t) is not None
    }
    if not peers:
        others = universe.sector_peers(ticker)
        if not others:
            empty = f"{ticker} is not in the built-in sector list. Use Compare to pick its peers yourself."
        elif data.is_demo():
            empty = f"Open another {sector} stock, such as {others[0]}, to compare valuations."
        else:
            empty = f"Load other {sector} tickers on the Data page to compare valuations."
        ui.chart_card("Valuation against sector peers", None, key="fund_sector", empty=empty)
        return
    tickers = [ticker, *list(peers)[: theme.MAX_SERIES - 1]]
    snapshots = {ticker: snapshot, **peers}
    colors = {t: theme.ACCENT if t == ticker else theme.MUTED for t in tickers}
    metrics = [(label, {t: snapshots[t][key] for t in tickers}, f.multiple)
               for label, key in (("P/E", "pe"), ("P/B", "pb"), ("P/S", "ps"))]
    ui.chart_card("Valuation against sector peers",
                  fundamental_charts.metric_bars(metrics, tickers, colors), key="fund_sector", wide=True,
                  caption=f"{sector} tickers in your workspace.")


def _raw_data(ticker: str, frame: pd.DataFrame) -> None:
    statements = data.fundamentals(ticker)
    for label, table, suffix in (("Prices and indicators", frame, "prices"),
                                 ("Quarterly fundamentals", statements, "fundamentals")):
        if table is not None:
            # The pipeline's one-rate estimate would contradict the DCF model tab.
            table = table.drop(columns=[c for c in table if c.startswith("dcf_")])
        heading, action = st.columns([5, 1], vertical_alignment="bottom")
        heading.subheader(label, anchor=False)
        if table is None:
            st.info("No data available.")
            continue
        action.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                               f"{ticker}_{suffix}.csv", "text/csv", width="stretch",
                               key=f"download_{suffix}")
        st.dataframe(table.iloc[::-1], width="stretch", height=360, hide_index=True)
