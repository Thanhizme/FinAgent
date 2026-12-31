"""Deep dive into one stock."""

from __future__ import annotations

import html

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
    with header:
        quote, picker = st.columns([2.6, 1], vertical_alignment="top")
    with picker:
        ticker = ui.ticker_picker(any_listed=demo)
        if ticker:
            watched = ticker in data.watchlist()
            st.button("★ In your watchlist" if watched else "☆ Add to watchlist", key="stock_watch",
                      on_click=data.watch, args=(ticker, not watched), width="stretch",
                      help="Click to remove it" if watched else None)
    if ticker is None:
        with quote:
            ui.page_header("Stock", "Price action, risk and fundamentals for one company")
        ui.empty_workspace()
        return
    ui.share_link("ticker", [ticker])
    if ui.fetch_missing([ticker]):
        with quote:
            ui.page_header(ticker, "No data for this stock")
        return

    market = universe.market_of(ticker)
    symbol = universe.currency_symbol(market)
    frame = data.prices(ticker)
    if frame is None:
        with quote:
            ui.page_header(ticker, universe.name_of(ticker) or data.sector_label(ticker))
        st.warning(f"{ticker} has no prices up to {data.as_of():%d %b %Y}. Pick a later day." if data.as_of() else
                   f"The price file for {ticker} is empty. Reload it from the Data page.")
        return
    closes = analytics.close_series(frame)
    with quote:
        _quote(ticker, market, symbol, closes)
    ui.data_notice()
    low, high = _key_figures(ticker, market, symbol, frame, closes)

    technical_tab, risk_tab, fundamental_tab, dcf_tab, data_tab = st.tabs(
        ["Chart", "Risk & returns", "Fundamentals", "DCF model", "Data"]
    )
    with technical_tab:
        _technical(symbol, frame, (low, high))
        _news(ticker)
    with risk_tab:
        _risk(ticker, market, closes)
    with fundamental_tab:
        _fundamentals(ticker, symbol, closes)
    with dcf_tab:
        dcf.render(ticker, symbol, closes)
    with data_tab:
        _raw_data(ticker, frame)


def _quote(ticker: str, market: str, symbol: str, closes: pd.Series) -> None:
    """Who the company is and what its share costs, before anything else."""
    price, move = closes.iloc[-1], closes.diff().iloc[-1]
    change = closes.pct_change().iloc[-1]
    amount = f"{move:+,.0f}" if symbol == "₫" else f"{move:+,.2f}"
    name = universe.name_of(ticker)
    tags = "".join(f"<span class='fa-tag'>{html.escape(t)}</span>"
                   for t in (universe.MARKET_NAMES[market], data.sector_label(ticker)))
    st.html(
        f"<div class='fa-quote'><div><h1>{html.escape(name or ticker)} "
        f"{f'<span>{html.escape(ticker)}</span>' if name and name != ticker else ''}</h1><div>{tags}</div></div>"
        f"<div class='fa-price'><b class='fa-num'>{html.escape(f.price(price, symbol))}</b>"
        f"<span class='fa-num {ui.direction(change)}'>{amount} ({f.signed_percent(change, 2)})</span>"
        f"<small>Close on {closes.index[-1]:%d %b %Y}</small></div></div>")


def _key_figures(ticker: str, market: str, symbol: str, frame: pd.DataFrame,
                 closes: pd.Series) -> tuple[float, float]:
    """One strip of figures and the place of the price in its 52-week range."""
    returns, latest, s = analytics.trailing_returns(closes), frame.iloc[-1], data.snapshot(ticker)
    low, high = analytics.year_range(frame)
    volume = pd.to_numeric(frame["volume"], errors="coerce")
    usual = volume.tail(60).mean()
    rsi = latest.get("rsi_14")
    mood = "" if pd.isna(rsi) else "overbought" if rsi > 70 else "oversold" if rsi < 30 else "neutral"
    ui.stat_strip([
        ("1 month", f.signed_percent(returns["1M"]), None, returns["1M"]),
        ("Year to date", f.signed_percent(returns["YTD"]), None, returns["YTD"]),
        ("1 year", f.signed_percent(returns["1Y"]), None, returns["1Y"]),
        ("Market cap", f.compact(s["market_cap"], symbol)),
        ("P/E", f.multiple(s["pe"]), _until(ticker)),
        ("RSI 14", f.number(rsi, 0), mood),
        ("Beta, 60 days", f.number(latest.get("beta")), f"to {data.benchmark_name(market)}"),
        ("Volume", f.compact(volume.iloc[-1]),
         f"{volume.iloc[-1] / usual:.1f}x the usual" if usual > 0 else None),
    ])
    if high > low:
        place = (closes.iloc[-1] - low) / (high - low)
        st.html(f"<div class='fa-range'><span>52-week low <b class='fa-num'>{f.price(low, symbol)}</b></span>"
                f"<i title='{place:.0%} of the way from the low to the high'><u style='left:{place:.1%}'></u></i>"
                f"<span>High <b class='fa-num'>{f.price(high, symbol)}</b></span></div>")
    return low, high


def _until(ticker: str) -> str:
    """Which year of earnings the multiples rest on."""
    frame = data.fundamentals(ticker)
    if frame is None:
        return "no statements"
    known = data.snapshot(ticker)
    if pd.isna(known["net_income_ttm"]):
        return "needs four quarters" if pd.isna(known["pe"]) else "as given by Yahoo"
    return f"year to {frame['date'].iloc[-1]:%b %Y}"


def _technical(symbol: str, frame: pd.DataFrame, year_range: tuple[float, float]) -> None:
    with st.container(border=True, key="card_stock_price"):
        with st.container(horizontal=True, vertical_alignment="center"):
            period = st.segmented_control("Range", RANGES, required=True, label_visibility="collapsed",
                                          **ui.kept("stock_range", "6M"))
            timeframe = st.segmented_control("Bars", ["Daily", "Weekly", "Monthly"], required=True,
                                             label_visibility="collapsed", **ui.kept("stock_bars", "Daily"))
            with st.popover("Indicators", icon=":material/tune:"):
                overlays = st.multiselect("Over the price", [*technical.OVERLAYS, "Bollinger Bands"],
                                          **ui.kept("stock_overlays", ["MA 20", "MA 50"]))
                panels = st.multiselect("Below the price", technical.PANELS,
                                        **ui.kept("stock_panels", ["Volume", "RSI"]))
                marked = st.multiselect("Mark events", list(technical.EVENTS), **ui.kept("stock_events", []),
                                        format_func=lambda c: technical.EVENTS[c][0], disabled=timeframe != "Daily",
                                        placeholder="None", help="Available on daily bars.")
                show_levels = st.toggle("52-week high and low", **ui.kept("stock_levels", False))

        bars = analytics.add_indicators(analytics.resample_ohlcv(frame, timeframe))
        window = analytics.slice_period(bars.set_index("date"), period).reset_index()
        events = marked if timeframe == "Daily" else []
        if len(window) >= 2:
            st.plotly_chart(
                technical.price_chart(window, overlays, panels, events, timeframe == "Daily",
                                      year_range if show_levels else None),
                width="stretch", theme=None, key="stock_price", config=ui.PLOT_CONFIG)
        else:
            st.info("This range has fewer than two bars. Pick a longer range.")

    last = bars.iloc[-1]
    cards = []
    for label, (column, _) in technical.OVERLAYS.items():
        average = last[column]
        if pd.isna(average):
            cards.append((f"Average of {label[3:]} bars", f.MISSING, "not enough history"))
        else:
            gap = last["close"] / average - 1
            side = "above" if gap >= 0 else "below"
            cards.append((f"Average of {label[3:]} bars", f.price(average, symbol), f"price {abs(gap):.1%} {side}", gap))
    ui.stat_strip(cards)

    matrix = technical.indicator_matrix(frame)
    with st.expander("Which indicators repeat each other?"):
        ui.chart_card(
            "Indicator correlation", risk_charts.correlation_heatmap(matrix) if len(matrix) > 1 else None,
            key="stock_indicator_corr", wide=True, table=matrix.round(3),
            caption="Indicators that move together repeat the same information.",
        )


def _news(ticker: str) -> None:
    news = data.news()
    news = None if news is None else news[news["ticker"] == ticker].sort_values("date", ascending=False).head(5)
    if news is None or news.empty:
        return
    with st.container(border=True, key="card_stock_news"):
        st.markdown("**Headlines**")
        ui.headlines(news, summary=False)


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
    age = (closes.index[-1] - frame["date"].iloc[-1]).days
    if age > 135:
        st.caption(f":material/schedule: These statements are {age} days older than the price. A newer quarter has "
                   "probably been published, but the free source does not have it yet.")
    st.caption(
        f"Latest quarter ends {frame['date'].iloc[-1]:%d %b %Y}. Revenue, margins, ROE and cash "
        "flow in the cards cover the trailing twelve months and need four consecutive quarters."
    )
    ui.short_history_note([ticker])
    ui.metric_row([
        ("Market cap", f.compact(s["market_cap"], symbol)),
        ("P/E", f.multiple(s["pe"]), "Market cap to trailing twelve-month net income."),
        ("P/B", f.multiple(s["pb"])),
        ("P/S", f.multiple(s["ps"]), "Market cap to trailing twelve-month revenue."),
        ("FCF yield", f.percent(s["fcf_yield"]), "Trailing free cash flow divided by market cap."),
        (f"DCF at {data.DCF_GROWTH:.0%} growth", f.signed_percent(s["dcf_upside"]),
         f"Estimated value against the price if free cash flow grew {data.DCF_GROWTH:.0%} a year. A fast grower "
         "looks expensive here. The DCF model tab shows the growth the price assumes."),
    ])
    if pd.isna(s["net_income_ttm"]) and pd.notna(s["pe"]) and not data.as_of():
        st.caption("A quarter is missing on file, so P/S and margins are N/A and the P/E is the one Yahoo gives.")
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
    with right:
        ui.chart_card("Margins by quarter", fundamental_charts.margins(frame), key="fund_margins")
    left, right = st.columns(2)
    with left:
        ui.chart_card(f"Cash flow by quarter ({statement_symbol})", fundamental_charts.cash_flow(frame),
                      key="fund_cash")
    with right:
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
            empty = f"{ticker} has no known sector. Use Compare to pick its peers yourself."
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


MONEY = ("revenue", "gross_profit", "operating_profit", "net_income", "total_assets", "total_liabilities", "equity",
         "total_debt", "operating_cash_flow", "capital_expenditure", "interest_expense", "receivables", "inventory",
         "payble", "current_assets", "current_liabilities", "COGS", "shares_outstanding", "market_cap", "fcff", "fcfe",
         "volume")
RATES = ("daily_return", "roe", "roa", "gross_profit_margin", "revenue_growth", "net_profit_margin", "tax_rate",
         "risk_free_rate", "market_risk_premium")
WORDS = {"payble": "Payables", "COGS": "Cost of goods sold", "eps": "EPS", "roe": "ROE", "roa": "ROA", "pe": "P/E",
         "pb": "P/B", "fcff": "FCFF", "fcfe": "FCFE", "ma20": "MA 20", "ma50": "MA 50", "ma200": "MA 200",
         "rsi_14": "RSI 14", "is_outlier": "Unusual move"}


def _readable(table: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Column names and number formats for people. The CSV keeps the original ones."""
    columns, table = {}, table.copy()
    for name in table.columns:
        if name.startswith("cum_return_"):
            label = f"Return, {name.rsplit('_', 1)[1]} sessions"
        else:
            label = WORDS.get(name) or name.replace("_", " ").capitalize()
        if name == "date":
            columns[name] = st.column_config.DateColumn("Date", format="DD MMM YYYY", pinned=True)
        elif not pd.api.types.is_numeric_dtype(table[name]) or pd.api.types.is_bool_dtype(table[name]):
            columns[name] = st.column_config.Column(label)
        elif name in MONEY:
            columns[name] = st.column_config.NumberColumn(label, format="compact")
        elif name in RATES or name.startswith(("cum_return", "volatility")):
            table[name] = table[name] * 100
            columns[name] = st.column_config.NumberColumn(label, format="%.2f%%")
        else:
            columns[name] = st.column_config.NumberColumn(label, format="%.2f")
    return table, columns


def _raw_data(ticker: str, frame: pd.DataFrame) -> None:
    statements = data.fundamentals(ticker)
    for label, table, suffix in (("Prices and indicators", frame, "prices"),
                                 ("Quarterly fundamentals", statements, "fundamentals")):
        if table is not None:
            # The pipeline's one-rate estimate would contradict the DCF model tab. Its averages repeat today's
            # multiple, and its industry figures are those of a single peer.
            table = table.drop(columns=[c for c in table if c.startswith("dcf_") or c.endswith("y_avg")
                                        or c in ("pe_industry", "pb_industry")])
        # The button sits next to the heading: on the right, the table's own toolbar would cover it.
        heading = st.container(horizontal=True, vertical_alignment="center")
        heading.markdown(f"**{label}**", width="content")
        if table is None:
            st.info("No data available.")
            continue
        heading.download_button("Download CSV", table.to_csv(index=False).encode("utf-8"),
                               f"{ticker}_{suffix}.csv", "text/csv", icon=":material/download:",
                               key=f"download_{suffix}")
        shown, columns = _readable(table.drop(columns="ticker", errors="ignore").iloc[::-1])
        st.dataframe(shown, width="stretch", height=min(36 * (len(shown) + 1) + 2, 420), hide_index=True,
                     column_config=columns)
